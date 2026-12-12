"""Tests for GOW17 configuration, budgets, grain scaling, and Gow17TimeStepper dispatch.

Protects config defaults and invalid-option guards, PAH and H2-grain surface-area
scaling, elemental C/O budget projection and diagnostics, 1-D slab shielding
dispatch, incident-slab RadField::Beamed attenuation (against
`tests/reference/gow17_radfield_beamed/radfield_beamed.json`), and computed-T
shielding linewidth evolution.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge._config import resolve_model_config
from diskbridge._constants import M_H, X_C_TOT
from diskbridge._units import Quantity
from diskbridge.chemistry.models.gow17.model import (
    I_CHX,
    I_CO,
    I_CO_ICE,
    I_CP,
    I_E,
    I_H2,
    I_HCOP,
    I_HP,
    I_OHX,
    I_OP,
    IPH_CO,
    N_Y,
    PAH_MASS_G_DEFAULT,
    PAH_X_ISM_DEFAULT,
    _cv_cold,
    _electron_abundance,
    _resolve_h2_grain_scaling,
    _resolve_pah_scaling,
    _resolve_shielding_linewidth,
    _resolve_temperature_config,
    run_gow17,
)
from diskbridge.chemistry.models.gow17.timestep import Gow17TimeStepper
from diskbridge.chemistry.models.gow17.validation import (
    gow17_budget_diagnostics,
    project_gow17_state_to_budgets,
)
from diskbridge.chemistry.shielding.columns_1d import compute_pdr_shielding_1d
from diskbridge.chemistry.validation import validate_chemistry_state
from diskbridge.model.core import Model, SubModel
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.model import RadModel


RADFIELD_REF_DIR = Path(__file__).resolve().parents[1] / "reference" / "gow17_radfield_beamed"

_BASE_STEPPER_CFG = {
    "temperature": {"mode": "dust"},
    "enable_co_phase": False,
    "dust_cooling": {
        "mode": "gow17_original",
        "sigma_d_H_ref": "1.0e-21 cm^2",
        "gow17_original_Zd": 1.0,
        "gow17_original_Tdust": "20 K",
    },
}


def _make_slab_rad(nx: int = 4, length_cm: float = 4.0e18, *, chi_arr: np.ndarray | None = None) -> RadModel:
    mesh = Mesh.cartesian(
        x=Axis(edges=Quantity(np.linspace(0.0, length_cm, nx + 1), "cm")),
        y=Axis(edges=Quantity(np.array([0.0, 1.0]), "cm")),
        z=Axis(edges=Quantity(np.array([0.0, 1.0]), "cm")),
    )
    shape = mesh.shape
    nH = np.full(shape, 1.0e4, dtype=np.float64)
    model = Model()
    model.coord_system = mesh.coord_system
    model.mesh = mesh
    model.gas = SubModel(model)
    model.gas_register("density", Field("density", Quantity(nH * 1.4 * M_H, "g/cm^3"), mesh.axis_names()))
    model.gas_register("sigma_d_per_H", Field("sigma_d_per_H", Quantity(np.full(shape, 1.0e-21), "cm^2"), mesh.axis_names()))
    model.gas_register(
        "microturbulence",
        Field("microturbulence", Quantity(np.full(shape, 0.3), "km/s"), mesh.axis_names(), attrs={"spatially_constant": True}),
    )
    rad = RadModel(model)
    rad.nH = Quantity(nH, "cm^-3")
    rad.gas_temperature = Quantity(np.full(shape, 20.0), "K")
    rad.dust_temperature = Quantity(np.full(shape, 20.0), "K")
    if chi_arr is not None:
        rad.chi = Quantity(chi_arr, "dimensionless")
    return rad


def test_gow17_config_defaults_and_temperature_modes():
    cfg = resolve_model_config(("chemistry", "gow17"), overrides={})
    assert cfg["enable_co_phase"] is True
    assert cfg["shielding_ray_average"] == "weighted"
    assert cfg["co_cooling"]["method"] == "legacy_scalar"
    assert cfg["dust_cooling"]["mode"] == "surface_area"
    assert cfg["dust_cooling"]["sigma_d_H_ref"] == "1.0e-21 cm^2"

    computed = _resolve_temperature_config(cfg)
    assert (computed["mode"], computed["initial"], computed["const_temp"]) == ("computed", "dust", False)

    dust_cfg = resolve_model_config(("chemistry", "gow17"), overrides={"temperature": {"mode": "dust"}})
    dust_temp = _resolve_temperature_config(dust_cfg)
    assert (dust_temp["mode"], dust_temp["initial"], dust_temp["const_temp"]) == ("dust", "dust", True)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"co_cooling": {"method": "mean_column"}}, "co_cooling.method"),
        ({"shielding_ray_average": "diagonal"}, "shielding_ray_average"),
    ],
)
def test_gow17_rejects_invalid_config_options(tmp_path, overrides: dict, match: str):
    with pytest.raises(ValueError, match=match):
        run_gow17(SimpleNamespace(model_dir=tmp_path), overrides)


def test_pah_scaling_rejects_inconsistent_abundance_and_density():
    nH = np.array([1.0e4], dtype=np.float64)
    rho_pah = nH * PAH_X_ISM_DEFAULT * PAH_MASS_G_DEFAULT * 0.5
    gas = {
        "pah_abundance_rel_ism": Field("pah_abundance_rel_ism", Quantity(np.array([0.01]), "dimensionless"), ("cell",)),
        "pah_density": Field("pah_density", Quantity(rho_pah, "g/cm^3"), ("cell",)),
    }
    rad = SimpleNamespace(
        model=SimpleNamespace(gas=gas, dust=None),
        _chem_axis_order=lambda: ("cell",),
    )
    with pytest.raises(ValueError, match="inconsistent"):
        _resolve_pah_scaling(rad=rad, nH_flat=nH, Zd_arr=np.ones(1), ncells=1)


def test_h2gr_surface_area_normalizes_to_ism_complement_and_ignores_pah(make_spherical_model):
    """H2 grain surface area scales to the ISM complement and is unaffected by PAH fields."""
    model = make_spherical_model(
        r_edges_au=np.array([1.0, 2.0, 3.0, 4.0]),
        theta_edges_rad=np.array([0.5, 1.5]),
        phi_edges_rad=np.array([0.0, 1.0]),
        with_dust=True,
        gas_fields={
            "density": (1.0e4 * 1.4 * M_H, "g/cm^3"),
            "disk_mask": (np.array([0.0, 1.0, 0.5]).reshape(3, 1, 1), "dimensionless"),
        },
    )
    model.dust.add_component_from_mask("disk_mask", amin=Quantity(0.9, "um"), amax=Quantity(1.1, "um"), nbin=1, dust_to_gas_ratio=0.01)
    model.dust.add_component_from_mask("disk_mask", complement=True, amin=Quantity(0.09, "um"), amax=Quantity(0.11, "um"), nbin=1, dust_to_gas_ratio=0.01)
    rad = RadModel(model)

    Dh2gr, sigma, sigma_ref, meta = _resolve_h2_grain_scaling(rad=rad, Zd_arr=np.full(3, 9.0), ncells=3)
    assert sigma is not None and sigma_ref is not None
    assert meta["h2gr_source"] == "ordinary_dust_surface_area"
    np.testing.assert_allclose(Dh2gr, [1.0, 0.1, 0.55], rtol=1.0e-12)

    sigma_before = rad.compute_h2_formation_surface_area().to("cm^2").magnitude
    model.dust.add_pah_to_disk(f_pah_disk=0.01)
    np.testing.assert_allclose(rad.compute_h2_formation_surface_area().to("cm^2").magnitude, sigma_before)


def test_budget_projection_enforces_positivity_budgets_and_broadcasting():
    y = np.zeros((2, N_Y), dtype=np.float64)
    y[0, I_CO] = -1.0e-5
    y[0, [I_CP, I_CO_ICE, I_HCOP, I_CHX]] = 3.0e-4
    y[0, [I_OHX, I_OP]] = 5.0e-4
    y[1, I_CO] = 1.0e-5

    xCtot = np.array([1.0e-4, 1.0e-4])
    xOtot = np.array([2.0e-4, 2.0e-4])
    y_proj = project_gow17_state_to_budgets(y, xCtot=xCtot, xOtot=xOtot)
    assert np.all(y_proj >= 0.0)
    assert np.all(y_proj[:, [I_HCOP, I_CHX, I_CO, I_CO_ICE, I_CP]].sum(axis=1) <= xCtot * (1.0 + 1e-14))
    assert np.all(y_proj[:, [I_OHX, I_HCOP, I_CO, I_CO_ICE, I_OP]].sum(axis=1) <= xOtot * (1.0 + 1e-14))

    y3 = np.zeros((2, 3, N_Y), dtype=np.float64)
    y3[..., I_CO], y3[..., I_CP] = 2.0e-4, 1.0e-4
    y3[..., I_OHX], y3[..., I_OP] = 3.0e-4, 1.0e-4
    y3[..., I_HP] = -1.0e-3
    xC2 = np.array([[1.0e-4], [2.0e-4]])
    y3_proj = project_gow17_state_to_budgets(y3, xCtot=xC2, xOtot=2.5e-4)
    assert y3_proj.shape == y3.shape
    assert np.all(y3_proj[..., I_CO] + y3_proj[..., I_CP] <= np.broadcast_to(xC2, y3.shape[:-1]))
    np.testing.assert_allclose(y3_proj[..., I_OHX] + y3_proj[..., I_CO] + y3_proj[..., I_OP], 2.5e-4)
    assert np.all(y3_proj[..., I_HP] == 0.0)

    with pytest.raises(ValueError, match="15 species"):
        project_gow17_state_to_budgets(np.zeros((2, 14)), xCtot=1.0e-4)


def test_oxygen_budget_diagnostics_and_custom_carbon_validation():
    y = np.zeros((2, N_Y), dtype=np.float64)
    y[0, [I_CO, I_OHX]] = 1.0e-5
    y[1, [I_CO, I_CO_ICE, I_OP]] = 3.0e-4
    diag = gow17_budget_diagnostics(y, xCtot=np.array([1.0e-3, 1.0e-3]), xOtot=np.array([1.0e-3, 5.0e-4]), rtol=1.0e-12)
    assert diag["o_xO_neutral_min"] < 0.0
    assert diag["o_xO_accounted_max"] == pytest.approx(9.0e-4)
    assert diag["o_budget_violation"] == pytest.approx(4.0e-4)

    nH = Quantity(np.array([1.0e4]), "cm^-3")
    nH2 = Quantity(np.array([0.5e4]), "cm^-3")
    zeros = Quantity(np.array([0.0]), "cm^-3")
    nCO = Quantity(np.array([1.8 * X_C_TOT * 1.0e4]), "cm^-3")
    validate_chemistry_state(
        nH=nH, nH2=nH2, nHI=zeros, nC=zeros, nCplus=zeros, nco_total=nCO, X_C_tot=2.0 * X_C_TOT,
    )
    with pytest.raises(ValueError, match="Carbon budget violated"):
        validate_chemistry_state(
            nH=nH, nH2=nH2, nHI=zeros, nC=zeros, nCplus=zeros, nco_total=nCO, X_C_tot=0.5 * X_C_TOT,
        )


def test_timestepper_uses_1d_shielding_for_effectively_1d_mesh(monkeypatch):
    chi = np.linspace(1.0, 4.0, 4, dtype=np.float64).reshape(4, 1, 1)
    rad = _make_slab_rad(nx=4, length_cm=4.0e18, chi_arr=chi)
    monkeypatch.setattr(
        "diskbridge.chemistry.shielding.healpix_columns.compute_pdr_shielding_healpix",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("1-D slabs must not call HEALPix shielding")),
    )

    stepper = Gow17TimeStepper(rad, {**_BASE_STEPPER_CFG, "shielding_outer_1d": "min"})
    stepper.y_state[:, :] = 0.0
    stepper.y_state[:, I_H2], stepper.y_state[:, I_CO], stepper.y_state[:, I_CP] = 0.5, 1.0e-5, 1.0e-5

    y = np.asarray(stepper.y_state, dtype=np.float64)
    shape = rad.model.mesh.shape
    theta_h2_ref, theta_co_ref, theta_c_ref, _, _ = compute_pdr_shielding_1d(
        rad.model.mesh,
        stepper.nH_cm3,
        chi,
        visser=stepper.visser,
        nCO=(y[:, I_CO] * stepper.nH_flat).reshape(shape),
        nC=((stepper.xCtot_flat - y[:, I_CO] - y[:, I_CP]) * stepper.nH_flat).reshape(shape),
        nH2=(y[:, I_H2] * stepper.nH_flat).reshape(shape),
        b_H2_kms=stepper.b_H2_kms,
        b_CO_kms=stepper.b_CO_kms,
        b_H2_kms_grid=stepper.b_H2_kms_grid,
        b_CO_kms_grid=stepper.b_CO_kms_grid,
        outer="min",
    )
    _, _, _, theta_h2, theta_co, theta_c, Gph, _, _ = stepper._prepare_environment(y_state=y)
    np.testing.assert_allclose(theta_h2, theta_h2_ref.reshape(-1))
    np.testing.assert_allclose(theta_co, theta_co_ref.reshape(-1))
    np.testing.assert_allclose(theta_c, theta_c_ref.reshape(-1))
    np.testing.assert_allclose(Gph[:, IPH_CO], chi.reshape(-1) * theta_co_ref.reshape(-1))


@pytest.mark.skipif(
    not (RADFIELD_REF_DIR / "radfield_beamed.json").exists(),
    reason="GOW17 RadField::Beamed reference data not available",
)
def test_timestepper_incident_slab_photochemistry_and_pdes_attenuation(monkeypatch):
    cases = json.loads((RADFIELD_REF_DIR / "radfield_beamed.json").read_text(encoding="utf-8"))["cases"]
    case = next(c for c in cases if c["name"] == "av1_molecular_shielding")
    inp, ref = case["input"], case["output"]
    local_unatt = 0.5 * float(inp["G0_boundary"])
    Av = float(inp["NH_cm2"]) * float(inp["Zd"]) / 1.87e21

    monkeypatch.setattr(
        "diskbridge.chemistry.shielding.healpix_columns.compute_pdr_shielding_healpix",
        lambda **kw: (
            np.full(np.shape(kw["nH"]), float(ref["fs_H2"])),
            np.full(np.shape(kw["nH"]), float(ref["fs_CO"])),
            np.ones(np.shape(kw["nH"])),
            None,
            None,
        ),
    )

    rad = _make_slab_rad(nx=1, length_cm=1.0)
    rad.gas_temperature = Quantity(np.full((1, 1, 1), 50.0), "K")
    products = {
        name: Quantity(np.full((1, 1, 1), local_unatt), "dimensionless")
        for name in ("chi_broad", "G_CO_diss", "G_H2_diss", "G_C_ion", "G_CO_pdes")
    }
    products["F_CO_pdes_photon"] = Quantity(np.full((1, 1, 1), local_unatt), "1/(cm^2 s)")
    products["F_CO_pdes_photon_bands"] = Quantity(np.full((1, 1, 1, 1), local_unatt), "1/(cm^2 s)")
    rad.set_incident_uv_products(products=products, Av=Quantity(np.full((1, 1, 1), Av), "dimensionless"))

    stepper = Gow17TimeStepper(rad, _BASE_STEPPER_CFG)
    assert stepper.radiation_mode.name == "incident_slab_uv_products" and stepper.radiation_mode.uses_slab_dust is True
    _, _, _, theta_h2, theta_co, theta_c, Gph, GPE, GISRF = stepper._prepare_environment()

    np.testing.assert_allclose(theta_h2, [ref["fs_H2"]], rtol=1.0e-14)
    np.testing.assert_allclose(theta_co, [ref["fs_CO"]], rtol=1.0e-14)
    np.testing.assert_allclose(theta_c, [1.0], rtol=1.0e-14)
    np.testing.assert_allclose(Gph[0, :], ref["Gph"], rtol=1.0e-14)
    np.testing.assert_allclose(GPE, [ref["GPE"]], rtol=1.0e-14)
    np.testing.assert_allclose(GISRF, [local_unatt * np.exp(-1.8 * Av)], rtol=1.0e-14)
    assert GISRF[0] < float(ref["GISRF"])


def test_timestepper_computed_temperature_uses_evolved_state_for_shielding_linewidths():
    """Under temperature.mode='computed', shielding Doppler widths track evolved y_state[:, I_E]."""
    rad = _make_slab_rad(nx=2, length_cm=2.0e18, chi_arr=np.ones((2, 1, 1)))
    rad.dust_temperature = Quantity(np.full((2, 1, 1), 15.0), "K")
    rad.gas_temperature = Quantity(np.full((2, 1, 1), 15.0), "K")
    y_dust_prev = np.zeros((2, 1, 1, N_Y), dtype=np.float64)
    y_dust_prev[..., I_H2] = 0.5
    rad.gow17_y = y_dust_prev

    stepper = Gow17TimeStepper(rad, {**_BASE_STEPPER_CFG, "temperature": {"mode": "computed", "initial": "dust"}})
    assert np.all(stepper.y_state[:, I_E] > 0.0)

    xe = _electron_abundance(stepper.y_state)
    stepper.y_state[:, I_E] = _cv_cold(stepper.y_state[:, I_H2], xe) * np.full(2, 1600.0)
    stepper._prepare_environment()

    expected_b_h2 = float(_resolve_shielding_linewidth(np.full((2, 1, 1), 1600.0), np.full((2, 1, 1), 0.3))[0])
    assert stepper.b_H2_kms > 3.0
    assert stepper.b_H2_kms == pytest.approx(expected_b_h2, rel=1.0e-6)
