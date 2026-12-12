"""Tests for GOW17 UV radiation assembly and Gow17TimeStepper dispatch.

Protects unshielded photodesorption flux handling, exclusion of CO ice from
gas-carbon shielding columns, 1-D slab shielding dispatch, incident-slab
RadField::Beamed attenuation, and grain-recombination factor forwarding.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge._constants import M_H
from diskbridge._units import Quantity
from diskbridge.chemistry.models.gow17.model import (
    I_CO,
    I_CO_ICE,
    I_CP,
    I_H2,
    IPH_CO,
    N_Y,
    _compute_shielding_and_gph,
)
from diskbridge.chemistry.models.gow17.timestep import Gow17TimeStepper
from diskbridge.chemistry.shielding.columns_1d import compute_pdr_shielding_1d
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


def _call_shielding_and_gph(*, y_flat: np.ndarray, shape: tuple[int, ...] = (2,), **overrides):
    ncells = int(np.prod(shape))
    ones = np.ones(ncells, dtype=np.float64)
    nH = overrides.pop("nH_flat", np.full(ncells, 1.0e4, dtype=np.float64))
    chi = overrides.pop("chi_dust_flat", ones)
    return _compute_shielding_and_gph(
        y_flat=y_flat,
        nH_flat=nH,
        chi_dust_flat=chi,
        G_CO_diss_flat=overrides.pop("G_CO_diss_flat", ones),
        G_H2_diss_flat=overrides.pop("G_H2_diss_flat", ones),
        G_C_ion_flat=overrides.pop("G_C_ion_flat", ones),
        G_CO_pdes_flat=overrides.pop("G_CO_pdes_flat", ones),
        F_CO_pdes_photon_flat=overrides.pop("F_CO_pdes_photon_flat", ones),
        xCtot_flat=overrides.pop("xCtot_flat", np.full(ncells, 1.0e-4, dtype=np.float64)),
        Zd_arr=ones,
        shape=shape,
        ncells=ncells,
        rad=overrides.pop("rad", SimpleNamespace(model=SimpleNamespace(mesh=object()))),
        nH_cm3=nH.reshape(shape),
        chi_dust_arr=chi.reshape(shape),
        visser=overrides.pop("visser", None),
        b_H2_kms=1.0,
        b_CO_kms=1.0,
        b_H2_kms_grid=None,
        b_CO_kms_grid=None,
        nside=1,
        **overrides,
    )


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


def test_co_pdes_radiation_assembly_keeps_photodesorption_flux_unshielded(monkeypatch):
    shape = (2,)
    theta_co = np.array([0.25, 1.0], dtype=np.float64)
    monkeypatch.setattr(
        "diskbridge.chemistry.shielding.healpix_columns.compute_pdr_shielding_healpix",
        lambda **kwargs: (np.ones(shape), theta_co.reshape(shape), np.ones(shape), None, None),
    )

    y = np.zeros((2, N_Y), dtype=np.float64)
    y[:, I_CO], y[:, I_H2] = 1.0e-6, 0.1
    F_raw = np.array([100.0, 200.0], dtype=np.float64)
    G_CO_diss = np.array([3.0, 4.0], dtype=np.float64)

    theta_h2, theta_co_out, theta_c, Gph, GPE, F_pdes = _call_shielding_and_gph(
        y_flat=y, G_CO_diss_flat=G_CO_diss, F_CO_pdes_photon_flat=F_raw
    )
    np.testing.assert_allclose(theta_co_out, theta_co)
    np.testing.assert_allclose(F_pdes, F_raw)
    np.testing.assert_allclose(Gph[:, IPH_CO], G_CO_diss * theta_co)
    np.testing.assert_allclose(GPE, 1.0)
    np.testing.assert_allclose(theta_h2, 1.0)
    np.testing.assert_allclose(theta_c, 1.0)


def test_healpix_shielding_receives_gas_carbon_without_co_ice(monkeypatch):
    """CO ice belongs to the elemental budget, not C or CO shielding columns."""
    captured = {}

    def fake_healpix(**kwargs):
        captured["nC"] = np.asarray(kwargs["nC"], dtype=np.float64).copy()
        captured["nCO"] = np.asarray(kwargs["nCO"], dtype=np.float64).copy()
        ones = np.ones((2,), dtype=np.float64)
        return ones, ones, ones, None, None

    monkeypatch.setattr("diskbridge.chemistry.shielding.healpix_columns.compute_pdr_shielding_healpix", fake_healpix)
    y = np.zeros((2, N_Y), dtype=np.float64)
    y[:, I_CO], y[:, I_CO_ICE], y[:, I_CP], y[:, I_H2] = [1e-5, 2e-5], [3e-5, 4e-5], [5e-5, 6e-5], 0.5
    nH = np.array([1.0e3, 2.0e3], dtype=np.float64)
    xCtot = np.full(2, 1.6e-4, dtype=np.float64)

    _call_shielding_and_gph(y_flat=y, nH_flat=nH, xCtot_flat=xCtot, visser=object())
    np.testing.assert_allclose(captured["nC"].reshape(-1), (xCtot - y[:, I_CO] - y[:, I_CO_ICE] - y[:, I_CP]) * nH)
    np.testing.assert_allclose(captured["nCO"].reshape(-1), y[:, I_CO] * nH)


def test_timestepper_uses_1d_shielding_for_effectively_1d_mesh(monkeypatch):
    chi = np.linspace(1.0, 4.0, 4, dtype=np.float64).reshape(4, 1, 1)
    rad = _make_slab_rad(nx=4, length_cm=4.0e18, chi_arr=chi)
    monkeypatch.setattr(
        "diskbridge.chemistry.shielding.healpix_columns.compute_pdr_shielding_healpix",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("1-D slabs must not call HEALPix shielding")),
    )

    stepper = Gow17TimeStepper(rad, {**_BASE_STEPPER_CFG, "shielding_outer_1d": "min"})
    stepper.y_state[:, :] = 0.0
    stepper.y_state[:, I_H2] = 0.5
    stepper.y_state[:, I_CO] = 1.0e-5
    stepper.y_state[:, I_CP] = 1.0e-5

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


def test_timestepper_forwards_configured_grain_recombination_factors(monkeypatch):
    """Gow17TimeStepper reads f*plusgr and fCplusCR from resolved config rather than hardcoding 1.0."""
    rad = _make_slab_rad(nx=2, length_cm=2.0e18, chi_arr=np.ones((2, 1, 1)))
    keys = ("fHplusgr", "fCplusgr", "fHeplusgr", "fSplusgr", "fSiplusgr", "fCplusCR")
    captured: list[dict[str, float]] = []

    def fake_solve(**kwargs):
        captured.append({k: float(kwargs[k]) for k in keys})
        y0 = np.asarray(kwargs["y0"], dtype=np.float64)
        return {"y": y0.copy(), "status": np.zeros(y0.shape[0], dtype=np.int32)}

    monkeypatch.setattr("diskbridge.chemistry.models.gow17._gow17.solve_batch_time", fake_solve)
    monkeypatch.setattr("diskbridge.chemistry.models.gow17._gow17.solve_batch_equilibrium", fake_solve)

    cfg = {**_BASE_STEPPER_CFG, "astrochem_n_updates": 1, "shielding_max_iter": 1}
    stepper = Gow17TimeStepper(rad, cfg)
    stepper.step(1.0e10)
    stepper.solve_equilibrium()
    assert len(captured) >= 2
    assert all(all(c[k] == pytest.approx(0.6) for k in keys[:-1]) and c["fCplusCR"] == pytest.approx(1.0) for c in captured)

    captured.clear()
    stepper_ov = Gow17TimeStepper(rad, {**cfg, "fHplusgr": 0.42, "fCplusgr": 0.35, "fCplusCR": 0.75})
    stepper_ov.step(1.0e10)
    stepper_ov.solve_equilibrium()
    assert all(
        c["fHplusgr"] == pytest.approx(0.42)
        and c["fCplusgr"] == pytest.approx(0.35)
        and c["fHeplusgr"] == pytest.approx(0.6)
        and c["fCplusCR"] == pytest.approx(0.75)
        for c in captured
    )


def test_timestepper_computed_temperature_uses_evolved_state_for_shielding_linewidths():
    """Under temperature.mode='computed', shielding Doppler widths track evolved y_state[:, I_E]."""
    from diskbridge.chemistry.models.gow17.model import (
        I_E,
        _cv_cold,
        _electron_abundance,
        _resolve_shielding_linewidth,
    )

    rad = _make_slab_rad(nx=2, length_cm=2.0e18, chi_arr=np.ones((2, 1, 1)))
    rad.dust_temperature = Quantity(np.full((2, 1, 1), 15.0), "K")
    rad.gas_temperature = Quantity(np.full((2, 1, 1), 15.0), "K")
    # Warm-start from a prior const_temp state where I_E == 0.0 -> must initialize positive I_E.
    y_dust_prev = np.zeros((2, 1, 1, N_Y), dtype=np.float64)
    y_dust_prev[..., I_H2] = 0.5
    rad.gow17_y = y_dust_prev

    cfg = {**_BASE_STEPPER_CFG, "temperature": {"mode": "computed", "initial": "dust"}}
    stepper = Gow17TimeStepper(rad, cfg)
    assert np.all(stepper.y_state[:, I_E] > 0.0)

    # Evolve gas energy to 1600 K while dust stays at 15 K.
    T_evolved = np.full(2, 1600.0, dtype=np.float64)
    xe = _electron_abundance(stepper.y_state)
    stepper.y_state[:, I_E] = _cv_cold(stepper.y_state[:, I_H2], xe) * T_evolved
    stepper._prepare_environment()

    expected_b_h2 = float(
        _resolve_shielding_linewidth(
            np.full((2, 1, 1), 1600.0),
            np.full((2, 1, 1), 0.3),
        )[0]
    )
    assert stepper.b_H2_kms > 3.0
    assert stepper.b_H2_kms == pytest.approx(expected_b_h2, rel=1.0e-6)
