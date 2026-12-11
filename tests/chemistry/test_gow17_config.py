"""Tests for GOW17 configuration defaults, validation guards, H2 grain area, and elemental budgets."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge._config import resolve_model_config
from diskbridge._constants import M_H
from diskbridge._units import Quantity
from diskbridge.chemistry.models.gow17.model import (
    I_CHX,
    I_CO,
    I_CO_ICE,
    I_CP,
    I_HCOP,
    I_HP,
    I_OHX,
    I_OP,
    N_Y,
    PAH_MASS_G_DEFAULT,
    PAH_X_ISM_DEFAULT,
    _resolve_h2_grain_scaling,
    _resolve_pah_scaling,
    _resolve_temperature_config,
    run_gow17,
)
from diskbridge.chemistry.models.gow17.validation import (
    gow17_budget_diagnostics,
    project_gow17_state_to_budgets,
)
from diskbridge.model.field import Field
from diskbridge.radmc3d.model import RadModel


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

    # Multi-dimensional shape preservation and cell-budget broadcasting.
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


def test_oxygen_budget_diagnostics_report_valid_and_violating_states():
    y = np.zeros((2, N_Y), dtype=np.float64)
    y[0, [I_CO, I_OHX]] = 1.0e-5
    y[1, [I_CO, I_CO_ICE, I_OP]] = 3.0e-4
    diag = gow17_budget_diagnostics(y, xCtot=np.array([1.0e-3, 1.0e-3]), xOtot=np.array([1.0e-3, 5.0e-4]), rtol=1.0e-12)
    assert diag["o_xO_neutral_min"] < 0.0
    assert diag["o_xO_accounted_max"] == pytest.approx(9.0e-4)
    assert diag["o_budget_violation"] == pytest.approx(4.0e-4)
