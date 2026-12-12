"""Check DiskBridge GOW17 chemistry against the original PDR slab output.

The machine-readable reference is copied from
``other_codes/pdr/out_example_simple``. The full two-density comparison and
diagnostic plots live in ``validation/gow17_fig2``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import diskbridge
import diskbridge.chemistry.models.gow17._gow17 as _gow17
from diskbridge._units import Quantity
from diskbridge.chemistry.api import run_chemistry
from diskbridge.model.core import Model, SubModel
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.model import RadModel


REF_DIR = Path(__file__).resolve().parents[1] / "reference" / "gow17_fig2_external_pdr"
SPEC_LIST_REF = ["He+", "OHx", "CHx", "CO", "C+", "HCO+", "H2", "H+", "H3+", "H2+", "S+", "Si+", "O+", "E"]
IDX_REF = {name: i for i, name in enumerate(SPEC_LIST_REF)}
EXTERNAL_PDR_RTOL = 1.0e-2

_BASE_SLAB_CONFIG = {
    "mode": "equilibrium",
    "temperature": {"mode": "computed", "initial": "gas_temperature"},
    "tmax": "6.32e16 s",
    "tmin": "3.16e12 s",
    "b_kms": 3.0,
    "NH_total": "1.0e22 cm^-2",
    "NH_min": "1.0e17 cm^-2",
    "logNH": True,
    "field_geo": 0,
    "isdust": True,
    "NCOeff_global": True,
    "bCO_L": True,
    "ion_rate": "2e-16 1/s",
    "gradv": 9.0e-14,
    "Leff_CO_max": 3.0e20,
    "reltol": 1.0e-2,
    "mxsteps": 5000000,
    "maxord": 3,
    "tolfac": 10.0,
    "isfsH2": True,
    "isfsCO": True,
    "isfsC": True,
    "fHplusgr": 0.6,
    "fHeplusgr": 0.6,
    "fCplusgr": 0.6,
    "fSplusgr": 0.6,
    "fSiplusgr": 0.6,
    "tolerances": {
        "abstol_default": 1.0e-9,
        "abstol_Heplus": 1.0e-15,
        "abstol_OHx": 1.0e-15,
        "abstol_CHx": 1.0e-15,
        "abstol_CO": 1.0e-15,
        "abstol_CO_ice": 1.0e-9,
        "abstol_Cplus": 1.0e-15,
        "abstol_HCOplus": 1.0e-30,
        "abstol_H2": 1.0e-8,
        "abstol_Hplus": 1.0e-15,
        "abstol_H3plus": 1.0e-15,
        "abstol_H2plus": 1.0e-15,
        "abstol_Splus": 1.0e-9,
        "abstol_Siplus": 1.0e-9,
        "abstol_Oplus": 1.0e-9,
    },
    "shielding_max_iter": 80,
}


def build_model(nH_cm3: float, NH: np.ndarray, chi0: float = 2.0):
    """Build 1D slab model matching the reference PDR Av = NH / 1.87e21 profile."""
    NH = np.asarray(NH, dtype=float)
    dNH = np.diff(NH)
    if not np.all(dNH > 0.0):
        raise ValueError("NH must be strictly increasing")
    dx = dNH / float(nH_cm3)
    x_edges_cm = np.concatenate(([0.0], np.cumsum(dx), [float(np.sum(dx) + dx[-1])]))

    mesh = Mesh.cartesian(
        x=Axis(edges=Quantity(x_edges_cm, "cm")),
        y=Axis(edges=Quantity([0.0, 1.0], "cm")),
        z=Axis(edges=Quantity([0.0, 1.0], "cm")),
    )
    shape = mesh.shape
    model = Model()
    model.coord_system = mesh.coord_system
    model.mesh = mesh
    model.gas = SubModel(model)
    rho = (Quantity(np.full(shape, float(nH_cm3)), "cm^-3") * (1.4 * diskbridge.units("m_H"))).to("g/cm^3")
    model.gas_register("density", Field("density", rho, ("x", "y", "z")))
    model.gas_register("sigma_d_per_H", Field("sigma_d_per_H", Quantity(np.full(shape, 1e-21), "cm^2"), ("x", "y", "z")))
    model.gas_register(
        "microturbulence",
        Field("microturbulence", Quantity(np.full(shape, 0.3), "km/s"), ("x", "y", "z"), attrs={"spatially_constant": True}),
    )

    radm = RadModel(model)
    radm.nH = Quantity(np.full(shape, float(nH_cm3)), "cm^-3")
    radm.gas_temperature = Quantity(np.full(shape, 100.0), "K")
    radm.dust_temperature = Quantity(np.full(shape, 10.0), "K")
    Av_arr = NH / 1.87e21
    radm.set_incident_uv(
        chi=Quantity(np.full(shape, float(chi0)), "dimensionless"),
        Av=Quantity(Av_arr.reshape(shape), "dimensionless"),
    )
    return radm, Quantity(Av_arr, "dimensionless")


def run_gow17_slab_equilibrium(
    radm: RadModel,
    nH: float,
    *,
    chi0: float,
    enable_co_phase: bool = False,
    extra_config: dict | None = None,
):
    """Run GOW17 slab equilibrium chemistry with shielding iterations."""
    radm.nco_gas = Quantity(np.full(radm.model.mesh.shape, 1e-12 * nH), "cm^-3")
    config = {**_BASE_SLAB_CONFIG, "chi0": chi0, "enable_co_phase": bool(enable_co_phase)}
    if enable_co_phase:
        config["co_phase"] = {
            "S_CO": 1.0,
            "Y_CO": 0.0,
            "enable_cruv_pdes": False,
            "enable_crdes_CO": False,
        }
    if extra_config:
        config.update(extra_config)
    res = run_chemistry(radm, model="gow17_slab_equilibrium", config=config, write=False)
    radm.nco_gas = res.number_densities["co"]
    return res


def test_native_slab_co_phase_pdes_and_carbon_shielding() -> None:
    """Cold dust forms CO ice, warm dust desorbs it, FUV pdes uses exp(-1.8 Av), and C shielding excludes CO ice."""
    NH = np.geomspace(1.0e17, 1.0e22, 32)
    cold_rad, _ = build_model(1000.0, NH, chi0=1.0)
    cold_res = run_gow17_slab_equilibrium(cold_rad, 1000.0, chi0=1.0, enable_co_phase=True)

    warm_rad, _ = build_model(1000.0, NH, chi0=1.0)
    warm_rad.dust_temperature = Quantity(np.full(warm_rad.model.mesh.shape, 100.0), "K")
    warm_res = run_gow17_slab_equilibrium(warm_rad, 1000.0, chi0=1.0, enable_co_phase=True)
    assert float(np.max(cold_res.abundances["co_ice"].magnitude)) > 1.0e-5
    assert float(np.max(warm_res.abundances["co_ice"].magnitude)) < 1.0e-12

    NH_slab = cold_res.fields["NH_slab"].to("cm^-2").magnitude.reshape(-1)
    np.testing.assert_allclose(
        cold_res.fields["G_CO_pdes"].magnitude.reshape(-1),
        np.exp(-1.8 * NH_slab / 1.87e21),
        rtol=2.0e-15,
        atol=0.0,
    )

    y = np.asarray(cold_rad.gow17_y, dtype=np.float64).reshape(-1, _gow17.N_Y)
    theta_c = cold_res.fields["theta_c"].magnitude.reshape(-1)
    x_c_neutral = np.maximum(
        1.6e-4 - (y[:, _gow17.I_HCOP] + y[:, _gow17.I_CHX] + y[:, _gow17.I_CO] + y[:, _gow17.I_CO_ICE] + y[:, _gow17.I_CP]),
        0.0,
    )
    expected_theta_c = np.empty_like(theta_c)
    N_H2 = N_C = 0.0
    for i in range(NH_slab.size):
        y_h2 = 1.17e-8 * (1.2e-14 * 2.0 * N_H2)
        expected_theta_c[i] = np.exp(-1.6e-17 * N_C) * np.exp(-y_h2) / (1.0 + y_h2)
        if i + 1 < NH_slab.size:
            dNH = NH_slab[i + 1] - NH_slab[i]
            N_H2 += y[i, _gow17.I_H2] * dNH
            N_C += x_c_neutral[i] * dNH
    np.testing.assert_allclose(theta_c, expected_theta_c, rtol=2.0e-14, atol=1.0e-15)


@pytest.fixture(scope="module")
def reference_nH100():
    NH_full = np.loadtxt(REF_DIR / "colH_arr.dat")
    slab = np.loadtxt(REF_DIR / "slab000000.dat")
    return NH_full / 1.87e21, slab


@pytest.fixture(scope="module")
def diskbridge_nH100(reference_nH100):
    Av_ref, _ = reference_nH100
    radm, Av_db = build_model(100.0, np.asarray(Av_ref * 1.87e21, dtype=float), chi0=1.0)
    assert sum(int(n) > 1 for n in radm.ensure_nH().shape) == 1
    res = run_gow17_slab_equilibrium(radm, 100.0, chi0=1.0)
    return Av_db, np.asarray(radm.gow17_y).reshape(-1, _gow17.N_Y), res


@pytest.mark.skipif(not REF_DIR.exists(), reason="Reference data not available")
class TestGOW17Fig2Regression:
    """Regression tests against the original GOW17-style PDR calculation."""

    def test_converges_and_conserves_carbon_budget(self, diskbridge_nH100) -> None:
        _Av_db, Y, res = diskbridge_nH100
        assert int(res.meta.get("n_fail", -1)) == 0
        assert int(res.meta.get("max_status", 1)) == 0
        C_solved = Y[:, _gow17.I_CO] + Y[:, _gow17.I_CP] + Y[:, _gow17.I_CHX] + Y[:, _gow17.I_HCOP] + Y[:, _gow17.I_CO_ICE]
        assert np.all(C_solved <= 1.6e-4 * 1.01)
        assert np.all(1.6e-4 - C_solved >= -1.0e-10)

    @pytest.mark.parametrize(
        "species,idx_db",
        [
            ("CO", _gow17.I_CO),
            ("C+", _gow17.I_CP),
            ("H2", _gow17.I_H2),
            ("He+", _gow17.I_HEP),
            ("OHx", _gow17.I_OHX),
            ("CHx", _gow17.I_CHX),
            ("HCO+", _gow17.I_HCOP),
        ],
    )
    def test_species_match_external_pdr_reference(self, species, idx_db, diskbridge_nH100, reference_nH100) -> None:
        _Av_ref, slab_ref = reference_nH100
        _Av_db, Y, _res = diskbridge_nH100
        ref_vals = np.asarray(slab_ref[:, IDX_REF[species]], dtype=float)
        db_vals = np.asarray(Y[:, idx_db], dtype=float)
        assert ref_vals.shape == db_vals.shape and np.all(np.isfinite(db_vals))
        nonzero = ref_vals != 0.0
        if np.any(nonzero):
            rel = np.abs(db_vals[nonzero] - ref_vals[nonzero]) / np.abs(ref_vals[nonzero])
            assert float(np.max(rel)) <= EXTERNAL_PDR_RTOL
        if np.any(~nonzero):
            assert np.all(db_vals[~nonzero] == 0.0)


def test_slab_actual_uv_diagnostics_and_zd_scaling():
    """Slab UV diagnostics include dust attenuation and Zd != 1 does not double-scale Av."""
    NH = np.geomspace(1.0e19, 1.0e22, 8)
    radm, Av_db = build_model(1.0e4, NH, chi0=1.0)
    Zd = 0.25
    config = {
        k: v for k, v in _BASE_SLAB_CONFIG.items() if k not in ("NH_total", "NH_min", "tolerances", "mxsteps", "maxord", "tolfac")
    }
    config.update({"Zd": Zd, "Zg": 1.0, "shielding_max_iter": 10})
    res = run_chemistry(radm, model="gow17_slab_equilibrium", config=config, write=False)
    NH_slab = res.fields["NH_slab"].to("cm^-2").magnitude.reshape(-1)
    Av_eff = NH_slab * Zd / 1.87e21
    np.testing.assert_allclose(Av_eff[0], float(Av_db.magnitude[0]), rtol=1.0e-12)
    assert float(res.meta["NH_total"]) == pytest.approx(float(NH[-1] / Zd), rel=1.0e-12)
    for field, coeff, theta in (
        ("G_CO_diss_actual", 3.88, "theta_co"),
        ("G_C_ion_actual", 3.76, "theta_c"),
        ("G_H2_diss_actual", 4.18, "theta_h2"),
    ):
        np.testing.assert_allclose(
            res.fields[field].magnitude.reshape(-1),
            np.exp(-coeff * Av_eff) * res.fields[theta].magnitude.reshape(-1),
            rtol=1.0e-12,
        )
