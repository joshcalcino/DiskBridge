"""Tests for directional Omukai CO-cooling reduction and batch dispatch."""

from __future__ import annotations

import numpy as np
import pytest

import diskbridge.chemistry.models.gow17._gow17 as _gow17
from diskbridge.chemistry.models.gow17.model import _apply_sobolev_limit_and_stats_inplace


def test_hybrid_column_uses_smaller_finite_or_sobolev_limit():
    columns = np.array([[10.0, 10.0, 10.0], [7.0, 8.0, 9.0]])
    density = np.array([4.0, 0.0])
    gradient = np.array([[0.0, 1.0, 0.2], [3.0, 0.0, 2.0]])

    invalid, limited, fmin, fmax, hmin, hmax = _apply_sobolev_limit_and_stats_inplace(
        columns, density, gradient
    )

    np.testing.assert_allclose(columns[0], [10.0, 4.0, 10.0])
    np.testing.assert_allclose(columns[1], 0.0)
    assert invalid == 0 and limited == 1
    assert fmin == 7.0 and fmax == 10.0
    assert hmin == 0.0 and hmax == 10.0


def test_equivalent_column_reproduces_direction_averaged_cooling():
    columns = np.array([[0.0, 1.0e9, 1.0e12, 1.0e14]], dtype=np.float64)
    result = _gow17.reduce_directional_co_cooling(
        temperature=np.array([35.0]),
        nHI=np.array([1.0e3]),
        nH2=np.array([1.0e5]),
        ne=np.array([1.0]),
        columns=columns,
    )
    equivalent = float(result["NCOeff_equivalent"][0])
    assert columns.min() <= equivalent <= columns.max()
    assert result["equivalent_cooling_coefficient"][0] == pytest.approx(
        result["mean_cooling_coefficient"][0], rel=1.0e-9
    )
    assert equivalent != pytest.approx(float(np.mean(columns)), rel=1.0e-3)
    assert result["local_bracket_fallback_cells"] == 0


def test_nonmonotone_cooling_uses_nearest_local_bracket():
    """A shallow table cusp must not make the equivalent inverse fail."""
    q_columns = np.array([13.4] + [14.5] * 10 + [14.9])
    columns = ((10.0**q_columns - 1.0e13) / 1.0e5)[None, :]
    result = _gow17.reduce_directional_co_cooling(
        temperature=np.array([181.3438239963781]),
        nHI=np.array([4.5724237533450216e7]),
        nH2=np.array([5.715535435794391e6]),
        ne=np.array([5.7316818234005095e3]),
        columns=columns,
    )

    equivalent = float(result["NCOeff_equivalent"][0])
    q_equivalent = np.log10(equivalent * 1.0e5 + 1.0e13)
    assert result["local_bracket_fallback_cells"] == 1
    assert result["equivalent_cooling_coefficient"][0] == pytest.approx(
        result["mean_cooling_coefficient"][0], rel=1.0e-9
    )
    assert q_columns.min() <= q_equivalent <= q_columns.max()
    assert q_equivalent < 14.5


def test_zero_directional_columns_return_thin_limit():
    result = _gow17.reduce_directional_co_cooling(
        temperature=np.array([20.0]),
        nHI=np.array([10.0]),
        nH2=np.array([1.0e4]),
        ne=np.array([0.1]),
        columns=np.zeros((1, 12), dtype=np.float64),
    )

    assert result["NCOeff_equivalent"][0] == 0.0


def test_batch_rhs_uses_external_effective_column(gow17_rhs_kwargs):
    temperature = np.array([40.0])
    y = np.zeros((1, _gow17.N_Y), dtype=np.float64)
    y[:, _gow17.I_CO] = 1.0e-4
    y[:, _gow17.I_H2] = 0.45
    cv = 1.5 * 1.380649e-16 * (0.1 + 0.45 + _gow17.XHE + 1.0e-8)
    y[:, _gow17.I_E] = cv * temperature

    common = dict(
        y=y,
        nH=np.array([1.0e6]),
        Tgas=temperature,
        GPE=np.zeros(1),
        F_CO_pdes_photon=np.zeros(1),
        Gph=np.zeros((1, _gow17.N_PH)),
        sigma_d_CO_per_H=np.zeros(1),
        const_temp=False,
        use_NCOeff_external=True,
        isDust_cooling=False,
        fHplusgr=0.6,
        fCplusgr=0.6,
        fHeplusgr=0.6,
        fSplusgr=0.6,
        fSiplusgr=0.6,
        co_S_CO=0.0,
    )
    thin = _gow17.eval_rhs_batch(**gow17_rhs_kwargs(1, NCOeff_external=np.array([0.0]), **common))
    trapped = _gow17.eval_rhs_batch(**gow17_rhs_kwargs(1, NCOeff_external=np.array([1.0e14]), **common))
    assert thin["status"][0] == 0
    assert trapped["status"][0] == 0
    assert thin["thermo_rates"][0, 9] > trapped["thermo_rates"][0, 9]


def test_omukai_table_endpoints_avoid_oob_underflow_and_preserve_high_column_lte():
    """Exact table start T=10K / logN=14 and high-column logN=25 LTE plateau remain well-behaved."""
    # Exact table lower boundaries: TCO_[0] = 10.0 K and log10(N*1e5 + 1e13) = 14.0 (N = 9e8).
    res_lo = _gow17.reduce_directional_co_cooling(
        temperature=np.array([9.999999, 10.0, 10.000001]),
        nHI=np.full(3, 10.0),
        nH2=np.full(3, 1.0e4),
        ne=np.full(3, 1.0e-3),
        columns=np.full((3, 4), 9.0e8),
    )
    assert np.all(np.isfinite(res_lo["mean_cooling_coefficient"]))
    assert res_lo["mean_cooling_coefficient"][1] == pytest.approx(
        res_lo["mean_cooling_coefficient"][0], rel=1.0e-4
    )
    assert res_lo["mean_cooling_coefficient"][1] == pytest.approx(
        res_lo["mean_cooling_coefficient"][2], rel=1.0e-4
    )

    # Above log10(NCOeff*1e5)=19, clamped alpha preserves monotonic approach to LTE at T=300K.
    nH2_vals = np.array([1.0e9, 1.0e11, 1.0e13])
    res_hi = _gow17.reduce_directional_co_cooling(
        temperature=np.full(3, 300.0),
        nHI=np.zeros(3),
        nH2=nH2_vals,
        ne=np.zeros(3),
        columns=np.full((3, 4), (1.0e26 - 1.0e13) / 1.0e5),
    )
    rates_per_h2 = res_hi["mean_cooling_coefficient"] * nH2_vals
    assert np.all(np.diff(rates_per_h2) >= 0.0)


def test_rhs_diagnostics_account_for_dust_to_gas_heating(gow17_rhs_kwargs):
    """Negative GDust (Tgas < Tdust) is included in thermal_heating_dust and heating_total."""
    from diskbridge.chemistry.models.gow17.model import _compute_rhs_residual_diagnostics

    Tgas = np.array([20.0], dtype=np.float64)
    Tdust = np.array([80.0], dtype=np.float64)
    y = np.zeros((1, _gow17.N_Y), dtype=np.float64)
    y[:, _gow17.I_H2] = 0.5
    y[:, _gow17.I_CO] = 1.4e-4
    cv = 1.5 * 1.380649e-16 * (0.5 + _gow17.XHE)
    y[:, _gow17.I_E] = cv * Tgas
    kw = gow17_rhs_kwargs(
        1,
        y=y,
        nH=np.array([1.0e8]),
        Tgas=Tgas,
        Tdust=Tdust,
        GPE=np.zeros(1),
        Gph=np.zeros((1, _gow17.N_PH)),
        F_CO_pdes_photon=np.zeros(1),
        ion_rate=np.zeros(1),
        const_temp=False,
    )
    fields, diag = _compute_rhs_residual_diagnostics(
        y_out=y,
        nH_flat=kw["nH"],
        Tgas_flat=Tgas,
        Tdust_flat=Tdust,
        Zd_arr=kw["Zd"],
        D_pah_arr=kw["Dpah"],
        Dh2gr_arr=kw["Dh2gr"],
        Zgd_arr=kw["Zgd"],
        Zg_arr=kw["Zg"],
        ion_rate_arr=kw["ion_rate"],
        GPE=kw["GPE"],
        GISRF=kw["F_CO_pdes_photon"],
        Gph=kw["Gph"],
        sigma_d_CO_per_H=kw["sigma_d_CO_per_H"],
        const_temp=False,
        gradv_arr=kw["gradv"],
        Leff_CO_max_arr=kw["Leff_CO_max"],
        NCOeff_external_arr=kw["NCOeff_external"],
        use_NCOeff_external=False,
        isDust_cooling=True,
        isCoolingCOThin=False,
        fH2gr=1.0,
        fHplusgr=1.0,
        fCplusgr=1.0,
        fHeplusgr=1.0,
        fSplusgr=1.0,
        fSiplusgr=1.0,
        fCplusCR=1.0,
        co_phase_kw={
            "co_E_bind_co": kw["co_E_bind_co"],
            "co_nu0_co": kw["co_nu0_co"],
            "co_Y_CO": kw["co_Y_CO"],
            "co_N_SURF": kw["co_N_SURF"],
            "co_N_LAY": kw["co_N_LAY"],
            "co_S_CO": 0.0,
            "co_F_CRUV_CO_pdes": kw["co_F_CRUV_CO_pdes"],
            "co_k_crdes_CO": kw["co_k_crdes_CO"],
        },
        abstol=np.full(_gow17.N_Y, 1.0e-15, dtype=np.float64),
        reltol=1.0e-4,
        t_resid=0.0,
        shape=(1,),
    )
    h_tot = float(fields["thermal_heating_total"].magnitude[0])
    c_tot = float(fields["thermal_cooling_total"].magnitude[0])
    res = float(fields["thermal_balance_residual"].magnitude[0])
    h_dust = float(fields["thermal_heating_dust"].magnitude[0])
    assert h_dust > 0.0
    assert diag["thermal_heating_process_id_map"][int(fields["thermal_heating_dominant_id"].magnitude[0])] == "dust"
    assert h_tot - c_tot == pytest.approx(res, rel=1.0e-12)
