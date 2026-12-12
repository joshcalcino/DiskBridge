"""Tests for the native C++ batch GOW17 solver and thermal-rate scalings.

Protects batch equilibrium convergence, photochemical UV scaling, thermal
evolution (`const_temp=False`), isolated `Zgd`/`Dpah`/`Dh2gr` thermal rate
scalings in `eval_rhs_batch`, and exposed C++ species index constants.
"""

from __future__ import annotations

import numpy as np
import pytest

import diskbridge.chemistry.models.gow17._gow17 as _gow17
from diskbridge._constants import F_DRAINE, K_B


def test_batch_equilibrium_converges_and_responds_to_uv_scaling(gow17_batch_kwargs):
    ncells = 4
    result = _gow17.solve_batch_equilibrium(**gow17_batch_kwargs(ncells))
    assert result["y"].shape == (ncells, _gow17.N_Y)
    assert result["status"].shape == (ncells,)
    assert np.all(result["status"] == 0)
    assert np.all(np.isfinite(result["y"])) and np.all(result["y"][:, : _gow17.I_E] >= 0)

    low = _gow17.solve_batch_equilibrium(
        **gow17_batch_kwargs(
            2,
            GPE=np.full(2, 0.1),
            F_CO_pdes_photon=np.full(2, 0.1 * float(F_DRAINE)),
            Gph=np.full((2, _gow17.N_PH), 0.1),
        )
    )
    high = _gow17.solve_batch_equilibrium(
        **gow17_batch_kwargs(
            2,
            GPE=np.ones(2),
            F_CO_pdes_photon=np.full(2, float(F_DRAINE)),
            Gph=np.ones((2, _gow17.N_PH)),
        )
    )
    assert low["y"][:, _gow17.I_CO].mean() > high["y"][:, _gow17.I_CO].mean()


def test_batch_thermo_evolution_converges_to_physical_temperature(
    gow17_default_y0, gow17_set_energy_temperature, gow17_batch_kwargs
):
    ncells = 4
    Tgas = np.full(ncells, 50.0, dtype=np.float64)
    y0 = gow17_set_energy_temperature(gow17_default_y0(ncells), Tgas)
    result = _gow17.solve_batch_equilibrium(
        **gow17_batch_kwargs(ncells, y0=y0, Tgas=Tgas, const_temp=False, isDust_cooling=True)
    )
    assert np.all(result["status"] == 0)
    y_out = result["y"]
    assert np.all(np.isfinite(y_out)) and np.all(y_out[:, : _gow17.I_E] >= 0)
    E_out = y_out[:, _gow17.I_E]
    assert np.all(E_out > 0)

    xe_out = sum(
        y_out[:, idx]
        for idx in (
            _gow17.I_HEP, _gow17.I_CP, _gow17.I_HCOP, _gow17.I_HP,
            _gow17.I_H3P, _gow17.I_H2P, _gow17.I_SP, _gow17.I_SIP, _gow17.I_OP,
        )
    )
    xH2_out = y_out[:, _gow17.I_H2]
    T_out = E_out / (1.5 * K_B * ((1.0 - 2.0 * xH2_out) + xH2_out + _gow17.XHE + xe_out))
    assert np.all((T_out > 0.0) & (T_out < 1.0e6))


def test_zgd_scales_only_gas_dust_exchange_with_correct_sign(
    gow17_default_y0, gow17_set_energy_temperature, gow17_rhs_kwargs
):
    Tgas = np.full(2, 40.0, dtype=np.float64)
    y = gow17_set_energy_temperature(gow17_default_y0(2), Tgas)
    res = _gow17.eval_rhs_batch(
        **gow17_rhs_kwargs(
            2, y=y, nH=np.full(2, 1.0e8), Tgas=Tgas, Tdust=np.full(2, 10.0),
            Zd=np.full(2, 3.0), Zgd=np.array([1.0, 2.0]), GPE=np.full(2, 0.5),
            F_CO_pdes_photon=np.zeros(2), Gph=np.full((2, _gow17.N_PH), 0.5), const_temp=False,
        )
    )
    thermo = np.asarray(res["thermo_rates"], dtype=np.float64)
    assert np.all(res["status"] == 0)
    assert thermo[1, 11] == pytest.approx(2.0 * thermo[0, 11])
    for col in (1, 2, 12):
        assert thermo[1, col] == pytest.approx(thermo[0, col])

    T3 = np.array([40.0, 5.0, 40.0], dtype=np.float64)
    res_sign = _gow17.eval_rhs_batch(
        **gow17_rhs_kwargs(
            3, y=gow17_set_energy_temperature(gow17_default_y0(3), T3), nH=np.full(3, 1.0e8),
            Tgas=T3, Tdust=np.full(3, 10.0), Zgd=np.array([1.0, 1.0, 0.0]),
            F_CO_pdes_photon=np.zeros(3), const_temp=False,
        )
    )
    gdust = np.asarray(res_sign["thermo_rates"], dtype=np.float64)[:, 11]
    assert gdust[0] > 0.0 and gdust[1] < 0.0 and gdust[2] == 0.0


def test_dpah_and_dh2gr_isolate_photoelectric_recombination_and_h2_heating(
    gow17_default_y0, gow17_set_energy_temperature, gow17_rhs_kwargs
):
    T2 = np.full(2, 60.0, dtype=np.float64)
    res_pah = _gow17.eval_rhs_batch(
        **gow17_rhs_kwargs(
            2, y=gow17_set_energy_temperature(gow17_default_y0(2), T2), nH=np.full(2, 1.0e4),
            Tgas=T2, Tdust=np.full(2, 10.0), Dpah=np.array([1.0, 0.01]),
            F_CO_pdes_photon=np.zeros(2), const_temp=False, isDust_cooling=False,
        )
    )
    tp = np.asarray(res_pah["thermo_rates"], dtype=np.float64)
    assert np.all(res_pah["status"] == 0) and tp[0, 1] > 0.0 and tp[0, 12] > 0.0
    assert tp[1, 1] == pytest.approx(0.01 * tp[0, 1])
    assert tp[1, 12] == pytest.approx(0.01 * tp[0, 12])

    T3 = np.full(3, 60.0, dtype=np.float64)
    res_h2 = _gow17.eval_rhs_batch(
        **gow17_rhs_kwargs(
            3, y=gow17_set_energy_temperature(gow17_default_y0(3), T3), nH=np.full(3, 1.0e4),
            Tgas=T3, Tdust=np.full(3, 10.0), Dh2gr=np.array([0.0, 0.5, 2.0]),
            F_CO_pdes_photon=np.zeros(3), const_temp=False, isDust_cooling=False,
        )
    )
    th = np.asarray(res_h2["thermo_rates"], dtype=np.float64)
    assert np.all(res_h2["status"] == 0)
    assert th[0, 2] == pytest.approx(0.0) and th[1, 2] > 0.0
    assert th[2, 2] == pytest.approx(4.0 * th[1, 2])


def test_species_indices_values():
    """Species indices and helium abundance match the C++ GOW17 layout."""
    assert (_gow17.I_HEP, _gow17.I_CO, _gow17.I_CP, _gow17.I_H2, _gow17.I_E, _gow17.XHE) == (
        0, 3, 4, 6, _gow17.N_Y - 1, 0.1
    )
