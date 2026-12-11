"""Tests for the native C++ batch GOW17 solver and thermal-rate scalings.

Protects batch equilibrium convergence, radiation scaling, thermal evolution,
gas-dust / PAH / H2-grain scaling isolation, and exposed species indices.
"""

from __future__ import annotations

import numpy as np
import pytest

import diskbridge.chemistry.models.gow17._gow17 as _gow17
from diskbridge._constants import F_DRAINE, K_B


class TestBatchSolverBasic:
    """Basic convergence and output-contract checks for solve_batch_equilibrium."""

    def test_all_cells_converge(self, gow17_batch_kwargs):
        ncells = 4
        result = _gow17.solve_batch_equilibrium(**gow17_batch_kwargs(ncells))

        assert "y" in result and "status" in result
        assert result["y"].shape == (ncells, _gow17.N_Y)
        assert result["status"].shape == (ncells,)
        assert np.all(result["status"] == 0), f"Some cells failed: {result['status']}"
        assert np.all(np.isfinite(result["y"])), "Output contains non-finite values"
        assert np.all(result["y"][:, : _gow17.I_E] >= 0), "Abundances contain negative values"


class TestRadiationFieldScaling:
    """Tests that direct Gph/GPE scaling controls photochemical balance."""

    def test_chi_scaling_affects_solution(self, gow17_batch_kwargs):
        ncells = 2
        result_low = _gow17.solve_batch_equilibrium(
            **gow17_batch_kwargs(
                ncells,
                GPE=np.full(ncells, 0.1),
                F_CO_pdes_photon=np.full(ncells, 0.1 * float(F_DRAINE)),
                Gph=np.full((ncells, _gow17.N_PH), 0.1),
            )
        )
        result_high = _gow17.solve_batch_equilibrium(
            **gow17_batch_kwargs(
                ncells,
                GPE=np.ones(ncells),
                F_CO_pdes_photon=np.full(ncells, float(F_DRAINE)),
                Gph=np.ones((ncells, _gow17.N_PH)),
            )
        )

        co_low = result_low["y"][:, _gow17.I_CO]
        co_high = result_high["y"][:, _gow17.I_CO]
        assert co_low.mean() > co_high.mean(), (
            f"Lower radiation should lead to more CO. "
            f"Got CO_low={co_low.mean():.2e}, CO_high={co_high.mean():.2e}"
        )


class TestThermoEvolution:
    """Tests for thermal evolution mode (const_temp=False)."""

    def test_thermo_mode_converges(
        self,
        gow17_default_y0,
        gow17_set_energy_temperature,
        gow17_batch_kwargs,
    ):
        ncells = 4
        Tgas = np.full(ncells, 50.0, dtype=np.float64)
        y0 = gow17_set_energy_temperature(gow17_default_y0(ncells), Tgas)

        result = _gow17.solve_batch_equilibrium(
            **gow17_batch_kwargs(
                ncells,
                y0=y0,
                Tgas=Tgas,
                const_temp=False,
                isDust_cooling=True,
            )
        )

        assert np.all(result["status"] == 0), f"Some cells failed: {result['status']}"
        y_out = result["y"]
        assert np.all(np.isfinite(y_out)), "Output contains non-finite values"
        assert np.all(y_out[:, : _gow17.I_E] >= 0), "Abundances contain negative values"

        E_out = y_out[:, _gow17.I_E]
        assert np.all(E_out > 0), f"Energy should be positive, got {E_out}"

        xH2_out = y_out[:, _gow17.I_H2]
        xe_out = (
            y_out[:, _gow17.I_HEP]
            + y_out[:, _gow17.I_CP]
            + y_out[:, _gow17.I_HCOP]
            + y_out[:, _gow17.I_HP]
            + y_out[:, _gow17.I_H3P]
            + y_out[:, _gow17.I_H2P]
            + y_out[:, _gow17.I_SP]
            + y_out[:, _gow17.I_SIP]
            + y_out[:, _gow17.I_OP]
        )
        Cv_out = 1.5 * K_B * ((1.0 - 2.0 * xH2_out) + xH2_out + _gow17.XHE + xe_out)
        T_out = E_out / Cv_out
        assert np.all(T_out > 0) and np.all(T_out < 1.0e6)


class TestThermalRateScalings:
    """Tests for isolated Zgd, Dpah, and Dh2gr scalings in eval_rhs_batch."""

    def test_zgd_scales_only_gas_dust_exchange(
        self,
        gow17_default_y0,
        gow17_set_energy_temperature,
        gow17_rhs_kwargs,
    ):
        ncells = 2
        Tgas = np.full(ncells, 40.0, dtype=np.float64)
        y = gow17_set_energy_temperature(gow17_default_y0(ncells), Tgas)
        Zd = np.full(ncells, 3.0, dtype=np.float64)

        result = _gow17.eval_rhs_batch(
            **gow17_rhs_kwargs(
                ncells,
                y=y,
                nH=np.full(ncells, 1.0e8),
                Tgas=Tgas,
                Tdust=np.full(ncells, 10.0),
                Zd=Zd,
                Zgd=np.array([1.0, 2.0]),
                GPE=np.full(ncells, 0.5),
                F_CO_pdes_photon=np.zeros(ncells),
                Gph=np.full((ncells, _gow17.N_PH), 0.5),
                const_temp=False,
            )
        )

        thermo = np.asarray(result["thermo_rates"], dtype=np.float64)
        assert np.all(result["status"] == 0)
        assert thermo[1, 11] == pytest.approx(2.0 * thermo[0, 11])
        assert thermo[1, 1] == pytest.approx(thermo[0, 1])
        assert thermo[1, 2] == pytest.approx(thermo[0, 2])
        assert thermo[1, 12] == pytest.approx(thermo[0, 12])

    def test_gas_dust_exchange_sign_and_zero_zgd(
        self,
        gow17_default_y0,
        gow17_set_energy_temperature,
        gow17_rhs_kwargs,
    ):
        ncells = 3
        Tgas = np.array([40.0, 5.0, 40.0], dtype=np.float64)
        y = gow17_set_energy_temperature(gow17_default_y0(ncells), Tgas)

        result = _gow17.eval_rhs_batch(
            **gow17_rhs_kwargs(
                ncells,
                y=y,
                nH=np.full(ncells, 1.0e8),
                Tgas=Tgas,
                Tdust=np.full(ncells, 10.0),
                Zgd=np.array([1.0, 1.0, 0.0]),
                F_CO_pdes_photon=np.zeros(ncells),
                const_temp=False,
            )
        )

        gdust = np.asarray(result["thermo_rates"], dtype=np.float64)[:, 11]
        assert gdust[0] > 0.0
        assert gdust[1] < 0.0
        assert gdust[2] == 0.0

    def test_dpah_scales_photoelectric_and_pah_recombination(
        self,
        gow17_default_y0,
        gow17_set_energy_temperature,
        gow17_rhs_kwargs,
    ):
        ncells = 2
        Tgas = np.full(ncells, 60.0, dtype=np.float64)
        y = gow17_set_energy_temperature(gow17_default_y0(ncells), Tgas)

        result = _gow17.eval_rhs_batch(
            **gow17_rhs_kwargs(
                ncells,
                y=y,
                nH=np.full(ncells, 1.0e4),
                Tgas=Tgas,
                Tdust=np.full(ncells, 10.0),
                Dpah=np.array([1.0, 0.01]),
                F_CO_pdes_photon=np.zeros(ncells),
                const_temp=False,
                isDust_cooling=False,
            )
        )

        thermo = np.asarray(result["thermo_rates"], dtype=np.float64)
        assert np.all(result["status"] == 0)
        assert thermo[0, 1] > 0.0
        assert thermo[0, 12] > 0.0
        assert thermo[1, 1] == pytest.approx(0.01 * thermo[0, 1])
        assert thermo[1, 12] == pytest.approx(0.01 * thermo[0, 12])

    def test_dh2gr_scales_h2_formation_heating(
        self,
        gow17_default_y0,
        gow17_set_energy_temperature,
        gow17_rhs_kwargs,
    ):
        ncells = 3
        Tgas = np.full(ncells, 60.0, dtype=np.float64)
        y = gow17_set_energy_temperature(gow17_default_y0(ncells), Tgas)

        result = _gow17.eval_rhs_batch(
            **gow17_rhs_kwargs(
                ncells,
                y=y,
                nH=np.full(ncells, 1.0e4),
                Tgas=Tgas,
                Tdust=np.full(ncells, 10.0),
                Dh2gr=np.array([0.0, 0.5, 2.0]),
                F_CO_pdes_photon=np.zeros(ncells),
                const_temp=False,
                isDust_cooling=False,
            )
        )

        thermo = np.asarray(result["thermo_rates"], dtype=np.float64)
        assert np.all(result["status"] == 0)
        assert thermo[0, 2] == pytest.approx(0.0)
        assert thermo[1, 2] > 0.0
        assert thermo[2, 2] == pytest.approx(4.0 * thermo[1, 2])


def test_species_indices_values():
    """Species indices and helium abundance match the C++ GOW17 layout."""
    assert _gow17.I_HEP == 0
    assert _gow17.I_H2 == 6
    assert _gow17.I_CO == 3
    assert _gow17.I_CP == 4
    assert _gow17.I_E == (_gow17.N_Y - 1)
    assert _gow17.XHE == 0.1
