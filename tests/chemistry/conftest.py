"""Shared pytest fixtures for native GOW17 batch and RHS solver tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

import diskbridge.chemistry.models.gow17._gow17 as _gow17
from diskbridge._constants import E_BIND_CO, F_DRAINE, N_LAY, N_SURF, NU0_CO, Y_CO


def _default_y0(ncells: int) -> np.ndarray:
    y0 = np.zeros((ncells, _gow17.N_Y), dtype=np.float64)
    y0[:, 0] = 1.45e-08
    y0[:, 8] = 2.68e-07
    y0[:, 4] = 1.0e-4
    y0[:, 3] = 1.0e-7
    y0[:, 6] = 0.1
    return y0


def _default_abstol() -> np.ndarray:
    abstol = np.full(_gow17.N_Y, 1.0e-15, dtype=np.float64)
    abstol[6] = 1.0e-8
    return abstol


def _set_energy_temperature(y: np.ndarray, Tgas: np.ndarray) -> np.ndarray:
    xH2 = y[:, _gow17.I_H2]
    xe = (
        y[:, _gow17.I_HEP]
        + y[:, _gow17.I_CP]
        + y[:, _gow17.I_HCOP]
        + y[:, _gow17.I_H3P]
        + y[:, _gow17.I_H2P]
        + y[:, _gow17.I_HP]
        + y[:, _gow17.I_SP]
        + y[:, _gow17.I_SIP]
        + y[:, _gow17.I_OP]
    )
    cv = 1.5 * 1.380649e-16 * ((1.0 - 2.0 * xH2) + xH2 + _gow17.XHE + xe)
    y[:, _gow17.I_E] = cv * Tgas
    return y


def _build_rhs_kwargs(ncells: int, **overrides) -> dict:
    ones = np.ones(ncells, dtype=np.float64)
    zeros = np.zeros(ncells, dtype=np.float64)
    y = overrides.pop("y", _default_y0(ncells))
    Tgas = overrides.pop("Tgas", np.full(ncells, 50.0, dtype=np.float64))
    Zd = overrides.pop("Zd", ones.copy())
    kwargs = {
        "y": y,
        "nH": np.full(ncells, 1000.0, dtype=np.float64),
        "Tgas": Tgas,
        "Tdust": np.full(ncells, 20.0, dtype=np.float64),
        "Zd": Zd,
        "Dpah": Zd.copy(),
        "Dh2gr": Zd.copy(),
        "Zgd": Zd.copy(),
        "Zg": ones.copy(),
        "ion_rate": np.full(ncells, 2.0e-16, dtype=np.float64),
        "GPE": ones.copy(),
        "F_CO_pdes_photon": np.full(ncells, float(F_DRAINE), dtype=np.float64),
        "Gph": np.ones((ncells, _gow17.N_PH), dtype=np.float64),
        "sigma_d_CO_per_H": np.full(ncells, 1.0e-21, dtype=np.float64),
        "const_temp": True,
        "gradv": np.full(ncells, 1.0e-14, dtype=np.float64),
        "Leff_CO_max": np.full(ncells, 3.0e20, dtype=np.float64),
        "NCOeff_external": zeros.copy(),
        "use_NCOeff_external": False,
        "isDust_cooling": True,
        "isCoolingCOThin": False,
        "fH2gr": 1.0,
        "fHplusgr": 1.0,
        "fCplusgr": 1.0,
        "fHeplusgr": 1.0,
        "fSplusgr": 1.0,
        "fSiplusgr": 1.0,
        "fCplusCR": 1.0,
        "co_E_bind_co": float(E_BIND_CO),
        "co_nu0_co": float(NU0_CO),
        "co_Y_CO": float(Y_CO),
        "co_N_SURF": float(N_SURF),
        "co_N_LAY": int(N_LAY),
        "co_S_CO": 1.0,
        "co_F_CRUV_CO_pdes": zeros.copy(),
        "co_k_crdes_CO": zeros.copy(),
    }
    kwargs.update(overrides)
    return kwargs


def _build_batch_kwargs(ncells: int, **overrides) -> dict:
    y0 = overrides.pop("y0", _default_y0(ncells))
    rhs_overrides = {
        k: v
        for k, v in overrides.items()
        if k
        not in {
            "reltol",
            "abstol",
            "mxsteps",
            "maxord",
            "tolfac",
            "tmin",
            "tmax",
            "userJac",
            "verbose",
        }
    }
    kwargs = _build_rhs_kwargs(ncells, y=y0, **rhs_overrides)
    kwargs["y0"] = kwargs.pop("y")
    kwargs.pop("isDust_cooling", None)
    kwargs.pop("isCoolingCOThin", None)
    if "isDust_cooling" in overrides:
        kwargs["isDust_cooling"] = overrides["isDust_cooling"]
    if "isCoolingCOThin" in overrides:
        kwargs["isCoolingCOThin"] = overrides["isCoolingCOThin"]
    kwargs.update(
        {
            "reltol": overrides.get("reltol", 1.0e-4),
            "abstol": overrides.get("abstol", _default_abstol()),
            "mxsteps": overrides.get("mxsteps", 10000),
            "maxord": overrides.get("maxord", 5),
            "tolfac": overrides.get("tolfac", 10.0),
            "tmin": overrides.get("tmin", 3.16e10),
            "tmax": overrides.get("tmax", 3.16e14),
            "userJac": overrides.get("userJac", False),
            "verbose": overrides.get("verbose", False),
        }
    )
    return kwargs


@pytest.fixture
def gow17_default_y0() -> Callable[[int], np.ndarray]:
    """Return a factory building default ``(ncells, N_Y)`` initial states."""
    return _default_y0


@pytest.fixture
def gow17_set_energy_temperature() -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return helper setting GOW17 internal energy from gas temperature."""
    return _set_energy_temperature


@pytest.fixture
def gow17_batch_kwargs() -> Callable[..., dict]:
    """Return a factory building complete kwargs for ``_gow17.solve_batch_equilibrium``."""
    return _build_batch_kwargs


@pytest.fixture
def gow17_rhs_kwargs() -> Callable[..., dict]:
    """Return a factory building complete kwargs for ``_gow17.eval_rhs_batch``."""
    return _build_rhs_kwargs
