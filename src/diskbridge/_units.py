"""Pint unit registry and DiskBridge custom unit definitions.

All DiskBridge-specific units (astrophysical mass/radius/luminosity units,
atomic hydrogen mass ``m_H``, and canonical FARGO ``code_*`` units) are
registered here once from ``config.toml``. Built-in Pint units and physical
constants (``au``, ``pc``, ``c``, ``k_B``, ``planck_constant``,
``newtonian_constant_of_gravitation``, ``stefan_boltzmann_constant``, ``h``,
``G``, etc.) are never redefined.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pint

from ._config import get_config, read_config

# Global Pint registry (CGS default system)
units = pint.UnitRegistry(system="cgs")
Quantity = units.Quantity

# Track custom units registered by DiskBridge so add_units() is idempotent
# while refusing to shadow any unit already defined by Pint.
_CUSTOM_UNITS: set[str] = set()


def _define_custom_unit(name: str, definition: str) -> None:
    """Register one custom unit in Pint without shadowing built-in Pint units."""
    key = str(name).strip()
    if key in _CUSTOM_UNITS:
        return
    if key in units:
        raise ValueError(
            f"Refusing to redefine built-in Pint unit {key!r} (attempted: {definition!r})"
        )
    units.define(f"{key} = {definition}")
    _CUSTOM_UNITS.add(key)


def _define_code_units() -> None:
    """Register canonical FARGO-style code units (G = M_sun = 1 au = 1)."""
    g_phys = units("newtonian_constant_of_gravitation")
    au = units("au")
    solar_mass = units("solar_mass")
    t0_seconds = float(((au**3 / (g_phys * solar_mass)) ** 0.5).to("s").magnitude)

    _define_custom_unit("code_length", "au")
    _define_custom_unit("code_mass", "solar_mass")
    _define_custom_unit("code_time", f"{t0_seconds!r} * second")
    _define_custom_unit("code_velocity", "code_length / code_time")
    _define_custom_unit("code_density", "code_mass / code_length ** 3")
    _define_custom_unit("code_surface_density", "code_mass / code_length ** 2")
    _define_custom_unit("code_viscosity", "code_length ** 2 / code_time")
    _define_custom_unit("code_omega", "1 / code_time")


def add_units(config: Union[str, Path, None] = None) -> None:
    """Register DiskBridge custom astrophysical and code units in Pint.

    Built-in Pint units and constants are never redefined; supplying a config
    entry whose name already exists in Pint raises ``ValueError``. Repeated
    calls for already-registered DiskBridge custom units are idempotent.

    Parameters
    ----------
    config : str or pathlib.Path, optional
        Path to a TOML config file. If ``None``, uses the cached package
        default configuration.

    Raises
    ------
    ValueError
        If a unit entry attempts to redefine a built-in Pint unit.
    """
    conf = get_config() if config is None else read_config(filename=config)
    units_conf = conf.get("units", {})

    for name, definition in units_conf.get("definitions", {}).items():
        _define_custom_unit(name, definition)

    if "solar_mass" in units:
        _define_code_units()
