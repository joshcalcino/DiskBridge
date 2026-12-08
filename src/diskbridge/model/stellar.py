"""Stellar source calculations for radiative transfer and chemistry."""

# db-keywords: model, radmc3d, uv-products, units
# db-role: canonical
# db-scope: package
# db-purpose: Shared calculation of accretion hotspot blackbody parameters.

from __future__ import annotations

from math import isfinite, pi, sqrt
from typing import TYPE_CHECKING

from diskbridge._constants import G_GRAV, SIGMA_SB, SOLAR_MASS

if TYPE_CHECKING:
    from diskbridge._params import Params


def accretion_hotspot(params: Params) -> tuple[float, float] | None:
    """Return the accretion hotspot's blackbody radius in cm and temperature in K.

    Return ``None`` for a star without an emitting hotspot. For a finite
    launch radius, the shock receives the energy released between that
    radius and the stellar surface (Calvet & Gullbring 1998).
    """
    mdot = float(getattr(params, "mdot", 0.0))
    if mdot <= 0.0:
        return None

    start_radius = params.accretion_start_radius_rstar
    luminosity_factor = 1.0
    if start_radius is not None:
        if not isfinite(start_radius) or start_radius <= 1.0:
            raise ValueError("accretion_start_radius_rstar must be finite and greater than 1, or None")
        luminosity_factor = 1.0 - 1.0 / start_radius

    stellar_radius = float(params.rstar.to("cm").magnitude)
    stellar_mass = float(params.mstar.to("g").magnitude)
    mdot_cgs = mdot * SOLAR_MASS / (365.25 * 86400.0)
    luminosity = luminosity_factor * G_GRAV * stellar_mass * mdot_cgs / stellar_radius
    filling_factor = max(min(float(getattr(params, "accretion_fill_factor", 0.01)), 1.0), 1e-6)
    hotspot_radius = sqrt(filling_factor) * stellar_radius
    temperature = (luminosity / (4.0 * pi * SIGMA_SB * hotspot_radius**2)) ** 0.25
    return (hotspot_radius, temperature) if temperature > 0.0 else None
