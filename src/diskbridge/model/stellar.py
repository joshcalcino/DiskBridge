"""Stellar source calculations for radiative transfer and chemistry."""

from __future__ import annotations

from math import isfinite, pi, sqrt
from typing import TYPE_CHECKING

import numpy as np

from diskbridge._constants import C_LIGHT, G_GRAV, H_PLANCK, K_B, SIGMA_SB, SOLAR_MASS
from diskbridge._logging import logger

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
            raise ValueError(
                "accretion_start_radius_rstar must be finite and greater than 1, or None"
            )
        luminosity_factor = 1.0 - 1.0 / start_radius

    stellar_radius = float(params.rstar.to("cm").magnitude)
    stellar_mass = float(params.mstar.to("g").magnitude)
    mdot_cgs = mdot * SOLAR_MASS / (365.25 * 86400.0)
    luminosity = luminosity_factor * G_GRAV * stellar_mass * mdot_cgs / stellar_radius
    filling_factor = max(min(float(getattr(params, "accretion_fill_factor", 0.01)), 1.0), 1e-6)
    hotspot_radius = sqrt(filling_factor) * stellar_radius
    temperature = (luminosity / (4.0 * pi * SIGMA_SB * hotspot_radius**2)) ** 0.25
    return (hotspot_radius, temperature) if temperature > 0.0 else None


def _planck_band_integral(
    R_cm: float,
    T_K: float,
    lam_min_cm: float,
    lam_max_cm: float,
    *,
    n_points: int = 500,
    photon_weighted: bool = False,
) -> float:
    """Integrate energy- or photon-weighted blackbody luminosity over a band."""
    if T_K <= 0.0 or R_cm <= 0.0:
        return 0.0

    lam = np.linspace(lam_min_cm, lam_max_cm, n_points)
    lam = np.clip(lam, 1.0e-12, None)
    x = H_PLANCK * C_LIGHT / (lam * K_B * T_K)
    x = np.clip(x, 1.0e-10, 700.0)
    integrand = 2.0 * H_PLANCK * C_LIGHT**2 / lam**5 / np.expm1(x)
    if photon_weighted:
        integrand = integrand * lam / (H_PLANCK * C_LIGHT)

    integral = float(np.trapezoid(integrand, lam))
    return 4.0 * np.pi**2 * R_cm**2 * integral


def planck_band_luminosity(
    R_cm: float,
    T_K: float,
    lam_min_cm: float,
    lam_max_cm: float,
    n_points: int = 500,
) -> float:
    """Compute blackbody luminosity in a wavelength band.

    .. math::

        L_{\\rm band} = 4\\pi^2 R^2
        \\int_{\\lambda_{\\min}}^{\\lambda_{\\max}} B_\\lambda(T)\\,d\\lambda

    where :math:`B_\\lambda` is the Planck specific intensity.

    Parameters
    ----------
    R_cm : float
        Radius of the emitting sphere in cm.
    T_K : float
        Temperature in Kelvin.
    lam_min_cm : float
        Minimum wavelength in cm.
    lam_max_cm : float
        Maximum wavelength in cm.
    n_points : int, optional
        Number of integration points. Default 500.

    Returns
    -------
    float
        Band luminosity in erg/s.
    """
    return _planck_band_integral(
        R_cm,
        T_K,
        lam_min_cm,
        lam_max_cm,
        n_points=n_points,
        photon_weighted=False,
    )


def planck_band_photon_luminosity(
    R_cm: float,
    T_K: float,
    lam_min_cm: float,
    lam_max_cm: float,
    n_points: int = 500,
) -> float:
    """Compute blackbody photon luminosity in a wavelength band.

    Parameters
    ----------
    R_cm : float
        Radius of the emitting sphere in cm.
    T_K : float
        Temperature in Kelvin.
    lam_min_cm : float
        Minimum wavelength in cm.
    lam_max_cm : float
        Maximum wavelength in cm.
    n_points : int, optional
        Number of integration points. Default 500.

    Returns
    -------
    float
        Photon luminosity in photons s^-1.
    """
    return _planck_band_integral(
        R_cm,
        T_K,
        lam_min_cm,
        lam_max_cm,
        n_points=n_points,
        photon_weighted=True,
    )


def compute_star_uv_source_strength(
    params: Params,
    lam_min_cm: float,
    lam_max_cm: float,
    *,
    weighting: str,
) -> float:
    """Compute stellar UV source strength for an energy or photon product.

    Includes the photosphere and an optional accretion hotspot (when
    ``params.mdot > 0``). The accretion luminosity and hotspot temperature
    follow the same prescription as :meth:`RadWriter.write_stars`.

    Parameters
    ----------
    params : diskbridge._params.Params
        DiskBridge params object with star/accretion fields.
    lam_min_cm : float
        Minimum UV wavelength in cm.
    lam_max_cm : float
        Maximum UV wavelength in cm.
    weighting : {"energy", "photon"}
        Source weighting to compute.

    Returns
    -------
    float
        Energy luminosity in erg/s or photon luminosity in photons/s.
    """
    weighting_norm = str(weighting).lower()
    if weighting_norm == "energy":
        band_fn = planck_band_luminosity
        unit_label = "erg/s"
        kind_label = "luminosity"
    elif weighting_norm == "photon":
        band_fn = planck_band_photon_luminosity
        unit_label = "photons/s"
        kind_label = "photon luminosity"
    else:
        raise ValueError("weighting must be 'energy' or 'photon'")

    rstar_cm = float(params.rstar.to("cm").magnitude)
    teff_K = float(params.teff.to("K").magnitude)
    L_uv = band_fn(rstar_cm, teff_K, lam_min_cm, lam_max_cm)

    hotspot = accretion_hotspot(params)
    if hotspot is not None:
        hotspot_radius, hotspot_temperature = hotspot
        hotspot_uv = band_fn(hotspot_radius, hotspot_temperature, lam_min_cm, lam_max_cm)
        L_uv += hotspot_uv
        logger.debug(
            "Accretion hotspot: T_acc=%.0f K, r_acc=%.3e cm, L_uv_acc=%.3e %s",
            hotspot_temperature,
            hotspot_radius,
            hotspot_uv,
            unit_label,
        )

    logger.info(
        "Star UV %s (%.4g-%.4g cm): %.3e %s",
        kind_label,
        lam_min_cm,
        lam_max_cm,
        L_uv,
        unit_label,
    )
    return L_uv


def compute_star_uv_luminosity(
    params: Params,
    lam_min_cm: float,
    lam_max_cm: float,
) -> float:
    """Compute total stellar UV band energy luminosity from DiskBridge params.

    Parameters
    ----------
    params : diskbridge._params.Params
        DiskBridge params object with star/accretion fields.
    lam_min_cm : float
        Minimum UV wavelength in cm.
    lam_max_cm : float
        Maximum UV wavelength in cm.

    Returns
    -------
    float
        Total UV luminosity in erg/s (photosphere + accretion hotspot).
    """
    return compute_star_uv_source_strength(
        params,
        lam_min_cm,
        lam_max_cm,
        weighting="energy",
    )
