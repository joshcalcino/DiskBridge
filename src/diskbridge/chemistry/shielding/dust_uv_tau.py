"""
Dust UV optical depth computation for HEALPix directional shielding.

This module provides:

- **resolve_uv_tau_mode**: decide whether to use dustkappa-based extinction
  or fall back to isotropic averaging (``"sigma_dust"`` sentinel).
- **prepare_dust_density_fields**: extract per-bin dust density arrays from
  a DiskBridge model for ray integration.

The dustkappa mode uses the absorption + scattering opacities in the native
scalar or scattering-matrix tables declared by ``dustopac.inp``, giving:

.. math::

    \\tau_{\\rm UV}(k) = \\sum_{b} \\kappa^{(b)}_{\\rm ext,UV}
                         \\,\\Sigma^{(b)}_{\\rm dust}(k)

where :math:`\\Sigma^{(b)}_{\\rm dust}(k) = \\int \\rho^{(b)}_{\\rm dust}\\,ds`
is the dust mass column along ray direction *k* for bin *b*, and
:math:`\\kappa^{(b)}_{\\rm ext,UV}` is the band-averaged extinction opacity
from the native opacity table.

References
----------
- RADMC-3D manual, Sect. 7.4 (dustkappa file format)
- Weingartner & Draine (2001) for ISM grain opacity context

Functions
---------
resolve_uv_tau_mode
    Determine which UV optical depth method to use.
prepare_dust_density_fields
    Extract per-bin dust density arrays from a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from diskbridge._logging import logger
from diskbridge.radmc3d.dustkappa_reader import load_kext_uv_for_bins


def resolve_uv_tau_mode(
    model,
    radmc_inputs_dir: Optional[str | Path],
    uv_min_um: float,
    uv_max_um: float,
    *,
    weighting: str = "log",
    reference_spectrum: str | None = None,
) -> Tuple[str, Optional[np.ndarray]]:
    """Determine whether dustkappa-based UV extinction is available.

    Uses dustkappa mode only if **all** of the following are true:

    1. ``radmc_inputs_dir`` contains ``dustopac.inp`` and the scalar/matrix
       opacity table it declares for every dust bin.
    2. ``model.dust`` is not None with ``nbin > 0`` and densities available.
    3. The opacity species inventory matches the dust-density bin order.

    If the dust fields, inventory, or a table is absent, returns the sentinel
    mode ``"sigma_dust"``; the
    caller (``maybe_ensure_W_rays``) treats this as "no W_rays available" and
    falls back to isotropic shielding averaging. Invalid inventories and bin
    counts raise an error instead of silently changing the shielding method.

    Parameters
    ----------
    model : diskbridge.model.Model
        DiskBridge model instance.
    radmc_inputs_dir : str, Path, or None
        Directory containing the native opacity inventory and tables. If None, always
        falls back to sigma_dust mode.
    uv_min_um : float
        Minimum UV wavelength in microns.
    uv_max_um : float
        Maximum UV wavelength in microns.
    weighting : {"log", "energy", "photon"}, optional
        Dust opacity averaging weight.
    reference_spectrum : {"draine", None}, optional
        Reference spectrum used for energy/photon weighted averages.

    Returns
    -------
    mode : str
        ``"dustkappa"`` or ``"sigma_dust"``.
    kext_uv : ndarray of shape (nbin,) or None
        Band-averaged extinction opacities per bin (cm^2/g) if mode is
        ``"dustkappa"``, else ``None``.
    """
    # Condition 1: directory must exist
    if radmc_inputs_dir is None:
        logger.info("UV tau mode: sigma_dust (no radmc_inputs_dir provided)")
        return "sigma_dust", None

    radmc_inputs_dir = Path(radmc_inputs_dir)
    if not radmc_inputs_dir.is_dir():
        logger.info(
            "UV tau mode: sigma_dust (radmc_inputs_dir %s does not exist)",
            radmc_inputs_dir,
        )
        return "sigma_dust", None

    # Condition 2: model must have dust with bins
    if model.dust is None:
        logger.info("UV tau mode: sigma_dust (model has no dust)")
        return "sigma_dust", None

    nbin = model.dust.nbin
    if nbin == 0:
        logger.info("UV tau mode: sigma_dust (model has 0 dust bins)")
        return "sigma_dust", None

    # Condition 3: every native table must exist in inventory order.
    kext_uv = load_kext_uv_for_bins(
        radmc_inputs_dir,
        nbin,
        uv_min_um,
        uv_max_um,
        weighting=weighting,
        reference_spectrum=reference_spectrum,
    )
    if kext_uv is None:
        logger.info(
            "UV tau mode: sigma_dust (missing native opacity tables, nbin=%d)", nbin,
        )
        return "sigma_dust", None

    logger.info(
        "UV tau mode: dustkappa (nbin=%d, kext_uv=%s cm^2/g)", nbin, kext_uv,
    )
    return "dustkappa", kext_uv


def prepare_dust_density_fields(
    model,
) -> list[np.ndarray]:
    """Extract per-bin dust density arrays (CGS, g/cm^3) from a model.

    Parameters
    ----------
    model : diskbridge.model.Model
        DiskBridge model with ``model.dust`` populated.

    Returns
    -------
    list of ndarray
        One 3-D array per dust bin, each in CGS (g/cm^3) with axis order
        matching ``model.mesh.axis_names()``.

    Raises
    ------
    ValueError
        If ``model.dust`` is None or has no bins.
    """
    if model.dust is None:
        raise ValueError("Model has no dust data")
    nbin = model.dust.nbin
    if nbin == 0:
        raise ValueError("Model has no dust bins defined")

    rho_bins = []
    for ibin in range(nbin):
        bin_data = model.dust.bins[f"bin_{ibin}"]
        rho_field = bin_data["density"]  # Field object
        rho_cgs = np.asarray(
            rho_field.data.to_base_units().magnitude, dtype=np.float64
        )
        rho_bins.append(np.ascontiguousarray(rho_cgs))

    return rho_bins
