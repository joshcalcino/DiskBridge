"""Wavelength grid utilities for RADMC-3D.

This module provides utilities for creating, validating, and writing
wavelength grids for RADMC-3D computations.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np

from diskbridge._units import Quantity
from diskbridge._logging import logger


def validate_wavelength_array(
    wavelengths: np.ndarray,
    name: str = "wavelengths",
) -> None:
    """Validate wavelength array for RADMC-3D use.
    
    Parameters
    ----------
    wavelengths : ndarray
        Wavelength array to validate
    name : str, optional
        Name for error messages
        
    Raises
    ------
    ValueError
        If wavelengths are invalid
    """
    if wavelengths.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if wavelengths.size < 2:
        raise ValueError(f"{name} must contain at least 2 wavelengths")
    if not np.all(np.isfinite(wavelengths)):
        raise ValueError(f"{name} contains non-finite values")
    if not np.all(wavelengths[1:] > wavelengths[:-1]):
        raise ValueError(f"{name} must be strictly increasing")


def check_wavelength_range(
    wavelengths_um: np.ndarray,
    global_min: Quantity,
    global_max: Quantity,
    grid_name: str = "wavelength grid",
) -> None:
    """Check that wavelengths are within global bounds.
    
    Parameters
    ----------
    wavelengths_um : ndarray
        Wavelengths in microns
    global_min : Quantity
        Minimum allowed wavelength
    global_max : Quantity
        Maximum allowed wavelength
    grid_name : str, optional
        Name for error messages
        
    Raises
    ------
    ValueError
        If wavelengths are outside global bounds
    """
    lam_min = wavelengths_um[0]
    lam_max = wavelengths_um[-1]
    
    global_min_um = global_min.to('micron').magnitude
    global_max_um = global_max.to('micron').magnitude

    min_allow = float(np.nextafter(global_min_um, -np.inf))
    max_allow = float(np.nextafter(global_max_um, np.inf))

    if lam_min < min_allow or lam_max > max_allow:
        raise ValueError(
            f"{grid_name} is outside the global wavelength grid: "
            f"requested=[{lam_min:.6g},{lam_max:.6g}] micron, "
            f"global=[{global_min_um:.6g},{global_max_um:.6g}] micron"
        )


def build_wavelength_grid(
    wmin: Quantity,
    wmax: Quantity,
    n_wavelengths: int,
    spacing: str = 'linear',
) -> np.ndarray:
    """Build wavelength grid for RADMC-3D.
    
    Parameters
    ----------
    wmin : Quantity
        Minimum wavelength
    wmax : Quantity
        Maximum wavelength
    n_wavelengths : int
        Number of wavelengths
    spacing : str, optional
        'linear' or 'log' spacing (default: 'linear')
        
    Returns
    -------
    ndarray
        Wavelength array in microns
        
    Examples
    --------
    >>> from diskbridge._units import units
    >>> wl = build_wavelength_grid(
    ...     wmin=units('0.09 micron'),
    ...     wmax=units('0.20 micron'),
    ...     n_wavelengths=10,
    ... )
    """
    wmin_um = wmin.to('micron').magnitude
    wmax_um = wmax.to('micron').magnitude
    
    if spacing == 'linear':
        wavelengths = np.linspace(wmin_um, wmax_um, n_wavelengths)
    elif spacing == 'log':
        wavelengths = np.logspace(
            np.log10(wmin_um),
            np.log10(wmax_um),
            n_wavelengths,
        )
    else:
        raise ValueError(f"Unknown spacing: {spacing}")

    wavelengths[0] = wmin_um
    wavelengths[-1] = wmax_um
    
    validate_wavelength_array(wavelengths, "wavelength grid")
    return wavelengths


def write_wavelength_file(
    filepath: Path,
    wavelengths_um: np.ndarray,
    *,
    fmt: str = '.6f',
) -> None:
    """Write a RADMC-3D wavelength file (one wavelength per line).

    Parameters
    ----------
    filepath : Path
        Output file path.
    wavelengths_um : ndarray
        Wavelengths in microns.
    fmt : str, optional
        Python format specification for each wavelength value (default ``'.6f'``).
    """
    validate_wavelength_array(wavelengths_um, "wavelengths")

    filepath = Path(filepath)
    with open(filepath, 'w') as f:
        f.write(f'{wavelengths_um.size}\n')
        for lam in wavelengths_um:
            f.write(f'{lam:{fmt}}\n')

    logger.debug(f"Wrote {filepath} with {wavelengths_um.size} wavelengths")


def read_wavelength_file(filepath: Path) -> np.ndarray:
    """Read wavelength file from RADMC-3D.
    
    Parameters
    ----------
    filepath : Path
        Path to wavelength file
        
    Returns
    -------
    ndarray
        Wavelengths in microns
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Wavelength file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        n_wavelengths = int(f.readline().strip())
        wavelengths = []
        
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            wavelengths.extend(map(float, line.split()))
            if len(wavelengths) >= n_wavelengths:
                break
    
    if len(wavelengths) < n_wavelengths:
        raise ValueError(
            f"Expected {n_wavelengths} wavelengths in {filepath}, got {len(wavelengths)}"
        )
    wavelengths = np.array(wavelengths[:n_wavelengths], dtype=float)
    validate_wavelength_array(wavelengths, "wavelength file")
    
    logger.debug(f"Read {wavelengths.size} wavelengths from {filepath}")
    return wavelengths


def build_mcmono_wavelengths(
    uv_min_um: float,
    uv_max_um: float,
    n_wavelengths: Optional[int],
    spacing: str = 'log',
    provided_wavelengths: Optional[np.ndarray] = None,
    extra_enforced_wavelengths_um: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build an mcmono UV wavelength grid with optional exact edge insertion.

    Parameters
    ----------
    uv_min_um : float
        UV range minimum in microns.
    uv_max_um : float
        UV range maximum in microns.
    n_wavelengths : int or None
        Number of base wavelengths (required unless ``provided_wavelengths`` is given).
    spacing : str, optional
        ``'linear'`` or ``'log'`` (default: ``'log'``).
    provided_wavelengths : ndarray or None, optional
        Pre-provided wavelength array (overrides generated grid).
    extra_enforced_wavelengths_um : ndarray or None, optional
        Additional wavelengths in microns to include exactly.

    Returns
    -------
    ndarray
        Strictly increasing wavelength grid in microns.

    Raises
    ------
    ValueError
        If parameters or resulting wavelengths are invalid.
    """
    if provided_wavelengths is not None:
        wavelengths = np.asarray(provided_wavelengths, dtype=float)
        validate_wavelength_array(wavelengths, "provided wavelengths")
    else:
        if n_wavelengths is None or n_wavelengths < 2:
            raise ValueError("n_wavelengths must be >= 2")
        wavelengths = build_wavelength_grid(
            wmin=Quantity(uv_min_um, 'micron'),
            wmax=Quantity(uv_max_um, 'micron'),
            n_wavelengths=n_wavelengths,
            spacing=spacing,
        )

    if extra_enforced_wavelengths_um is not None:
        extra = np.asarray(extra_enforced_wavelengths_um, dtype=float).reshape(-1)
        if extra.size > 0:
            wavelengths = np.unique(np.concatenate([wavelengths, extra]))

    validate_wavelength_array(wavelengths, "mcmono wavelength grid")
    return wavelengths
