"""Scale, color-limit, and colorbar-tick helpers for scientific plots."""

from __future__ import annotations

import numpy as np


DEFAULT_LOG10_FLOOR: float = 1.0e-30
DEFAULT_LOG10_MAX_DECADES: float = 8.0


def log10_display_values(
    values: np.ndarray,
    *,
    floor: float = DEFAULT_LOG10_FLOOR,
) -> np.ndarray:
    """Return ``log10`` values clipped to a plotting floor.

    Parameters
    ----------
    values : ndarray
        Linear values to display on a log10 scale.
    floor : float, optional
        Smallest positive value used for display clipping. This is a plotting
        floor only; it does not alter source data.

    Returns
    -------
    ndarray
        ``log10(max(values, floor))`` for finite numeric values.

    Raises
    ------
    ValueError
        If ``floor`` is not finite and strictly positive.
    """
    floor = float(floor)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("floor must be finite and > 0")
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    finite = np.isfinite(arr)
    out[finite] = np.log10(np.maximum(arr[finite], floor))
    return out


def log10_display_limits(
    *arrays: np.ndarray,
    floor: float = DEFAULT_LOG10_FLOOR,
    lower_percentile: float = 1.0,
    upper_percentile: float = 100.0,
    max_decades: float = DEFAULT_LOG10_MAX_DECADES,
) -> tuple[float, float]:
    """Return robust log10 color limits for positive scientific fields.

    The lower limit never follows numerical zeros down to machine precision.
    It is bounded by ``floor`` and by ``max_decades`` below the upper display
    limit.

    Parameters
    ----------
    *arrays : ndarray
        Linear-value arrays that should share a log10 display scale.
    floor : float, optional
        Positive plotting floor.
    lower_percentile, upper_percentile : float, optional
        Percentiles of finite positive values used for the initial limits.
    max_decades : float, optional
        Maximum displayed dynamic range in dex.

    Returns
    -------
    tuple of float
        ``(vmin, vmax)`` in log10 units.

    Raises
    ------
    ValueError
        If ``floor``, ``max_decades``, or percentile bounds are invalid.
    """
    floor = float(floor)
    max_decades = float(max_decades)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("floor must be finite and > 0")
    if not np.isfinite(max_decades) or max_decades <= 0.0:
        raise ValueError("max_decades must be finite and > 0")
    if not 0.0 <= float(lower_percentile) <= 100.0:
        raise ValueError("lower_percentile must be in [0, 100]")
    if not 0.0 <= float(upper_percentile) <= 100.0:
        raise ValueError("upper_percentile must be in [0, 100]")
    if float(lower_percentile) > float(upper_percentile):
        raise ValueError("lower_percentile must be <= upper_percentile")

    finite_positive: list[np.ndarray] = []
    for array in arrays:
        arr = np.asarray(array, dtype=float)
        vals = arr[np.isfinite(arr) & (arr > 0.0)]
        if vals.size:
            finite_positive.append(vals)

    if not finite_positive:
        vmax = 0.0
        return float(max(np.log10(floor), vmax - max_decades)), float(vmax)

    vals = np.concatenate(finite_positive)
    logs = np.log10(np.maximum(vals, floor))
    finite_logs = logs[np.isfinite(logs)]
    if finite_logs.size == 0:
        vmax = 0.0
        return float(max(np.log10(floor), vmax - max_decades)), float(vmax)

    vmax = float(np.nanpercentile(finite_logs, float(upper_percentile)))
    vmin_percentile = float(np.nanpercentile(finite_logs, float(lower_percentile)))
    vmin = max(vmin_percentile, vmax - max_decades, float(np.log10(floor)))

    if not np.isfinite(vmin) or not np.isfinite(vmax):
        vmax = 0.0
        vmin = max(float(np.log10(floor)), vmax - max_decades)
    if vmin >= vmax:
        vmax = vmin + 1.0

    return float(vmin), float(vmax)


def format_colorbar_tick(value: float) -> str:
    """Format a colorbar tick value concisely for linear or scientific ranges.

    Parameters
    ----------
    value : float
        Numeric tick value.

    Returns
    -------
    str
        Formatted tick label.
    """
    value = float(value)
    if value == 0.0:
        return "0"
    abs_value = abs(value)
    if 1.0e-2 <= abs_value < 1.0e4:
        return f"{value:g}"
    return f"{value:.0e}"


def log_colorbar_ticks(
    vmin: float,
    vmax: float,
    *,
    max_ticks: int = 7,
) -> tuple[list[float], list[str]]:
    """Return decade tick positions and labels for a positive logarithmic range.

    Parameters
    ----------
    vmin, vmax : float
        Positive lower and upper bounds in linear units.
    max_ticks : int, optional
        Maximum number of decade ticks to return.

    Returns
    -------
    ticks : list of float
        Decade tick locations inside ``[vmin, vmax]``.
    labels : list of str
        Formatted tick labels matching ``ticks``.
    """
    vmin = float(vmin)
    vmax = float(vmax)
    if (
        not np.isfinite(vmin)
        or not np.isfinite(vmax)
        or vmin <= 0.0
        or vmax <= vmin
        or max_ticks < 1
    ):
        return [], []
    emin = int(np.ceil(np.log10(vmin)))
    emax = int(np.floor(np.log10(vmax)))
    ticks = [10.0**exp for exp in range(emin, emax + 1)]
    if len(ticks) > max_ticks:
        step = int(np.ceil(len(ticks) / max_ticks))
        ticks = ticks[::step]
    return ticks, [format_colorbar_tick(tick) for tick in ticks]


def apply_log_colorbar_ticks(cbar, norm, *, max_ticks: int = 7) -> None:
    """Apply clean decade ticks to a colorbar using a logarithmic ``Normalize``.

    Parameters
    ----------
    cbar : matplotlib.colorbar.Colorbar
        Target colorbar instance.
    norm : matplotlib.colors.Normalize or None
        Colorbar normalization carrying positive ``vmin`` and ``vmax``.
    max_ticks : int, optional
        Maximum number of decade ticks.
    """
    if norm is None or norm.vmin is None or norm.vmax is None:
        return
    ticks, labels = log_colorbar_ticks(norm.vmin, norm.vmax, max_ticks=max_ticks)
    if ticks:
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(labels)
