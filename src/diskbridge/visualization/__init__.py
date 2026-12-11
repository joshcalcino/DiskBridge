"""Composable, Pint-aware Matplotlib visualization tools for DiskBridge.

The visualization subpackage separates pure NumPy/Pint data extraction
(:mod:`diskbridge.visualization.extract`) from composable ``Axes``-returning
Matplotlib plotting primitives (:mod:`diskbridge.visualization.plot` and
:mod:`diskbridge.visualization.fits`). Importing this package does not import
``matplotlib.pyplot`` until a plotting function is called.

Examples
--------
>>> import matplotlib.pyplot as plt
>>> import diskbridge.visualization as viz
>>> ax = viz.plot_rz(model, "density", coords="R-z/R", xscale="log")
>>> viz.plot_contour(model, "disk_weight", coords="R-z/R", levels=(0.5,), ax=ax)
"""

from __future__ import annotations

from .extract import (
    Profile1D,
    Slice2D,
    midplane_slice,
    phi_average,
    radial_profile,
    resolve_field,
    slice_cartesian,
    slice_phi,
    vertical_profile,
)
from .fits import (
    plot_channel_maps,
    plot_moment_maps,
    plot_sky_map,
    plot_spectrum,
    sky_extent_from_header,
)
from .plot import (
    colorbar,
    plot_contour,
    plot_profile,
    plot_rz,
    plot_xy,
)
from .scales import (
    DEFAULT_LOG10_FLOOR,
    DEFAULT_LOG10_MAX_DECADES,
    apply_log_colorbar_ticks,
    format_colorbar_tick,
    log10_display_limits,
    log10_display_values,
    log_colorbar_ticks,
)
from .style import (
    TEMPERATURE_CMAP_NAME,
    FieldStyle,
    field_style,
    format_colorbar_label,
    resolve_cmap,
    temperature_cmap,
)

__all__ = [
    # Data containers & pure extraction
    "Slice2D",
    "Profile1D",
    "resolve_field",
    "phi_average",
    "slice_phi",
    "slice_cartesian",
    "midplane_slice",
    "radial_profile",
    "vertical_profile",
    # Composable model plotters
    "plot_rz",
    "plot_xy",
    "plot_contour",
    "plot_profile",
    "colorbar",
    # Sky-plane FITS plotters
    "sky_extent_from_header",
    "plot_sky_map",
    "plot_spectrum",
    "plot_channel_maps",
    "plot_moment_maps",
    # Scales & style
    "DEFAULT_LOG10_FLOOR",
    "DEFAULT_LOG10_MAX_DECADES",
    "log10_display_values",
    "log10_display_limits",
    "format_colorbar_tick",
    "log_colorbar_ticks",
    "apply_log_colorbar_ticks",
    "TEMPERATURE_CMAP_NAME",
    "FieldStyle",
    "field_style",
    "format_colorbar_label",
    "resolve_cmap",
    "temperature_cmap",
]
