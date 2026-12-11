"""Composable, plonk-style Matplotlib primitives for DiskBridge models.

All single-panel plotting functions accept an optional ``ax`` and return the
``matplotlib.axes.Axes`` without saving or closing figures, making them easy to
use interactively or compose into multi-panel publication grids.
"""

from __future__ import annotations

from typing import Any, Sequence, Union

import numpy as np

from diskbridge._units import Quantity
from diskbridge.model.field import Field

from .extract import (
    CoordsLike,
    FieldLike,
    ModelLike,
    Profile1D,
    Slice2D,
    midplane_slice,
    phi_average,
    radial_profile,
    slice_cartesian,
    slice_phi,
    vertical_profile,
)
from .scales import (
    apply_log_colorbar_ticks,
    log10_display_limits,
    log10_display_values,
)
from .style import field_style, format_colorbar_label, resolve_cmap


def _resolve_axes(ax, *, figsize: tuple[float, float] = (6.0, 4.5)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _find_mappable(ax_or_axes):
    """Locate the most recent ScalarMappable across one Axes or a sequence of Axes."""
    if hasattr(ax_or_axes, "collections") and hasattr(ax_or_axes, "images"):
        axes_list = [ax_or_axes]
    else:
        axes_list = list(np.ravel(ax_or_axes))

    for ax in reversed(axes_list):
        if ax.collections:
            return ax.collections[-1]
        if ax.images:
            return ax.images[-1]
    raise ValueError("No QuadMesh or AxesImage mappable found on the supplied axes")


def colorbar(
    ax_or_axes,
    *,
    mappable=None,
    cax=None,
    label: str | None = None,
    log_ticks: bool = False,
    max_ticks: int = 7,
    **cbar_kwargs: Any,
):
    """Attach a colorbar to a single ``Axes`` or a multi-panel ``Axes`` array.

    Parameters
    ----------
    ax_or_axes : matplotlib.axes.Axes or sequence/ndarray of Axes
        Target axis or axes sharing the colorbar.
    mappable : matplotlib.cm.ScalarMappable, optional
        Explicit mappable. If ``None``, selects the latest ``pcolormesh`` or
        ``imshow`` artist from ``ax_or_axes``.
    cax : matplotlib.axes.Axes, optional
        Dedicated colorbar axes.
    label : str, optional
        Colorbar label string.
    log_ticks : bool, optional
        When ``True``, format ticks as clean decades from ``mappable.norm``.
    max_ticks : int, optional
        Maximum number of decade ticks when ``log_ticks=True``.
    **cbar_kwargs
        Extra keyword arguments forwarded to ``fig.colorbar``.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        Created colorbar instance.
    """
    if mappable is None:
        mappable = _find_mappable(ax_or_axes)

    if hasattr(ax_or_axes, "figure"):
        fig = ax_or_axes.figure
        target_ax = ax_or_axes
    else:
        axes_flat = list(np.ravel(ax_or_axes))
        if not axes_flat:
            raise ValueError("ax_or_axes must contain at least one Axes")
        fig = axes_flat[0].figure
        target_ax = axes_flat

    if cax is not None:
        cbar = fig.colorbar(mappable, cax=cax, **cbar_kwargs)
    else:
        cbar = fig.colorbar(mappable, ax=target_ax, **cbar_kwargs)

    if label is not None:
        cbar.set_label(label)
    if log_ticks:
        apply_log_colorbar_ticks(cbar, getattr(mappable, "norm", None), max_ticks=max_ticks)
    return cbar


def _prepare_2d_display(
    slc: Slice2D,
    *,
    log10: bool | None,
    floor: float | None,
    max_decades: float | None,
    vmin: float | None,
    vmax: float | None,
    cmap,
    colorbar_label: str | None,
    limit_values: np.ndarray | None = None,
    upper_percentile: float = 100.0,
):
    style = field_style(slc.field_name)
    use_log10 = style.log10 if log10 is None else bool(log10)
    resolved_cmap = resolve_cmap(style.cmap if cmap is None else cmap)
    resolved_label = (
        format_colorbar_label(slc.field_name, slc.unit, log10=use_log10, style=style)
        if colorbar_label is None
        else colorbar_label
    )

    if use_log10:
        eff_floor = style.floor if floor is None else float(floor)
        eff_decades = style.max_decades if max_decades is None else float(max_decades)
        c_plot = log10_display_values(slc.values, floor=eff_floor)
        if vmin is None or vmax is None:
            ref_vals = slc.values if limit_values is None else limit_values
            auto_vmin, auto_vmax = log10_display_limits(
                ref_vals,
                floor=eff_floor,
                upper_percentile=upper_percentile,
                max_decades=eff_decades,
            )
            vmin = auto_vmin if vmin is None else float(vmin)
            vmax = auto_vmax if vmax is None else float(vmax)
    else:
        c_plot = np.asarray(slc.values, dtype=float)
        if vmin is not None:
            vmin = float(vmin)
        if vmax is not None:
            vmax = float(vmax)

    return c_plot, vmin, vmax, resolved_cmap, resolved_label


def _draw_slice_pcolormesh(ax, slc: Slice2D, c_plot: np.ndarray, *, cmap, vmin, vmax, kwargs):
    shading = kwargs.pop("shading", "flat")
    if slc.x_edges.ndim == 1 and slc.y_edges.ndim == 1:
        return ax.pcolormesh(
            slc.x_edges,
            slc.y_edges,
            c_plot.T,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading=shading,
            **kwargs,
        )
    return ax.pcolormesh(
        slc.x_edges,
        slc.y_edges,
        c_plot,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading=shading,
        **kwargs,
    )


def plot_rz(
    source: Union[ModelLike, Slice2D],
    field: FieldLike | None = None,
    *,
    coords: CoordsLike = "R-z",
    phi: float | Quantity | None = None,
    weight: FieldLike | np.ndarray | None = None,
    ax=None,
    length_unit: str = "au",
    unit: str | None = None,
    log_r_ref: float = 1.0,
    log10: bool | None = None,
    floor: float | None = None,
    max_decades: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap=None,
    xscale: str | None = None,
    yscale: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    **pcolormesh_kwargs: Any,
):
    """Plot a 2D ``(r, theta)`` slice or azimuthal average on curved/rectilinear edges.

    Parameters
    ----------
    source : Model, RadModel, or Slice2D
        Model container (with ``field`` provided) or a pre-extracted ``Slice2D``.
    field : str or Field, optional
        Field to extract when ``source`` is a ``Model`` or ``RadModel``.
    coords : {'R-z', 'r-z/r', 'R-z/R', 'log-spherical'}, optional
        Coordinate projection when extracting from a model (default: ``'R-z'``).
    phi : float or Quantity, optional
        If provided, plot the single azimuthal slice closest to ``phi`` instead
        of the azimuthal average.
    weight : str, Field, or ndarray, optional
        Optional weighting field for ``phi_average`` (ignored if ``phi`` is set).
    ax : matplotlib.axes.Axes, optional
        Target axes. Creates a new figure/axes when ``None``.
    length_unit : str, optional
        Spatial coordinate unit (default: ``'au'``).
    unit : str, optional
        Target Pint display unit for field values.
    log_r_ref : float, optional
        Reference radius in ``length_unit`` for ``coords='log-spherical'``.
    log10 : bool, optional
        Plot ``log10`` display values using ``scales.py`` floor/cap policy.
        Defaults to the field family's recommendation from ``style.py``.
    floor : float, optional
        Positive display floor when ``log10=True``.
    max_decades : float, optional
        Maximum colorbar dynamic range in dex when ``log10=True``.
    vmin, vmax : float, optional
        Explicit color limits in displayed units (``log10`` units if ``log10=True``).
    cmap : str or Colormap, optional
        Matplotlib colormap name (or ``'temperature'``).
    xscale, yscale : str, optional
        Axis scale (e.g. ``'log'`` or ``'linear'``).
    xlim, ylim : tuple of float, optional
        Explicit axis limits.
    colorbar : bool, optional
        Whether to attach a colorbar to ``ax`` (default: ``True``).
    colorbar_label : str, optional
        Override the automatic colorbar label.
    **pcolormesh_kwargs
        Additional keyword arguments forwarded to ``ax.pcolormesh``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the rendered map.
    """
    if isinstance(source, Slice2D):
        slc = source
    else:
        if field is None:
            raise ValueError("field is required when source is a Model or RadModel")
        if phi is None:
            slc = phi_average(
                source,
                field,
                coords=coords,
                length_unit=length_unit,
                unit=unit,
                weight=weight,
                log_r_ref=log_r_ref,
            )
        else:
            slc = slice_phi(
                source,
                field,
                phi=phi,
                coords=coords,
                length_unit=length_unit,
                unit=unit,
                log_r_ref=log_r_ref,
            )

    c_plot, vmin_use, vmax_use, cmap_use, label_use = _prepare_2d_display(
        slc,
        log10=log10,
        floor=floor,
        max_decades=max_decades,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        colorbar_label=colorbar_label,
    )

    ax = _resolve_axes(ax, figsize=(6.0, 4.5))
    mesh_artist = _draw_slice_pcolormesh(
        ax, slc, c_plot, cmap=cmap_use, vmin=vmin_use, vmax=vmax_use, kwargs=dict(pcolormesh_kwargs)
    )
    ax.set_xlabel(slc.x_label)
    ax.set_ylabel(slc.y_label)
    if xscale is not None:
        ax.set_xscale(xscale)
    if yscale is not None:
        ax.set_yscale(yscale)
    if xlim is not None:
        ax.set_xlim(float(xlim[0]), float(xlim[1]))
    if ylim is not None:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    if colorbar:
        ax.figure.colorbar(mesh_artist, ax=ax, label=label_use)
    return ax


def plot_xy(
    source: Union[ModelLike, Slice2D],
    field: FieldLike | None = None,
    *,
    plane: str = "xy",
    coord: float | Quantity = 0.0,
    theta_half_width: float | Quantity | None = None,
    ax=None,
    length_unit: str = "au",
    unit: str | None = None,
    log10: bool | None = None,
    floor: float | None = None,
    max_decades: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap=None,
    symlog_linthresh: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    **pcolormesh_kwargs: Any,
):
    """Plot a midplane ``(x, y)`` slice (or Cartesian plane slice) on ``ax``.

    Parameters
    ----------
    source : Model, RadModel, or Slice2D
        Model container (with ``field`` provided) or a pre-extracted ``Slice2D``.
    field : str or Field, optional
        Field to extract when ``source`` is a ``Model`` or ``RadModel``.
    plane : {'xy', 'xz', 'yz'}, optional
        Slice plane for Cartesian meshes (default: ``'xy'``).
    coord : float or Quantity, optional
        Normal coordinate for Cartesian slices (default: ``0.0``).
    theta_half_width : float or Quantity, optional
        Optional polar half-width around ``pi/2`` for spherical midplane averaging.
    ax : matplotlib.axes.Axes, optional
        Target axes. Creates a new figure/axes when ``None``.
    length_unit : str, optional
        Spatial coordinate unit (default: ``'au'``).
    unit : str, optional
        Target Pint display unit for field values.
    log10 : bool, optional
        Plot ``log10`` display values. Defaults to ``style.py`` recommendation.
    floor : float, optional
        Positive display floor when ``log10=True``.
    max_decades : float, optional
        Maximum dynamic range in dex when ``log10=True``.
    vmin, vmax : float, optional
        Explicit color limits.
    cmap : str or Colormap, optional
        Matplotlib colormap name or instance.
    symlog_linthresh : float, optional
        When set, apply symmetric-log x/y axes with this central linear width
        and clean signed decade ticks.
    xlim, ylim : tuple of float, optional
        Explicit spatial limits in ``length_unit``.
    colorbar : bool, optional
        Whether to attach a colorbar (default: ``True``).
    colorbar_label : str, optional
        Override automatic colorbar label.
    **pcolormesh_kwargs
        Additional keyword arguments forwarded to ``ax.pcolormesh``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the rendered map.
    """
    if isinstance(source, Slice2D):
        slc = source
    else:
        if field is None:
            raise ValueError("field is required when source is a Model or RadModel")
        model = source.model if hasattr(source, "model") and source.model is not None else source
        if model.mesh.coord_system == "cartesian":
            slc = slice_cartesian(
                source, field, plane=plane, coord=coord, length_unit=length_unit, unit=unit
            )
        else:
            slc = midplane_slice(
                source,
                field,
                theta_half_width=theta_half_width,
                length_unit=length_unit,
                unit=unit,
            )

    # Restrict automatic log limits to visible region when zoomed in
    limit_values = slc.values
    if (xlim is not None or ylim is not None) and (vmin is None or vmax is None):
        x_lo, x_hi = xlim if xlim is not None else (-np.inf, np.inf)
        y_lo, y_hi = ylim if ylim is not None else (-np.inf, np.inf)
        in_view = (
            (slc.x >= min(x_lo, x_hi))
            & (slc.x <= max(x_lo, x_hi))
            & (slc.y >= min(y_lo, y_hi))
            & (slc.y <= max(y_lo, y_hi))
        )
        if np.any(in_view):
            limit_values = slc.values[in_view]

    c_plot, vmin_use, vmax_use, cmap_use, label_use = _prepare_2d_display(
        slc,
        log10=log10,
        floor=floor,
        max_decades=max_decades,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        colorbar_label=colorbar_label,
        limit_values=limit_values,
        upper_percentile=99.5,
    )

    ax = _resolve_axes(ax, figsize=(6.0, 5.5))
    mesh_artist = _draw_slice_pcolormesh(
        ax, slc, c_plot, cmap=cmap_use, vmin=vmin_use, vmax=vmax_use, kwargs=dict(pcolormesh_kwargs)
    )
    ax.set_aspect("equal")
    ax.set_xlabel(slc.x_label)
    ax.set_ylabel(slc.y_label)
    if xlim is not None:
        ax.set_xlim(float(xlim[0]), float(xlim[1]))
    if ylim is not None:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    if symlog_linthresh is not None:
        linthresh = float(symlog_linthresh)
        if not np.isfinite(linthresh) or linthresh <= 0.0:
            raise ValueError("symlog_linthresh must be finite and > 0")
        ax.set_xscale("symlog", linthresh=linthresh)
        ax.set_yscale("symlog", linthresh=linthresh)
        max_abs = float(
            max(np.nanmax(np.abs(slc.x_edges)), np.nanmax(np.abs(slc.y_edges)))
        )
        min_power = int(np.ceil(np.log10(linthresh)))
        max_power = int(np.floor(np.log10(max_abs)))
        if max_power >= min_power:
            pos_ticks = 10.0 ** np.arange(min_power, max_power + 1)
            ticks = np.concatenate((-pos_ticks[::-1], [0.0], pos_ticks))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
    if colorbar:
        ax.figure.colorbar(mesh_artist, ax=ax, label=label_use)
    return ax


def plot_contour(
    source: Union[ModelLike, Slice2D],
    field: FieldLike | None = None,
    *,
    coords: CoordsLike = "R-z",
    phi: float | Quantity | None = None,
    levels: Sequence[float] = (0.5,),
    ax=None,
    length_unit: str = "au",
    unit: str | None = None,
    log_r_ref: float = 1.0,
    colors: str | Sequence[str] = "white",
    linewidths: float = 1.2,
    **contour_kwargs: Any,
):
    """Overlay contours of a 2D slice (e.g. ``disk_weight = 0.5``) onto ``ax``.

    Parameters
    ----------
    source : Model, RadModel, or Slice2D
        Model container or pre-extracted ``Slice2D``.
    field : str or Field, optional
        Field to extract when ``source`` is a ``Model`` or ``RadModel``.
    coords : {'R-z', 'r-z/r', 'R-z/R', 'log-spherical'}, optional
        Projection matching the underlying axes (default: ``'R-z'``).
    phi : float or Quantity, optional
        Optional azimuth for ``slice_phi`` (default: azimuthal average).
    levels : sequence of float, optional
        Contour levels (default: ``(0.5,)``).
    ax : matplotlib.axes.Axes, optional
        Target axes.
    length_unit : str, optional
        Spatial coordinate unit (default: ``'au'``).
    unit : str, optional
        Target Pint display unit.
    log_r_ref : float, optional
        Reference radius in ``length_unit`` for ``coords='log-spherical'``.
    colors : str or sequence of str, optional
        Contour line color(s) (default: ``'white'``).
    linewidths : float, optional
        Contour line width (default: ``1.2``).
    **contour_kwargs
        Additional keyword arguments forwarded to ``ax.contour``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes with contours drawn.
    """
    if isinstance(source, Slice2D):
        slc = source
    else:
        if field is None:
            raise ValueError("field is required when source is a Model or RadModel")
        if phi is None:
            slc = phi_average(
                source,
                field,
                coords=coords,
                length_unit=length_unit,
                unit=unit,
                log_r_ref=log_r_ref,
            )
        else:
            slc = slice_phi(
                source,
                field,
                phi=phi,
                coords=coords,
                length_unit=length_unit,
                unit=unit,
                log_r_ref=log_r_ref,
            )

    ax = _resolve_axes(ax, figsize=(6.0, 4.5))
    ax.contour(
        slc.x,
        slc.y,
        slc.values,
        levels=list(levels),
        colors=colors,
        linewidths=linewidths,
        **contour_kwargs,
    )
    return ax


def plot_profile(
    source: Union[ModelLike, Profile1D],
    field: FieldLike | None = None,
    *,
    mode: str = "midplane",
    radius: float | Quantity | None = None,
    phi: float | Quantity | None = None,
    z_coords: str = "z/R",
    ax=None,
    length_unit: str = "au",
    unit: str | None = None,
    xscale: str | None = None,
    yscale: str | None = None,
    label: str | None = None,
    **plot_kwargs: Any,
):
    """Plot a 1D radial or vertical profile onto ``ax``.

    Parameters
    ----------
    source : Model, RadModel, or Profile1D
        Model container or pre-extracted ``Profile1D``.
    field : str or Field, optional
        Field to extract when ``source`` is a ``Model`` or ``RadModel``.
    mode : {'midplane', 'volume_mean', 'surface_density'}, optional
        Radial reduction mode when ``radius is None`` (default: ``'midplane'``).
    radius : float or Quantity, optional
        If provided, extract a vertical profile at this cylindrical radius ``R``
        instead of a radial profile.
    phi : float or Quantity, optional
        Optional azimuth for ``vertical_profile``.
    z_coords : {'z/R', 'z'}, optional
        Vertical coordinate axis when ``radius`` is provided.
    ax : matplotlib.axes.Axes, optional
        Target axes (pass an existing ``ax`` to overplot multiple fields or runs).
    length_unit : str, optional
        Spatial coordinate unit (default: ``'au'``).
    unit : str, optional
        Target Pint display unit.
    xscale, yscale : str, optional
        Axis scales (defaults to ``'log'`` on radial axes and field-style log
        scale on y when creating a new axis).
    label : str, optional
        Curve legend label.
    **plot_kwargs
        Additional keyword arguments forwarded to ``ax.plot``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the plotted curve.
    """
    if isinstance(source, Profile1D):
        prof = source
    else:
        if field is None:
            raise ValueError("field is required when source is a Model or RadModel")
        if radius is not None:
            prof = vertical_profile(
                source,
                field,
                radius=radius,
                phi=phi,
                z_coords=z_coords,
                length_unit=length_unit,
                unit=unit,
            )
        else:
            prof = radial_profile(
                source,
                field,
                mode=mode,
                length_unit=length_unit,
                unit=unit,
            )

    created = ax is None
    ax = _resolve_axes(ax, figsize=(6.0, 4.0))
    style = field_style(prof.field_name)
    curve_label = style.label if label is None else label
    ax.plot(prof.coord, prof.values, label=curve_label, **plot_kwargs)

    if created or not ax.get_xlabel():
        ax.set_xlabel(prof.coord_label)
    if created or not ax.get_ylabel():
        ax.set_ylabel(format_colorbar_label(prof.field_name, prof.unit, log10=False, style=style))

    if xscale is not None:
        ax.set_xscale(xscale)
    elif created and prof.mode != "vertical":
        ax.set_xscale("log")

    if yscale is not None:
        ax.set_yscale(yscale)
    elif created and style.log10 and np.any(prof.values[np.isfinite(prof.values)] > 0.0):
        ax.set_yscale("log")

    return ax
