"""Composable Matplotlib helpers for sky-plane FITS images and line cubes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import numpy as np

from .scales import apply_log_colorbar_ticks, log10_display_limits
from .style import resolve_cmap


def _finite_limits(
    values: np.ndarray,
    lower: float = 1.0,
    upper: float = 99.0,
) -> tuple[float | None, float | None]:
    good = np.asarray(values, dtype=float)
    good = good[np.isfinite(good)]
    if good.size == 0:
        return None, None
    return float(np.nanpercentile(good, lower)), float(np.nanpercentile(good, upper))


def _positive_log_norm(values: np.ndarray, *, max_decades: float = 4.0, lower_percentile: float = 0.1):
    from matplotlib.colors import LogNorm

    arr = np.asarray(values, dtype=float)
    pos = arr[np.isfinite(arr) & (arr > 0.0)]
    if pos.size == 0:
        return None
    vmin_log, vmax_log = log10_display_limits(
        pos,
        floor=float(np.min(pos)),
        lower_percentile=lower_percentile,
        upper_percentile=100.0,
        max_decades=max_decades,
    )
    return LogNorm(vmin=10.0**vmin_log, vmax=10.0**vmax_log)


def _mask_nonpositive(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan)


def _mask_below_residual_snr(
    cube: np.ndarray,
    residual: np.ndarray,
    *,
    snr_threshold: float,
) -> np.ndarray:
    """Mask emission below ``snr_threshold`` times the per-channel residual MAD."""
    if cube.shape != residual.shape:
        raise ValueError(
            f"Image and residual cube shapes differ: {cube.shape} != {residual.shape}"
        )
    noise = np.empty(cube.shape[0], dtype=float)
    for channel, plane in enumerate(residual):
        median = float(np.nanmedian(plane))
        noise[channel] = 1.4826 * float(np.nanmedian(np.abs(plane - median)))
    threshold = float(snr_threshold) * noise[:, None, None]
    return np.where(np.isfinite(cube) & (cube >= threshold), cube, np.nan)


def sky_extent_from_header(
    header,
    *,
    shape: tuple[int, int],
    dpc: float | None = None,
    coord_unit: str = "arcsec",
) -> tuple[float, float, float, float]:
    """Compute ``imshow`` sky-offset extent ``(x0, x1, y0, y1)`` from FITS WCS.

    Parameters
    ----------
    header : astropy.io.fits.Header or Mapping
        FITS header carrying ``CDELT1``, ``CDELT2``, ``CRPIX1``, ``CRPIX2``
        (and optionally ``DISTANCE`` in pc).
    shape : tuple of int
        2D image shape ``(ny, nx)``.
    dpc : float, optional
        Source distance in parsecs when ``coord_unit='au'``. Falls back to
        ``header['DISTANCE']`` if present.
    coord_unit : {'arcsec', 'au'}, optional
        Output offset unit (default: ``'arcsec'``).

    Returns
    -------
    tuple of float
        ``(x0, x1, y0, y1)`` extent suitable for ``ax.imshow(..., origin='lower')``,
        preserving the RA sign convention of ``CDELT1``.
    """
    ny, nx = int(shape[0]), int(shape[1])
    cdelt1 = float(header.get("CDELT1", -1.0 / 3600.0))
    cdelt2 = float(header.get("CDELT2", 1.0 / 3600.0))
    crpix1 = float(header.get("CRPIX1", (nx + 1.0) / 2.0))
    crpix2 = float(header.get("CRPIX2", (ny + 1.0) / 2.0))

    cunit1 = str(header.get("CUNIT1", "deg")).strip().lower()
    deg_to_arcsec = 3600.0 if cunit1 in ("", "deg", "degree", "degrees") else 1.0
    dx = cdelt1 * deg_to_arcsec
    dy = cdelt2 * deg_to_arcsec

    unit_norm = str(coord_unit).strip().lower()
    if unit_norm == "au":
        dist = float(dpc) if dpc is not None else float(header["DISTANCE"])
        scale = dist
    elif unit_norm == "arcsec":
        scale = 1.0
    else:
        raise ValueError(f"Unsupported coord_unit={coord_unit!r}; expected 'arcsec' or 'au'")

    x0 = (0.5 - crpix1) * dx * scale
    x1 = (nx + 0.5 - crpix1) * dx * scale
    y0 = (0.5 - crpix2) * dy * scale
    y1 = (ny + 0.5 - crpix2) * dy * scale
    return (x0, x1, y0, y1)


def _beam_from_header(header, *, dpc: float | None, coord_unit: str) -> tuple[float, float, float] | None:
    if "BMAJ" not in header or "BMIN" not in header:
        return None
    bmaj_arcsec = float(header["BMAJ"]) * 3600.0
    bmin_arcsec = float(header["BMIN"]) * 3600.0
    bpa_deg = float(header.get("BPA", 0.0))
    scale = (
        (float(dpc) if dpc is not None else float(header["DISTANCE"]))
        if coord_unit.strip().lower() == "au"
        else 1.0
    )
    return (bmaj_arcsec * scale, bmin_arcsec * scale, bpa_deg)


def plot_sky_map(
    source: Union[str, Path, np.ndarray],
    *,
    ax=None,
    channel: int = 0,
    extent: tuple[float, float, float, float] | None = None,
    dpc: float | None = None,
    coord_unit: str = "arcsec",
    log: bool = False,
    max_decades: float = 4.0,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "inferno",
    colorbar: bool = True,
    colorbar_label: str | None = None,
    beam: tuple[float, float, float] | bool | None = False,
    star: bool = False,
    **imshow_kwargs: Any,
):
    """Plot a 2D sky-plane image (from a FITS file or array) onto ``ax``.

    Parameters
    ----------
    source : str, pathlib.Path, or ndarray
        Path to a 2D/3D FITS image or a 2D/3D NumPy array.
    ax : matplotlib.axes.Axes, optional
        Target axes. Creates a new figure/axes when ``None``.
    channel : int, optional
        Channel index to display when ``source`` is a 3D cube (default: ``0``).
    extent : tuple of float, optional
        Explicit ``(x0, x1, y0, y1)`` extent. Derived from FITS WCS when ``None``.
    dpc : float, optional
        Source distance in pc when ``coord_unit='au'``.
    coord_unit : {'arcsec', 'au'}, optional
        Sky-offset coordinate unit when reading WCS (default: ``'arcsec'``).
    log : bool, optional
        Display with a positive ``LogNorm`` (default: ``False``).
    max_decades : float, optional
        Maximum log dynamic range in dex when ``log=True`` and limits are auto.
    vmin, vmax : float, optional
        Explicit linear display limits.
    cmap : str or Colormap, optional
        Colormap name or instance (default: ``'inferno'``).
    colorbar : bool, optional
        Whether to attach a colorbar (default: ``True``).
    colorbar_label : str, optional
        Colorbar label (defaults to FITS ``BUNIT`` when available).
    beam : tuple of (bmaj, bmin, bpa_deg), bool, or None, optional
        Beam ellipse to draw in the lower-left corner. Pass ``True`` to read
        ``BMAJ``/``BMIN``/``BPA`` from the FITS header automatically.
    star : bool, optional
        If ``True``, mark ``(0, 0)`` with a central white ``'+'``.
    **imshow_kwargs
        Additional keyword arguments forwarded to ``ax.imshow``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the rendered sky image.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Ellipse

    header = None
    bunit = ""
    if isinstance(source, (str, Path)):
        from diskbridge.radmc3d.image import read_line_fits_cube

        cube, _, meta = read_line_fits_cube(source)
        image = cube[int(channel)]
        header = meta["header"]
        bunit = str(meta.get("bunit", ""))
    else:
        arr = np.asarray(source, dtype=float)
        if arr.ndim == 2:
            image = arr
        elif arr.ndim == 3:
            image = arr[int(channel)]
        else:
            raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if extent is None and header is not None and "CDELT1" in header:
        extent = sky_extent_from_header(
            header, shape=image.shape, dpc=dpc, coord_unit=coord_unit
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.0))

    cmap_obj = resolve_cmap(cmap)
    norm = imshow_kwargs.pop("norm", None)
    data_to_show = image
    if log and norm is None:
        data_to_show = _mask_nonpositive(image)
        if vmin is not None and vmax is not None:
            norm = LogNorm(vmin=float(vmin), vmax=float(vmax))
        else:
            norm = _positive_log_norm(data_to_show, max_decades=max_decades)
            if norm is not None and (vmin is not None or vmax is not None):
                norm = LogNorm(
                    vmin=float(vmin) if vmin is not None else norm.vmin,
                    vmax=float(vmax) if vmax is not None else norm.vmax,
                )
        cmap_obj = cmap_obj.copy()
        cmap_obj.set_bad("black")

    im_kwargs = dict(imshow_kwargs)
    if norm is not None:
        im = ax.imshow(data_to_show, origin="lower", extent=extent, cmap=cmap_obj, norm=norm, **im_kwargs)
    else:
        im = ax.imshow(
            data_to_show, origin="lower", extent=extent, cmap=cmap_obj, vmin=vmin, vmax=vmax, **im_kwargs
        )

    if extent is not None:
        unit_label = str(coord_unit).strip()
        ax.set_xlabel(f"RA offset [{unit_label}]")
        ax.set_ylabel(f"Dec offset [{unit_label}]")

    if star:
        ax.plot(0.0, 0.0, "+", color="white", ms=5, mew=0.8)

    beam_spec = None
    if beam is True and header is not None:
        beam_spec = _beam_from_header(header, dpc=dpc, coord_unit=coord_unit)
    elif isinstance(beam, tuple) and len(beam) == 3:
        beam_spec = (float(beam[0]), float(beam[1]), float(beam[2]))

    if beam_spec is not None:
        bmaj, bmin, bpa_deg = beam_spec
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        cx = x_lo + 0.12 * (x_hi - x_lo)
        cy = y_lo + 0.12 * (y_hi - y_lo)
        patch = Ellipse(
            (cx, cy),
            width=bmin,
            height=bmaj,
            angle=bpa_deg,
            facecolor="white",
            edgecolor="black",
            linewidth=0.7,
        )
        ax.add_patch(patch)

    if colorbar:
        cbar = ax.figure.colorbar(im, ax=ax, label=colorbar_label or bunit or "intensity")
        if log and norm is not None:
            apply_log_colorbar_ticks(cbar, norm)

    return ax


def plot_spectrum(
    fits_path: str | Path,
    *,
    ax=None,
    label: str | None = None,
    title: str | None = None,
    **plot_kwargs: Any,
):
    """Plot the spatially integrated line spectrum from a FITS cube onto ``ax``.

    Parameters
    ----------
    fits_path : str or pathlib.Path
        Path to a line FITS cube.
    ax : matplotlib.axes.Axes, optional
        Target axes (pass an existing ``ax`` to compare multiple cubes).
    label : str, optional
        Legend label for the spectrum curve.
    title : str, optional
        Optional axes title.
    **plot_kwargs
        Additional keyword arguments forwarded to ``ax.plot``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the plotted spectrum.
    """
    import matplotlib.pyplot as plt
    from diskbridge.radmc3d.image import read_line_fits_cube

    cube, velocities, meta = read_line_fits_cube(fits_path)
    spectrum = np.nansum(cube, axis=(1, 2))

    created = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.0))

    curve_label = label or Path(fits_path).stem
    ax.plot(velocities, spectrum, label=curve_label, **plot_kwargs)
    if created or not ax.get_xlabel():
        ax.set_xlabel("velocity [km/s]")
    if created or not ax.get_ylabel():
        bunit = meta.get("bunit", "")
        ax.set_ylabel(f"summed intensity [{bunit}]" if bunit else "summed intensity")
    ax.grid(True, alpha=0.25)
    if title:
        ax.set_title(title)
    ax.legend()
    return ax


def plot_channel_maps(
    fits_path: str | Path,
    *,
    axes=None,
    title: str | None = None,
    max_panels: int = 12,
    cmap: str = "inferno",
    residual_fits_path: str | Path | None = None,
    snr_threshold: float = 3.0,
):
    """Build a multi-panel figure of representative line channel maps.

    Parameters
    ----------
    fits_path : str or pathlib.Path
        Path to a line FITS cube.
    axes : ndarray of matplotlib.axes.Axes, optional
        Pre-created grid of axes. If ``None``, creates a figure automatically.
    title : str, optional
        Optional figure suptitle.
    max_panels : int, optional
        Maximum number of sampled velocity channels (default: ``12``).
    cmap : str or Colormap, optional
        Colormap name or instance (default: ``'inferno'``).
    residual_fits_path : str or pathlib.Path, optional
        Optional residual FITS cube used to mask emission below ``snr_threshold``.
    snr_threshold : float, optional
        Per-channel residual S/N masking threshold (default: ``3.0``).

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the channel-map grid (not saved or closed).
    """
    import matplotlib.pyplot as plt
    from diskbridge.radmc3d.image import read_line_fits_cube

    cube, velocities, meta = read_line_fits_cube(fits_path)
    if residual_fits_path is not None:
        residual, _, _ = read_line_fits_cube(residual_fits_path)
        cube = _mask_below_residual_snr(cube, residual, snr_threshold=snr_threshold)

    nchan = cube.shape[0]
    nshow = min(int(max_panels), nchan)
    indices = np.unique(np.linspace(0, nchan - 1, nshow, dtype=int))
    nshow = int(indices.size)

    if axes is None:
        ncols = min(4, nshow)
        nrows = int(np.ceil(nshow / ncols))
        fig, axes_arr = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
        axes_arr = np.atleast_1d(axes_arr).reshape(nrows, ncols)
    else:
        axes_arr = np.atleast_1d(axes)
        fig = axes_arr.flat[0].figure

    log_norm = _positive_log_norm(cube[indices], max_decades=4.0, lower_percentile=0.1)
    cmap_obj = resolve_cmap(cmap).copy()
    cmap_obj.set_bad("black")

    last_im = None
    for ax, idx in zip(axes_arr.flat, indices):
        if log_norm is None:
            vmin, vmax = _finite_limits(cube[idx], 1.0, 99.5)
            last_im = ax.imshow(cube[idx], origin="lower", cmap=cmap_obj, vmin=vmin, vmax=vmax)
        else:
            last_im = ax.imshow(
                _mask_nonpositive(cube[idx]),
                origin="lower",
                cmap=cmap_obj,
                norm=log_norm,
            )
        ax.set_title(f"v={velocities[idx]:.2f} km/s")
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes_arr.flat[nshow:]:
        ax.axis("off")

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes_arr.ravel().tolist(), shrink=0.88)
        label = meta.get("bunit") or "intensity"
        if log_norm is not None:
            label = f"{label} (log color scale)"
            apply_log_colorbar_ticks(cbar, log_norm)
        cbar.set_label(label)
    if title:
        fig.suptitle(title)
    return fig


def plot_moment_maps(
    fits_path: str | Path,
    *,
    axes=None,
    title: str | None = None,
    cmap: str = "magma",
    residual_fits_path: str | Path | None = None,
    snr_threshold: float = 3.0,
):
    """Build a three-panel figure of moment-0, peak-channel, and centroid maps.

    Parameters
    ----------
    fits_path : str or pathlib.Path
        Path to a line FITS cube.
    axes : sequence of 3 matplotlib.axes.Axes, optional
        Optional target axes. Creates a ``(1, 3)`` figure when ``None``.
    title : str, optional
        Optional figure suptitle.
    cmap : str or Colormap, optional
        Colormap for moment-0 and peak panels (default: ``'magma'``).
    residual_fits_path : str or pathlib.Path, optional
        Optional residual FITS cube for per-channel S/N masking.
    snr_threshold : float, optional
        Per-channel residual S/N masking threshold (default: ``3.0``).

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the three moment panels (not saved or closed).
    """
    import matplotlib.pyplot as plt
    from diskbridge.radmc3d.image import read_line_fits_cube

    cube, velocities, meta = read_line_fits_cube(fits_path)
    if residual_fits_path is not None:
        residual, _, _ = read_line_fits_cube(residual_fits_path)
        cube = _mask_below_residual_snr(cube, residual, snr_threshold=snr_threshold)

    dv = float(np.nanmedian(np.diff(velocities))) if velocities.size > 1 else 1.0
    positive = np.where(np.isfinite(cube), cube, 0.0)
    moment0 = np.sum(positive, axis=0) * abs(dv)
    peak = np.max(np.where(np.isfinite(cube), cube, -np.inf), axis=0)
    peak[~np.isfinite(peak)] = np.nan
    denom = np.sum(positive, axis=0)
    centroid = np.divide(
        np.sum(positive * velocities[:, None, None], axis=0),
        denom,
        out=np.full_like(denom, np.nan, dtype=float),
        where=denom > 0.0,
    )

    bunit = meta.get("bunit", "")
    panels = (
        (moment0, f"moment 0\n[{bunit} km/s]", cmap, True),
        (peak, f"peak\n[{bunit}]", cmap, True),
        (centroid, "centroid [km/s]", "RdBu_r", False),
    )

    if axes is None:
        fig, axes_arr = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    else:
        axes_arr = list(np.ravel(axes))
        if len(axes_arr) != 3:
            raise ValueError(f"plot_moment_maps expects 3 axes, got {len(axes_arr)}")
        fig = axes_arr[0].figure

    for ax, (arr, label, cm, use_log) in zip(axes_arr, panels):
        if use_log:
            norm = _positive_log_norm(arr, max_decades=4.0, lower_percentile=0.1)
            cmap_obj = resolve_cmap(cm).copy()
            cmap_obj.set_bad("black")
            if norm is not None:
                im = ax.imshow(_mask_nonpositive(arr), origin="lower", cmap=cmap_obj, norm=norm)
                panel_title = f"{label} (log color scale)"
            else:
                vmin, vmax = _finite_limits(arr, 1.0, 99.0)
                im = ax.imshow(arr, origin="lower", cmap=cmap_obj, vmin=vmin, vmax=vmax)
                panel_title = label
        else:
            vmin, vmax = _finite_limits(arr, 1.0, 99.0)
            vmax_abs = float(np.nanmax(np.abs([vmin or 0.0, vmax or 0.0])))
            im = ax.imshow(
                arr,
                origin="lower",
                cmap=resolve_cmap(cm),
                vmin=-vmax_abs,
                vmax=vmax_abs,
            )
            norm = None
            panel_title = label

        ax.set_title(panel_title)
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, shrink=0.84)
        if use_log and norm is not None:
            apply_log_colorbar_ticks(cbar, norm)

    if title:
        fig.suptitle(title)
    return fig
