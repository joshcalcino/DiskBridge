"""Protect sky-plane FITS image and line-cube plotting on synthetic FITS cubes."""

from __future__ import annotations

from astropy.io import fits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diskbridge.visualization.fits import (
    plot_channel_maps,
    plot_moment_maps,
    plot_sky_map,
    plot_spectrum,
    sky_extent_from_header,
)


def _write_synthetic_cube(path, *, nchan: int = 5, ny: int = 8, nx: int = 8):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[:ny, :nx]
    spatial = np.exp(-((xx - 3.5) ** 2 + (yy - 3.5) ** 2) / 4.0)
    vel_profile = np.exp(-0.5 * np.linspace(-2.0, 2.0, nchan) ** 2)
    cube = vel_profile[:, None, None] * spatial[None, :, :] + 1.0e-4 * rng.uniform(
        0.5, 1.5, size=(nchan, ny, nx)
    )
    header = fits.Header()
    header["CRPIX1"] = (nx + 1.0) / 2.0
    header["CDELT1"] = -0.1 / 3600.0
    header["CUNIT1"] = "deg"
    header["CRPIX2"] = (ny + 1.0) / 2.0
    header["CDELT2"] = 0.1 / 3600.0
    header["CUNIT2"] = "deg"
    header["DISTANCE"] = 140.0
    header["CRVAL3"] = -2000.0
    header["CRPIX3"] = 1.0
    header["CDELT3"] = 1000.0
    header["CUNIT3"] = "m/s"
    header["BUNIT"] = "Jy/beam"
    header["BMAJ"] = 0.2 / 3600.0
    header["BMIN"] = 0.15 / 3600.0
    header["BPA"] = 30.0
    fits.PrimaryHDU(cube, header=header).writeto(path)
    return header


def test_sky_extent_from_header_arcsec_and_au(tmp_path) -> None:
    cube_path = tmp_path / "cube.fits"
    header = _write_synthetic_cube(cube_path)

    ext_arcsec = sky_extent_from_header(header, shape=(8, 8), coord_unit="arcsec")
    ext_au = sky_extent_from_header(header, shape=(8, 8), coord_unit="au")

    # CDELT1 < 0 gives RA positive to the left
    assert ext_arcsec[0] > ext_arcsec[1]
    assert np.isclose(ext_arcsec[0], 0.4)
    assert np.isclose(ext_arcsec[2], -0.4)
    np.testing.assert_allclose(ext_au, np.asarray(ext_arcsec) * 140.0)


def test_plot_sky_map_and_spectrum_return_axes(tmp_path) -> None:
    cube_path = tmp_path / "cube.fits"
    _write_synthetic_cube(cube_path)

    ax_sky = plot_sky_map(
        cube_path,
        channel=2,
        coord_unit="au",
        log=True,
        beam=True,
        star=True,
    )
    try:
        assert len(ax_sky.images) == 1
        assert len(ax_sky.patches) == 1
    finally:
        plt.close(ax_sky.figure)

    ax_spec = plot_spectrum(cube_path, title="CO")
    try:
        assert len(ax_spec.lines) == 1
    finally:
        plt.close(ax_spec.figure)


def test_plot_channel_and_moment_maps_return_figures(tmp_path) -> None:
    cube_path = tmp_path / "cube.fits"
    _write_synthetic_cube(cube_path)

    ch_fig = plot_channel_maps(cube_path, max_panels=4, title="Channels")
    try:
        assert len(ch_fig.axes) >= 4
    finally:
        plt.close(ch_fig)

    mom_fig = plot_moment_maps(cube_path, title="Moments")
    try:
        assert len(mom_fig.axes) >= 3
    finally:
        plt.close(mom_fig)
