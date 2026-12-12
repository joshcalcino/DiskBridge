"""Protect line-cube FITS flux units and spatial/spectral coordinate metadata.

The synthetic cube checks the endpoint-inclusive RADMC-3D ``widthkms``
convention without running the external ray tracer.
"""

from __future__ import annotations

from astropy.io import fits
from astropy import units as u
import numpy as np
import pytest

from diskbridge import Quantity
from diskbridge._constants import C_LIGHT
from diskbridge.radmc3d import RadImage, read_line_fits_cube


def test_multiangle_line_fits_uses_radmc_velocity_half_width(tmp_path):
    image = RadImage.__new__(RadImage)
    intensity = (np.arange(2 * 2 * 121).reshape(2, 2, 121) + 1) * 1.0e-13
    image.multi_angle_images = [intensity]
    image.viewing_angles = [(30.0, 270.0, 0.0)]
    image.nx = 2
    image.ny = 2
    image.nfreq = 121
    # At 140 pc these rectangular pixels subtend 1 by 2 arcseconds.
    image.sizepix_x = (140 * u.au).to_value(u.cm)
    image.sizepix_y = (280 * u.au).to_value(u.cm)
    image.widthkms = 6.0

    output = tmp_path / "line.fits"
    image._write_multiangle_fits(
        output,
        distance=140.0,
        coord="0h0m0s 0d0m0s",
        nu0=345.7959899e9,
    )

    header = fits.getheader(output)
    assert header["CRVAL3"] == -6.0
    assert header["CDELT3"] == 0.1
    assert header["CRVAL3"] + (header["NAXIS3"] - 1) * header["CDELT3"] == 6.0
    assert header["BUNIT"] == "Jy/pixel"
    pixel_solid_angle = (1 * u.arcsec * 2 * u.arcsec).to_value(u.sr)
    expected_flux = intensity.transpose(2, 1, 0) * pixel_solid_angle * 1.0e23
    np.testing.assert_allclose(fits.getdata(output)[0, 0, 0], expected_flux, rtol=1.0e-7)


def test_read_line_fits_cube_normalizes_velocity_to_kms(tmp_path):
    """FITS CUNIT3 velocity headers (including FITS space-exponent form) convert via Pint."""
    for unit_str in ("m/s", "m s-1"):
        cube_path = tmp_path / f"casa_cube_{unit_str.replace('/', '_').replace(' ', '_')}.fits"
        header = fits.Header()
        header["CRVAL3"] = -1000.0
        header["CRPIX3"] = 1.0
        header["CDELT3"] = 500.0
        header["CUNIT3"] = unit_str
        fits.PrimaryHDU(np.zeros((3, 2, 2)), header=header).writeto(cube_path)

        cube, velocities, metadata = read_line_fits_cube(cube_path)

        assert cube.shape == (3, 2, 2)
        np.testing.assert_allclose(velocities, [-1.0, -0.5, 0.0])
        assert metadata["velocity_unit"] == "km/s"
        assert metadata["source_velocity_unit"] == unit_str


@pytest.mark.parametrize("casa", [False, True])
def test_binary_image_read_and_write_fits_aligns_channels_and_wcs(tmp_path, casa):
    """readImage preserves file channel alignment; writeFits writes ascending FREQ WCS."""
    nx, ny, nfreq = 3, 2, 4
    sizepix_x = (100.0 * u.au).to_value(u.cm)
    sizepix_y = (150.0 * u.au).to_value(u.cm)
    # Increasing wavelengths (decreasing frequencies), matching RADMC-3D image.bout.
    freqs_desc = np.array([345.80e9, 345.79e9, 345.78e9, 345.77e9], dtype=np.float64)
    wavs_asc = C_LIGHT / freqs_desc * 1e4
    # Raw binary layout is (nfreq, ny, nx).
    raw = np.arange(1, nx * ny * nfreq + 1, dtype=np.float64).reshape(nfreq, ny, nx) * 1.0e-14

    bout_path = tmp_path / "image.bout"
    with open(bout_path, "wb") as handle:
        np.array([1, nx, ny, nfreq], dtype=np.int64).tofile(handle)
        np.array([sizepix_x, sizepix_y], dtype=np.float64).tofile(handle)
        wavs_asc.tofile(handle)
        raw.tofile(handle)

    img = RadImage.__new__(RadImage)
    img.model_dir = tmp_path
    img.readImage(bout_path)

    # Channel 0 stays aligned across wav, freq, and image (highest frequency).
    np.testing.assert_allclose(img.wav, wavs_asc, rtol=1.0e-14)
    np.testing.assert_allclose(img.freq, freqs_desc, rtol=1.0e-13)
    assert img.image.shape == (nx, ny, nfreq)
    np.testing.assert_allclose(img.image[:, :, 0], raw[0].T, rtol=1.0e-14)

    dpc = 140.0
    fits_path = tmp_path / f"out_casa_{casa}.fits"
    img.writeFits(fits_path, dpc=dpc, casa=casa)

    data = fits.getdata(fits_path)
    header = fits.getheader(fits_path)
    pc_cm = Quantity(1.0, "pc").to("cm").magnitude
    conv = sizepix_x * sizepix_y / (dpc * pc_cm) ** 2 * 1e23

    assert header["CTYPE3"] == "FREQ"
    assert header["CRPIX3"] == 1.0
    assert header["CRVAL3"] == pytest.approx(freqs_desc[-1], rel=1.0e-12)
    assert header["CDELT3"] > 0.0
    assert header["CRVAL3"] + (nfreq - 1) * header["CDELT3"] == pytest.approx(
        freqs_desc[0], rel=1.0e-12
    )
    assert header["NAXIS1"] == nx
    assert header["NAXIS2"] == ny
    assert header["NAXIS3"] == nfreq

    expected_cube = raw[::-1] * conv  # Ascending frequency order, shape (nfreq, ny, nx).
    if casa:
        assert data.shape == (1, nfreq, ny, nx)
        np.testing.assert_allclose(data[0], expected_cube, rtol=1.0e-12)
    else:
        assert data.shape == (nfreq, ny, nx)
        np.testing.assert_allclose(data, expected_cube, rtol=1.0e-12)
