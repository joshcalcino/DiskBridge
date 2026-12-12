"""Check the hotspot energy budget and UV spectrum of a synthetic star."""

from dataclasses import replace
from math import pi

import pytest

import diskbridge
from diskbridge._constants import G_GRAV, SIGMA_SB, SOLAR_MASS
from diskbridge._params import parse_params
from diskbridge.model.stellar import (
    compute_star_uv_source_strength,
    planck_band_luminosity,
    planck_band_photon_luminosity,
)
from diskbridge.radmc3d.cache import check_cache_validity
from diskbridge.radmc3d.model import _MCTHERM_PARAM_KEYS
from diskbridge.radmc3d.writer import RadWriter


@pytest.mark.parametrize(("start_radius", "luminosity_factor"), [(None, 1.0), (5.0, 0.8), (2.5, 0.6)])
def test_hotspot_spectrum_uses_finite_launch_radius(tmp_path, start_radius, luminosity_factor):
    writer = RadWriter(diskbridge.Model(), organize_files=False)
    config = tmp_path / "params.txt"
    config.write_text(
        "mdot = 1e-8\n"
        "accretion_fill_factor = 0.01\n"
        f"accretion_start_radius_rstar = {start_radius}\n"
        "n_lambda = 4\n"
    )
    writer.params = parse_params(config)
    writer.write_stars(tmp_path)

    values = (tmp_path / "stars.inp").read_text().splitlines()
    assert values[1].split() == ["2", "4"]
    hotspot_radius = float(values[3].split()[0])
    hotspot_temperature = -float(values[-1])
    stellar_radius = writer.params.rstar.to("cm").magnitude
    stellar_mass = writer.params.mstar.to("g").magnitude
    stellar_temperature = writer.params.teff.to("K").magnitude
    mdot_cgs = writer.params.mdot * SOLAR_MASS / (365.25 * 86400.0)
    expected_luminosity = luminosity_factor * G_GRAV * stellar_mass * mdot_cgs / stellar_radius
    written_luminosity = 4.0 * pi * hotspot_radius**2 * SIGMA_SB * hotspot_temperature**4

    assert hotspot_radius == pytest.approx(0.1 * stellar_radius, rel=1e-6)
    assert written_luminosity == pytest.approx(expected_luminosity, rel=2e-6)

    band_cm = (91.2e-7, 111.8e-7)
    for weighting, integrate in [("energy", planck_band_luminosity), ("photon", planck_band_photon_luminosity)]:
        expected_uv = integrate(stellar_radius, stellar_temperature, *band_cm)
        expected_uv += integrate(hotspot_radius, hotspot_temperature, *band_cm)
        actual_uv = compute_star_uv_source_strength(writer.params, *band_cm, weighting=weighting)
        assert actual_uv == pytest.approx(expected_uv, rel=1e-5)


def test_writer_rejects_launch_at_stellar_surface(tmp_path):
    writer = RadWriter(diskbridge.Model(), organize_files=False)
    writer.params = replace(writer.params, mdot=1.0e-8, accretion_start_radius_rstar=1.0)

    with pytest.raises(ValueError, match="accretion_start_radius_rstar"):
        writer.write_stars(tmp_path)

    assert not (tmp_path / "stars.inp").exists()


def test_launch_radius_changes_rt_cache_identity(tmp_path):
    thermal_output = tmp_path / "dust_temperature.bdat"
    thermal_output.touch()
    cached = tmp_path / "cached_params.txt"
    cached.write_text("mdot = 1e-8\n")
    current = tmp_path / "current_params.txt"
    current.write_text("mdot = 1e-8\naccretion_start_radius_rstar = None\n")

    assert check_cache_validity(thermal_output, current, cached, _MCTHERM_PARAM_KEYS)

    current.write_text("mdot = 1e-8\naccretion_start_radius_rstar = 5\n")

    assert not check_cache_validity(thermal_output, current, cached, _MCTHERM_PARAM_KEYS)
