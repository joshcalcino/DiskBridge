"""Smoke tests for DiskBridge's public import surface.

These tests intentionally check only curated public imports and tiny public
object construction. They are not a private-module import census.
"""

from __future__ import annotations

import pytest

import diskbridge
from diskbridge import DustOpacity, Model, Quantity, add_units, read_params, units
from diskbridge.chemistry import ChemistryResult, load_chemistry_outputs, run_chemistry
from diskbridge.model import (
    DustOpacity as ModelDustOpacity,
    Field,
    Mesh,
    RadialGasBackground,
    apply_radial_amax,
    apply_radial_dust_transport,
    build_smoothed_radial_gas_background,
    set_mask_from_joos_disk,
)
from diskbridge.radmc3d import RadData, RadImage, RadModel, RadMolecule, RadWriter, read_line_fits_cube
import diskbridge.visualization as viz


def test_public_package_exports_are_available():
    """The curated top-level public API should import without side effects."""
    assert diskbridge.__version__
    assert Model is diskbridge.Model
    assert DustOpacity is diskbridge.DustOpacity
    assert DustOpacity('mix_2species_60silicates_40carbons').method == 'mie'
    assert callable(read_params)
    assert units("cm") is not None
    assert units("code_length").to("au").magnitude == 1.0
    assert units("code_mass").to("solar_mass").magnitude == 1.0
    assert units("h").to("s").magnitude == 3600.0
    assert units("G") == units("gauss")
    assert Quantity(1.0, "cm").to("cm").magnitude == 1.0


def test_public_subpackage_exports_are_available():
    """Core public exports from main subpackages should remain reachable."""
    assert Field is not None
    assert ModelDustOpacity is DustOpacity
    assert Mesh is not None
    assert set_mask_from_joos_disk is not None
    assert RadialGasBackground is not None
    assert callable(apply_radial_amax)
    assert callable(apply_radial_dust_transport)
    assert callable(build_smoothed_radial_gas_background)
    assert ChemistryResult is not None
    assert callable(load_chemistry_outputs)
    assert callable(run_chemistry)
    assert RadWriter is not None
    assert RadData is not None
    assert RadModel is not None
    assert RadMolecule is not None
    assert RadImage is not None
    assert callable(read_line_fits_cube)
    assert callable(viz.phi_average)
    assert callable(viz.plot_rz)
    assert callable(viz.plot_xy)
    assert callable(viz.plot_contour)
    assert callable(viz.plot_profile)
    assert callable(viz.colorbar)
    assert callable(viz.plot_sky_map)
    assert callable(viz.plot_channel_maps)
    assert callable(viz.plot_moment_maps)
    assert callable(viz.plot_spectrum)
    assert callable(viz.log10_display_limits)


def test_add_units_is_idempotent_and_rejects_builtin_redefinition(tmp_path):
    """Custom units register once and never shadow Pint built-in units."""
    add_units()  # Idempotent on repeated calls

    bad_cfg = tmp_path / "redefine_builtin.toml"
    bad_cfg.write_text('[units.definitions]\nau = "1.5e11 m"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to redefine built-in Pint unit"):
        add_units(bad_cfg)
