"""Tests for noise-aware segmented UV numerical and field-merge contracts.

Protects signed-int32 photon-count limits, binary mean-intensity combination,
Fortran radial-shell averaging, paired uncertainty metrics, split-index
selection, inherited external UV updates, per-bin dust temperature merging, and
leading-band UV-product merging.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.radmc3d.data import (
    combine_mean_intensity_files,
    radial_shell_mean_intensity,
)
from diskbridge.radmc3d.model import (
    RADMC_PHOTON_COUNT_MAX,
    RadModel,
    _validate_radmc_photon_count,
)
from diskbridge.radmc3d.segmented import (
    SegmentedRadRunner,
    find_noise_aware_split,
    paired_radial_uncertainty_metrics,
)


def _read_payload(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header = np.fromfile(f, dtype=np.int64, count=4)
        np.fromfile(f, dtype=np.float64, count=int(header[3]))
        return np.fromfile(f, dtype=np.float64).reshape((int(header[3]), int(header[2])))


def test_radmc_photon_count_requires_signed_int32_range() -> None:
    assert _validate_radmc_photon_count(RADMC_PHOTON_COUNT_MAX, name="nphot_mono") == RADMC_PHOTON_COUNT_MAX
    for bad in (0, RADMC_PHOTON_COUNT_MAX + 1):
        with pytest.raises(ValueError, match="between 1 and 2147483647"):
            _validate_radmc_photon_count(bad, name="nphot_mono")


def test_paired_mean_intensity_combines_and_averages_radial_shells(tmp_path: Path, radmc_io) -> None:
    """Binary combination applies packet weights and shell averaging obeys Fortran cell order."""
    frequencies = np.array([1.0e15, 2.0e15])
    first = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    second = np.array([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]])
    first_path = radmc_io.write_mean_intensity(tmp_path / "first.bout", first, frequencies=frequencies)
    second_path = radmc_io.write_mean_intensity(tmp_path / "second.bout", second, frequencies=frequencies)
    output_path = tmp_path / "mean_intensity.bout"

    metadata = combine_mean_intensity_files(
        first_path, second_path, output_path, first_weight=0.25, chunk_values=2
    )
    np.testing.assert_allclose(_read_payload(output_path), 0.25 * first + 0.75 * second)
    assert (metadata["format"], metadata["ncells"], metadata["nwavelengths"]) == (2, 3, 2)

    shell_path = radmc_io.write_mean_intensity(
        tmp_path / "shells.bout",
        np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]),
        frequencies=frequencies,
    )
    actual_freq, shell_mean = radial_shell_mean_intensity(shell_path, np.array([[[1.0, 3.0]], [[2.0, 4.0]]]))
    np.testing.assert_array_equal(actual_freq, frequencies)
    np.testing.assert_allclose(shell_mean[:, 0], [(1.0 + 9.0) / 4.0, (4.0 + 16.0) / 6.0])
    np.testing.assert_allclose(shell_mean[:, 1], [(10.0 + 90.0) / 4.0, (40.0 + 160.0) / 6.0])


def test_paired_radial_metrics_shell_p99_zero_signal_and_unequal_weights() -> None:
    first = np.ones((2, 1, 2))
    second = first.copy()
    second[0, 0, 1] = 1.2
    metrics = paired_radial_uncertainty_metrics(first, second, np.ones_like(first), tolerance=0.05)
    assert metrics["shell_fractional"][0] == pytest.approx(0.05 / 1.05)
    assert metrics["cell_fractional_p99"][0] == pytest.approx(0.1 / 1.1)
    assert metrics["failing_volume_fraction"][0] == pytest.approx(0.5)
    assert metrics["shell_fractional"][1] == 0.0

    # Zero combined mean with nonzero difference reports infinite uncertainty.
    zmetrics = paired_radial_uncertainty_metrics(
        np.array([[[0.0, -1.0]]]), np.array([[[0.0, 1.0]]]), np.ones((1, 1, 2))
    )
    assert np.isinf(zmetrics["cell_fractional_p99"][0]) and np.isinf(zmetrics["cell_fractional_max"][0])

    # Unequal packet budgets scale variance by w * (1 - w).
    w = 1.0 / 11.0
    umetrics = paired_radial_uncertainty_metrics(
        np.ones((1, 1, 1)), np.full((1, 1, 1), 3.0), np.ones((1, 1, 1)), first_weight=w
    )
    expected_sigma = np.sqrt(w * (1.0 - w)) * 2.0
    assert umetrics["sigma"].item() == pytest.approx(expected_sigma)
    assert umetrics["shell_fractional"].item() == pytest.approx(expected_sigma / (w + (1.0 - w) * 3.0))


def test_noise_aware_split_returns_explicit_one_shell_join_indices() -> None:
    r_split, info = find_noise_aware_split(
        np.arange(6, dtype=float) + 1.0,
        np.array([False, False, True, True, True]),
        np.full((3, 5), 0.001),
        stellar_fraction_threshold=0.01,
        r_clip_min_au=1.0,
    )
    assert r_split == 4.0
    assert (
        info["outermost_refinement_shell_idx"],
        info["comparison_shell_idx"],
        info["source_shell_idx"],
        info["child_last_shell_idx"],
    ) == (1, 2, 3, 2)


def test_inherited_external_source_changes_only_uv_values(tmp_path: Path) -> None:
    wavelengths = np.array([0.05, 0.10, 0.20, 1.0, 1000.0])
    original = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    output_dir = tmp_path / "radmc3d_inputs"
    output_dir.mkdir()
    lines = ["2", "5", *(f"{v:13.6e}" for v in wavelengths), *(f"{v:13.6e}" for v in original)]
    configured_content = "\n".join(lines) + "\n"

    class DummyWriter:
        def _external_source_content(self, model_dir: Path) -> tuple[Path, str]:
            return output_dir / "external_source.inp", configured_content

    rad = RadModel.__new__(RadModel)
    rad.model_dir = tmp_path
    rad.writer = DummyWriter()
    kw = dict(uv_min=Quantity(91.2, "nm"), uv_max=Quantity(206.7, "nm"))
    rad.ensure_inherited_uv_external_source(
        np.array([0.09, 0.10, 0.20, 0.21]), np.array([10.0, 20.0, 30.0, 40.0]), **kw
    )

    tokens = (output_dir / "external_source.inp").read_text().split()
    updated = np.asarray(tokens[2 + wavelengths.size :], dtype=float)
    np.testing.assert_array_equal(updated[[0, 3, 4]], original[[0, 3, 4]])
    assert updated[1] == pytest.approx(20.0) and updated[2] == pytest.approx(30.0)

    (output_dir / "external_source.inp").write_text("different spectrum\n")
    with pytest.raises(RuntimeError, match="Remove the segment directory"):
        rad.ensure_inherited_uv_external_source(
            np.array([0.09, 0.10, 0.20, 0.21]), np.array([10.0, 20.0, 30.0, 40.0]), **kw
        )


def test_segment_merges_per_bin_temperatures_and_uv_products(make_spherical_model) -> None:
    """Segment merges preserve leading species/band axes and surface-area-weighted dust T."""
    runner = SegmentedRadRunner.__new__(SegmentedRadRunner)

    # Per-bin dust temperature merge and RadModel area-weighted mean.
    model = make_spherical_model(
        r_edges_au=np.array([1.0, 2.0, 3.0]),
        theta_edges_rad=np.array([0.0, np.pi]),
        phi_edges_rad=np.array([0.0, 2.0 * np.pi]),
        with_dust=True,
        gas_fields={"density": (1.0e-18, "g/cm^3")},
    )
    model.dust.set_distribution(
        amin=Quantity(0.1, "um"), amax=Quantity(10.0, "um"), nbin=2,
        power_index=3.5, grain_density=Quantity(2.7, "g/cm^3"), dust_to_gas_ratio=0.01,
    )
    outer_t = Quantity(np.array([[[[10.0]], [[20.0]]], [[[40.0]], [[80.0]]]]), "K")
    inner_t = Quantity(np.array([[[[30.0]]], [[[90.0]]]]), "K")
    merged_t = runner._merge_field(
        outer_t, inner_t, SimpleNamespace(axis_slices={"r": slice(0, 1)}), ("r", "theta", "phi")
    )
    expected_bins = outer_t.magnitude.copy()
    expected_bins[:, :1] = inner_t.magnitude
    np.testing.assert_array_equal(merged_t.magnitude, expected_bins)

    rad_t = RadModel(model)
    rad_t.set_dust_temperatures(merged_t)
    weights = np.array(
        [model.dust[f"bin_{i}"].mass_fraction / model.dust[f"bin_{i}"].size.to("cm").magnitude for i in range(2)]
    )
    np.testing.assert_allclose(rad_t.dust_temperature.magnitude, np.average(expected_bins, axis=0, weights=weights))

    # Unmeasured outer segments inherit Draine-scaled products and merges keep the leading band axis.
    rad = RadModel.__new__(RadModel)
    chi = Quantity(np.full((3, 2, 2), 4.0), "dimensionless")
    rad.uv_products = {"chi_broad": chi}
    rad.chi = chi
    rad.model = SimpleNamespace(gas={})

    products = runner._segment_uv_product_fields(rad, measured=False)
    for name in ("chi_broad", "G_CO_diss", "G_H2_diss", "G_C_ion", "G_CO_pdes"):
        np.testing.assert_allclose(products[name].to("dimensionless").magnitude, 4.0)
    bands = products["F_CO_pdes_photon_bands"].to("1/(cm^2 s)").magnitude
    assert bands.shape[1:] == (3, 2, 2)
    np.testing.assert_allclose(np.sum(bands, axis=0), products["F_CO_pdes_photon"].magnitude)

    rad.uv_products = products
    merged = {
        name: Quantity(np.zeros((bands.shape[0], 5, 2, 2) if name == "F_CO_pdes_photon_bands" else (5, 2, 2)), str(q.units))
        for name, q in products.items()
    }
    out, measured_mask, seg_id = runner._merge_segment_uv_products(
        merged_uv_products=merged,
        uv_product_measured_mask=np.zeros((5, 2, 2), dtype=bool),
        segment_id=np.zeros((5, 2, 2), dtype=np.int32),
        rad=rad,
        indexer=SimpleNamespace(axis_slices={"r": slice(1, 4)}),
        axis_order=("r", "theta", "phi"),
        segment_level=4,
        measured=True,
    )
    merged_bands = out["F_CO_pdes_photon_bands"].magnitude
    assert merged_bands.shape == (bands.shape[0], 5, 2, 2)
    np.testing.assert_allclose(merged_bands[:, 1:4], bands)
    np.testing.assert_allclose(merged_bands[:, [0, 4]], 0.0)
    np.testing.assert_array_equal(measured_mask[1:4], True)
    np.testing.assert_array_equal(measured_mask[[0, 4]], False)
    np.testing.assert_array_equal(seg_id[1:4], 4)
    np.testing.assert_array_equal(seg_id[[0, 4]], 0)
