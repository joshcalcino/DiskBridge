"""Tests for noise-aware segmented UV numerical and restart contracts.

Protects binary mean-intensity combination, Fortran shell averaging,
paired uncertainty metrics, split-index selection, inherited external UV
updates, per-bin temperature restoration across segments, and restart validation.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pytest

from diskbridge._config import get_config
from diskbridge._params import DEFAULT_PARAMS_FILE
from diskbridge._units import Quantity
from diskbridge.radmc3d.cache import build_mesh_cache_context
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
from diskbridge.radmc3d.uv_products import (
    default_isrf_path,
    uv_product_schema_hash,
    uv_product_specs_from_config,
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


def test_paired_mean_intensity_combines_packet_weighted_binary_payload(tmp_path: Path, radmc_io) -> None:
    frequencies = np.array([1.0e15, 2.0e15])
    first = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    second = np.array([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]])
    first_path = radmc_io.write_mean_intensity(tmp_path / "first.bout", first, frequencies=frequencies)
    second_path = radmc_io.write_mean_intensity(tmp_path / "second.bout", second, frequencies=frequencies)
    output_path = tmp_path / "mean_intensity.bout"

    metadata = combine_mean_intensity_files(
        first_path,
        second_path,
        output_path,
        first_weight=0.25,
        chunk_values=2,
    )

    np.testing.assert_allclose(_read_payload(output_path), 0.25 * first + 0.75 * second)
    assert (metadata["format"], metadata["ncells"], metadata["nwavelengths"]) == (2, 3, 2)


def test_radial_shell_mean_intensity_respects_radmc_fortran_cell_order(tmp_path: Path, radmc_io) -> None:
    frequencies = np.array([1.0e15, 2.0e15])
    payload = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
    path = radmc_io.write_mean_intensity(tmp_path / "mean_intensity.bout", payload, frequencies=frequencies)
    volumes = np.array([[[1.0, 3.0]], [[2.0, 4.0]]])

    actual_frequencies, shell_mean = radial_shell_mean_intensity(path, volumes)

    np.testing.assert_array_equal(actual_frequencies, frequencies)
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

    # Zero combined mean with nonzero difference must report infinite uncertainty.
    z1 = np.array([[[0.0, -1.0]]])
    z2 = np.array([[[0.0, 1.0]]])
    zmetrics = paired_radial_uncertainty_metrics(z1, z2, np.ones_like(z1))
    assert np.isinf(zmetrics["cell_fractional_p99"][0])
    assert np.isinf(zmetrics["cell_fractional_max"][0])

    # Unequal packet budgets scale variance by w * (1 - w).
    w = 1.0 / 11.0
    umetrics = paired_radial_uncertainty_metrics(
        np.ones((1, 1, 1)), np.full((1, 1, 1), 3.0), np.ones((1, 1, 1)), first_weight=w
    )
    expected_sigma = np.sqrt(w * (1.0 - w)) * 2.0
    expected_mean = w + (1.0 - w) * 3.0
    assert umetrics["sigma"].item() == pytest.approx(expected_sigma)
    assert umetrics["shell_fractional"].item() == pytest.approx(expected_sigma / expected_mean)


def test_noise_aware_split_returns_explicit_one_shell_join_indices() -> None:
    r_edges = np.arange(6, dtype=float) + 1.0
    reliable = np.array([False, False, True, True, True])
    stellar = np.full((3, 5), 0.001)

    r_split, info = find_noise_aware_split(
        r_edges,
        reliable,
        stellar,
        stellar_fraction_threshold=0.01,
        r_clip_min_au=1.0,
    )

    assert r_split == 4.0
    assert info["outermost_refinement_shell_idx"] == 1
    assert info["comparison_shell_idx"] == 2
    assert info["source_shell_idx"] == 3
    assert info["child_last_shell_idx"] == 2


def test_inherited_external_source_changes_only_uv_values(tmp_path: Path) -> None:
    wavelengths = np.array([0.05, 0.10, 0.20, 1.0, 1000.0])
    original = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    output_dir = tmp_path / "radmc3d_inputs"
    output_dir.mkdir()

    configured_lines = ["2", "5"]
    configured_lines.extend(f"{value:13.6e}" for value in wavelengths)
    configured_lines.extend(f"{value:13.6e}" for value in original)
    configured_content = "\n".join(configured_lines) + "\n"

    class DummyWriter:
        def _external_source_content(self, model_dir: Path) -> tuple[Path, str]:
            return output_dir / "external_source.inp", configured_content

    rad = RadModel.__new__(RadModel)
    rad.model_dir = tmp_path
    rad.writer = DummyWriter()
    rad.ensure_inherited_uv_external_source(
        np.array([0.09, 0.10, 0.20, 0.21]),
        np.array([10.0, 20.0, 30.0, 40.0]),
        uv_min=Quantity(91.2, "nm"),
        uv_max=Quantity(206.7, "nm"),
    )

    tokens = (output_dir / "external_source.inp").read_text().split()
    updated = np.asarray(tokens[2 + wavelengths.size :], dtype=float)
    np.testing.assert_array_equal(updated[[0, 3, 4]], original[[0, 3, 4]])
    assert updated[1] == pytest.approx(20.0)
    assert updated[2] == pytest.approx(30.0)

    (output_dir / "external_source.inp").write_text("different spectrum\n")
    with pytest.raises(RuntimeError, match="Remove the segment directory"):
        rad.ensure_inherited_uv_external_source(
            np.array([0.09, 0.10, 0.20, 0.21]),
            np.array([10.0, 20.0, 30.0, 40.0]),
            uv_min=Quantity(91.2, "nm"),
            uv_max=Quantity(206.7, "nm"),
        )


def _completed_segment_fixture(
    tmp_path: Path, make_spherical_model, radmc_io
) -> tuple[SegmentedRadRunner, dict, np.ndarray, list]:
    model = make_spherical_model(
        r_edges_au=np.array([1.0, 2.0, 3.0]),
        theta_edges_rad=np.array([0.0, np.pi]),
        phi_edges_rad=np.array([0.0, 2.0 * np.pi]),
        with_dust=True,
        gas_fields={"density": (1.0e-18, "g/cm^3")},
    )
    model.dust.set_distribution(
        amin=Quantity(0.1, "um"),
        amax=Quantity(10.0, "um"),
        nbin=2,
        power_index=3.5,
        grain_density=Quantity(2.7, "g/cm^3"),
        dust_to_gas_ratio=0.01,
    )

    base_dir = tmp_path / "run"
    segment_dir = base_dir / "segments" / "segment_00_full"
    temp_dir = segment_dir / "radmc3d_outputs" / "temperature"
    mono_dir = segment_dir / "radmc3d_outputs" / "mcmono"
    params_text = Path(DEFAULT_PARAMS_FILE).read_text()
    for directory in (base_dir, temp_dir, mono_dir):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "params.txt").write_text(params_text)

    wavelengths = np.array([0.0912, 0.11, 0.2067], dtype=np.float64)
    ncells = int(np.prod(model.mesh.shape))
    radmc_io.write_temperature_binary(
        temp_dir / "dust_temperature.bdat",
        ncells,
        nspec=2,
        values=np.zeros(2 * ncells),
    )
    radmc_io.write_mean_intensity(
        mono_dir / "mean_intensity.bout",
        np.zeros((wavelengths.size, ncells)),
        frequencies=np.ones(wavelengths.size),
    )

    specs = uv_product_specs_from_config(get_config().get("radmc3d", {}).get("uv_products", {}))
    mesh_context = build_mesh_cache_context(model.mesh)
    (temp_dir / "cache_context.json").write_text(
        json.dumps({"nphot": 1000, "external_source_enabled": False, **mesh_context})
    )
    (mono_dir / "cache_context.json").write_text(
        json.dumps(
            {
                "nphot": 1000,
                "external_source_enabled": False,
                "wavelengths_size": int(wavelengths.size),
                "wavelengths_sha256": hashlib.sha256(wavelengths.tobytes()).hexdigest(),
                "uv_product_schema_sha256": uv_product_schema_hash(specs),
                "uv_product_reference_isrf_hash": hashlib.sha256(
                    default_isrf_path().read_bytes()
                ).hexdigest(),
                "uv_products_enabled": True,
                "uv_product_mode": "disc_segment_only",
                **mesh_context,
            }
        )
    )

    expected = {
        "mode": "noise_aware_inherited_uv",
        "dust_temperature_transfer": "per_bin",
        "mcmono_wavelength_source": "uv",
        "segmented_final_nphot_multiplier": 1.0,
        "segmented_tol": 0.01,
        "stellar_fraction_threshold": 0.01,
        "nphot_thermal_nominal": 1000,
        "nphot_mono_nominal": 1000,
        "nphot_thermal_final": 1000,
        "nphot_mono_final": 1000,
        "uv_product_mode": "all_segments_measured",
    }
    runner = SegmentedRadRunner(model, base_dir)
    manifest = {
        **expected,
        "rt_input_fingerprints": runner._rt_input_fingerprints(),
        "segments": [
            {
                "level": 0,
                "work_dir": "/relocated/cluster/run/segments/segment_00_full",
                "r_max_au": 3.0,
                "nphot_thermal": 1000,
                "nphot_mono": 1000,
                "is_final": True,
                "terminal_reason": "maximum split level reached",
            }
        ],
    }
    (base_dir / "segments" / "segmented_rt_summary.json").write_text(json.dumps(manifest))
    return runner, expected, wavelengths, specs


def test_saved_segments_preserve_distinct_dust_bin_temperatures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_spherical_model,
    radmc_io,
) -> None:
    """Inner segments replace every species while the public mean stays mesh-shaped."""
    runner, _, _, _ = _completed_segment_fixture(tmp_path, make_spherical_model, radmc_io)
    model = runner.base_model
    outer_dir = runner.base_model_dir / "segments" / "segment_00_full"
    outer_temperatures = Quantity(np.array([[[[10.0]], [[20.0]]], [[[40.0]], [[80.0]]]]), "K")
    RadModel(model, runner.base_model_dir).writer.write_dust_temperature(
        Quantity(np.full((2,) + model.mesh.shape, 25.0), "K"),
        output_dir=runner.base_model_dir / "radmc3d_outputs",
        nspec=2,
    )
    RadModel(model, outer_dir).writer.write_dust_temperature(
        outer_temperatures,
        output_dir=outer_dir / "radmc3d_outputs" / "temperature",
        nspec=2,
    )
    child_model = model.clip_mesh(r_max=Quantity(2.0, "au"))
    child_dir = runner.base_model_dir / "segments" / "segment_01_rmax_2au"
    child_temperatures = Quantity(np.array([[[[30.0]]], [[[90.0]]]]), "K")
    RadModel(child_model, child_dir).writer.write_dust_temperature(
        child_temperatures,
        output_dir=child_dir / "radmc3d_outputs" / "temperature",
        nspec=2,
    )
    radmc_io.write_mean_intensity(
        child_dir / "radmc3d_outputs" / "mcmono" / "mean_intensity.bout",
        np.ones((1, 1)),
        frequencies=np.array([1.0e15]),
    )
    summary_path = runner.base_model_dir / "segments" / "segmented_rt_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.pop("dust_temperature_transfer")
    summary["segments"][0]["is_final"] = False
    summary["segments"].append({"level": 1, "work_dir": str(child_dir), "is_final": True})
    summary_path.write_text(json.dumps(summary))
    monkeypatch.setattr(
        "diskbridge.radmc3d.segmented.validate_uv_chemistry_config",
        lambda *args, **kwargs: SimpleNamespace(products_enabled=False),
    )
    monkeypatch.setattr(
        RadModel,
        "_postprocess_chi",
        lambda rad, *a, **kw: setattr(rad, "chi", Quantity(np.ones(rad.model.mesh.shape), "dimensionless")),
    )

    result = runner.load_segmented_rt_outputs()

    restored = RadModel(model, runner.base_model_dir)
    expected_bins = outer_temperatures.magnitude.copy()
    expected_bins[:, :1] = child_temperatures.magnitude
    np.testing.assert_array_equal(restored.dust_temperature_bins.magnitude, expected_bins)
    np.testing.assert_array_equal(
        restored.data.readDustTemp(
            fname=runner.base_model_dir / "radmc3d_outputs" / "dust_temperature.bdat"
        ).magnitude,
        expected_bins,
    )
    weights = np.array(
        [model.dust[f"bin_{i}"].mass_fraction / model.dust[f"bin_{i}"].size.to("cm").magnitude for i in range(2)]
    )
    expected_mean = np.average(expected_bins, axis=0, weights=weights)
    assert result["temperature"].shape == model.mesh.shape
    np.testing.assert_allclose(result["temperature"].magnitude, expected_mean)
    np.testing.assert_allclose(restored.dust_temperature.magnitude, expected_mean)


@pytest.mark.parametrize(
    ("mutation", "expected_ok", "reason_substring"),
    [
        ("none", True, ""),
        ("budget", False, "nphot_thermal_final"),
        ("truncated_binary", False, "Incomplete mean-intensity payload"),
        ("changed_input", False, "continuum RT input fingerprints changed"),
    ],
)
def test_completed_segmented_rt_validation(
    tmp_path: Path,
    make_spherical_model,
    radmc_io,
    mutation: str,
    expected_ok: bool,
    reason_substring: str,
) -> None:
    """Completed segmented products are reused iff budgets, binaries, and RT inputs match."""
    runner, expected, wavelengths, specs = _completed_segment_fixture(tmp_path, make_spherical_model, radmc_io)
    if mutation == "budget":
        expected["nphot_thermal_final"] = 2000
    elif mutation == "truncated_binary":
        mean_path = (
            runner.base_model_dir / "segments" / "segment_00_full" / "radmc3d_outputs" / "mcmono" / "mean_intensity.bout"
        )
        mean_path.write_bytes(mean_path.read_bytes()[:-8])
    elif mutation == "changed_input":
        inputs_dir = runner.base_model_dir / "radmc3d_inputs"
        inputs_dir.mkdir()
        physical_input = inputs_dir / "dust_density.binp"
        physical_input.write_bytes(b"original")
        summary_path = runner.base_model_dir / "segments" / "segmented_rt_summary.json"
        summary = json.loads(summary_path.read_text())
        summary["rt_input_fingerprints"] = runner._rt_input_fingerprints()
        summary_path.write_text(json.dumps(summary))
        physical_input.write_bytes(b"changed")

    compatible, reason = runner._validate_completed_segmented_rt(
        expected_summary=expected,
        wavelengths_um=wavelengths,
        product_specs=specs,
    )
    assert compatible is expected_ok
    if reason_substring:
        assert reason_substring in reason


def test_segment_uv_products_outer_policy_and_leading_band_merge() -> None:
    """Unmeasured outer segments inherit Draine-scaled products and merges keep the leading band axis."""
    runner = SegmentedRadRunner.__new__(SegmentedRadRunner)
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
