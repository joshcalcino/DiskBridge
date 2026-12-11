"""Regression checks for noise-aware segmented UV numerical contracts."""

from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge._params import DEFAULT_PARAMS_FILE
from diskbridge.model.core import Model, SubModel
from diskbridge.model.dust import Dust
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.model.profiles import (
    find_noise_aware_split,
    paired_radial_uncertainty_metrics,
)
from diskbridge.radmc3d.data import (
    combine_mean_intensity_files,
    radial_shell_mean_intensity,
)
from diskbridge.radmc3d.cache import build_mesh_cache_context
from diskbridge._config import get_config
from diskbridge.radmc3d.model import (
    RADMC_PHOTON_COUNT_MAX,
    RadModel,
    _validate_radmc_photon_count,
)
from diskbridge.radmc3d.segmented import (
    PairedScoutResult,
    SegmentedRadRunner,
    _calibrate_inherited_spectrum,
    _clip_parent_temperature_to_child,
)
from diskbridge.radmc3d.uv_products import (
    UV_PRODUCT_MERGED_FIELD_NAMES,
    default_isrf_path,
    uv_product_schema_hash,
    uv_product_specs_from_config,
)


def test_radmc_photon_count_requires_signed_int32_range() -> None:
    assert (
        _validate_radmc_photon_count(
            RADMC_PHOTON_COUNT_MAX,
            name="nphot_mono",
        )
        == RADMC_PHOTON_COUNT_MAX
    )
    with pytest.raises(ValueError, match="between 1 and 2147483647"):
        _validate_radmc_photon_count(0, name="nphot_mono")
    with pytest.raises(ValueError, match="between 1 and 2147483647"):
        _validate_radmc_photon_count(
            RADMC_PHOTON_COUNT_MAX + 1,
            name="nphot_mono",
        )


def _write_mean_intensity(
    path: Path,
    values: np.ndarray,
    *,
    frequencies: np.ndarray,
) -> None:
    values = np.asarray(values, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.asarray([2, 8, values.shape[1], values.shape[0]], dtype=np.int64).tofile(f)
        np.asarray(frequencies, dtype=np.float64).tofile(f)
        values.tofile(f)


def _read_payload(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header = np.fromfile(f, dtype=np.int64, count=4)
        np.fromfile(f, dtype=np.float64, count=int(header[3]))
        return np.fromfile(f, dtype=np.float64).reshape((int(header[3]), int(header[2])))


def test_paired_mean_intensity_combines_packet_weighted_binary_payload(tmp_path: Path) -> None:
    frequencies = np.array([1.0e15, 2.0e15])
    first = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    second = np.array([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]])
    first_path = tmp_path / "first.bout"
    second_path = tmp_path / "second.bout"
    output_path = tmp_path / "mean_intensity.bout"
    _write_mean_intensity(first_path, first, frequencies=frequencies)
    _write_mean_intensity(second_path, second, frequencies=frequencies)

    metadata = combine_mean_intensity_files(
        first_path,
        second_path,
        output_path,
        first_weight=0.25,
        chunk_values=2,
    )

    np.testing.assert_allclose(_read_payload(output_path), 0.25 * first + 0.75 * second)
    assert metadata["format"] == 2
    assert metadata["ncells"] == 3
    assert metadata["nwavelengths"] == 2


def test_radial_shell_mean_intensity_respects_radmc_fortran_cell_order(tmp_path: Path) -> None:
    frequencies = np.array([1.0e15, 2.0e15])
    payload = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 20.0, 30.0, 40.0],
        ]
    )
    path = tmp_path / "mean_intensity.bout"
    _write_mean_intensity(path, payload, frequencies=frequencies)
    volumes = np.array([[[1.0, 3.0]], [[2.0, 4.0]]])

    actual_frequencies, shell_mean = radial_shell_mean_intensity(path, volumes)

    np.testing.assert_array_equal(actual_frequencies, frequencies)
    np.testing.assert_allclose(shell_mean[:, 0], [(1.0 + 9.0) / 4.0, (4.0 + 16.0) / 6.0])
    np.testing.assert_allclose(shell_mean[:, 1], [(10.0 + 90.0) / 4.0, (40.0 + 160.0) / 6.0])


def test_paired_radial_metrics_separate_shell_mean_and_cell_p99_noise() -> None:
    first = np.ones((2, 1, 2))
    second = first.copy()
    second[0, 0, 1] = 1.2
    volumes = np.ones_like(first)

    metrics = paired_radial_uncertainty_metrics(
        first,
        second,
        volumes,
        tolerance=0.05,
    )

    assert metrics["shell_fractional"][0] == pytest.approx(0.05 / 1.05)
    assert metrics["cell_fractional_p99"][0] == pytest.approx(0.1 / 1.1)
    assert metrics["failing_volume_fraction"][0] == pytest.approx(0.5)
    assert metrics["shell_fractional"][1] == 0.0


def test_paired_radial_metrics_keep_infinite_zero_signal_uncertainty() -> None:
    first = np.zeros((1, 1, 2))
    second = np.zeros_like(first)
    first[0, 0, 1] = -1.0
    second[0, 0, 1] = 1.0

    metrics = paired_radial_uncertainty_metrics(first, second, np.ones_like(first))

    assert np.isinf(metrics["cell_fractional_p99"][0])
    assert np.isinf(metrics["cell_fractional_max"][0])


def test_paired_radial_metrics_scale_unequal_packet_budgets() -> None:
    first = np.ones((1, 1, 1))
    second = np.full_like(first, 3.0)
    first_weight = 1.0 / 11.0

    metrics = paired_radial_uncertainty_metrics(
        first,
        second,
        np.ones_like(first),
        first_weight=first_weight,
    )

    expected_sigma = np.sqrt(first_weight * (1.0 - first_weight)) * 2.0
    expected_mean = first_weight + (1.0 - first_weight) * 3.0
    assert metrics["sigma"].item() == pytest.approx(expected_sigma)
    assert metrics["shell_fractional"].item() == pytest.approx(
        expected_sigma / expected_mean
    )


def test_full_nphot_retry_combines_scout_with_distinct_seed(
    tmp_path: Path,
) -> None:
    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.array([1.0, 2.0]), "au")),
        theta=Axis(edges=Quantity(np.array([0.0, np.pi]), "radian")),
        phi=Axis(edges=Quantity(np.array([0.0, 2.0 * np.pi]), "radian")),
    )
    model.coord_system = "spherical"
    runner = SegmentedRadRunner(model, tmp_path / "run")
    frequencies = np.array([1.0e15, 2.0e15])
    outputs_dir = tmp_path / "segment" / "radmc3d_outputs"
    canonical_dir = outputs_dir / "mcmono"
    _write_mean_intensity(
        canonical_dir / "mean_intensity.bout",
        np.ones((2, 1)),
        frequencies=frequencies,
    )
    (canonical_dir / "paired_scout.json").write_text("{}\n")

    class DummyRad:
        def __init__(self) -> None:
            self.model = model
            self.outputs_dir = outputs_dir
            self.uv_products = {
                "chi_broad": Quantity(np.ones((1, 1, 1)), "dimensionless")
            }
            self.calls: list[dict[str, object]] = []

        def compute_mcmono(self, **kwargs) -> None:
            self.calls.append(dict(kwargs))
            output_dir = Path(kwargs["output_dir"])
            _write_mean_intensity(
                output_dir / "mean_intensity.bout",
                np.full((2, 1), 3.0),
                frequencies=frequencies,
            )
            (output_dir / "mcmono_wavelength_micron.inp").write_text("2\n")
            (output_dir / "cache_context.json").write_text('{"nphot": 100}\n')
            (output_dir / "params.txt").write_text("nphot_mono = 100\n")
            self.uv_products = {
                "chi_broad": Quantity(np.full((1, 1, 1), 3.0), "dimensionless")
            }

        def _postprocess_chi(self, *args, **kwargs) -> None:
            combined = (10.0 * 1.0 + 100.0 * 3.0) / 110.0
            self.uv_products = {
                "chi_broad": Quantity(
                    np.full((1, 1, 1), combined), "dimensionless"
                )
            }

    rad = DummyRad()
    scout = PairedScoutResult(
        metadata={"seeds": [104729, 104730], "nphot_total": 10},
        products={},
        wavelength_metrics={},
        reliable_shells=np.array([False]),
        estimator_dirs=(),
    )

    combined = runner._run_full_nphot_retry(
        rad,
        scout=scout,
        nphot=100,
        wavelengths_um=np.array([0.1, 0.2]),
        uv_min=Quantity(91.2, "nm"),
        uv_max=Quantity(206.7, "nm"),
        noise_tolerance=1.0,
        level=0,
        force=False,
    )

    assert len(rad.calls) == 1
    assert rad.calls[0]["nphot"] == 100
    assert rad.calls[0]["iseed"] not in scout.metadata["seeds"]
    np.testing.assert_allclose(
        _read_payload(canonical_dir / "mean_intensity.bout"),
        (10.0 * 1.0 + 100.0 * 3.0) / 110.0,
    )
    assert combined.metadata["nphot_estimators"] == [10, 100]
    assert combined.metadata["nphot_total"] == 110
    assert (canonical_dir / "paired_scout_initial.json").is_file()
    assert (canonical_dir / "full_nphot_retry.json").is_file()
    assert json.loads((canonical_dir / "cache_context.json").read_text())["nphot"] == 100


def test_inherited_spectrum_calibration_matches_parent_shell() -> None:
    provisional = np.array([2.0, 4.0, 8.0])
    parent = np.array([3.0, 6.0, 12.0])
    child = np.array([2.4, 4.8, 9.6])

    correction, corrected = _calibrate_inherited_spectrum(
        provisional,
        parent,
        child,
    )

    np.testing.assert_allclose(correction, 1.25)
    np.testing.assert_allclose(corrected, provisional * 1.25)


def test_inherited_spectrum_calibration_rejects_unsampled_child() -> None:
    with pytest.raises(ValueError, match="Child comparison spectrum"):
        _calibrate_inherited_spectrum(
            np.ones(2),
            np.ones(2),
            np.array([1.0, 0.0]),
        )


def test_boundary_calibration_clips_parent_temperature_to_child_prefix() -> None:
    def spherical_model(r_edges: np.ndarray) -> Model:
        model = Model()
        model.mesh = Mesh.spherical(
            r=Axis(edges=Quantity(r_edges, "au")),
            theta=Axis(edges=Quantity(np.array([0.0, np.pi]), "radian")),
            phi=Axis(edges=Quantity(np.array([0.0, 2.0 * np.pi]), "radian")),
        )
        model.coord_system = "spherical"
        return model

    parent = spherical_model(np.array([1.0, 2.0, 3.0, 4.0]))
    child = spherical_model(np.array([1.0, 2.0, 3.0]))
    temperature = Quantity(
        np.array([[[[10.0]], [[20.0]], [[30.0]]], [[[40.0]], [[50.0]], [[60.0]]]]),
        "K",
    )

    clipped = _clip_parent_temperature_to_child(temperature, parent, child)

    np.testing.assert_array_equal(
        clipped.magnitude[:, :, 0, 0], [[10.0, 20.0], [40.0, 50.0]]
    )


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


def test_segment_setup_does_not_overwrite_existing_external_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = tmp_path / "segment"
    inputs_dir = work_dir / "radmc3d_inputs"
    inputs_dir.mkdir(parents=True)
    source_path = inputs_dir / "external_source.inp"
    source_path.write_text("stale spectrum\n")

    class DummyWriter:
        def write_all_input_files(self, output_dir: Path) -> None:
            assert Path(output_dir) == work_dir

    class DummyRadModel:
        def __init__(self, model, model_dir: Path):
            self.params = type("Params", (), {"external_uv": True})()
            self.inputs_dir = inputs_dir
            self.writer = DummyWriter()

    monkeypatch.setattr("diskbridge.radmc3d.model.RadModel", DummyRadModel)
    monkeypatch.setattr(
        "diskbridge.radmc3d.utils.link_dust_opacities",
        lambda source, target: None,
    )

    runner = SegmentedRadRunner(base_model=object(), base_model_dir=tmp_path / "base")
    runner._setup_segment(object(), work_dir, tmp_path / "opacities")

    assert source_path.read_text() == "stale spectrum\n"


def _write_temperature_binary(path: Path, *, ncells: int, nspec: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.asarray([1, 8, ncells, nspec], dtype=np.int64).tofile(handle)
        np.zeros(ncells * nspec, dtype=np.float64).tofile(handle)


def _completed_segment_fixture(tmp_path: Path) -> tuple[SegmentedRadRunner, dict, np.ndarray, list]:
    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.array([1.0, 2.0, 3.0]), "au")),
        theta=Axis(edges=Quantity(np.array([0.0, np.pi]), "radian")),
        phi=Axis(edges=Quantity(np.array([0.0, 2.0 * np.pi]), "radian")),
    )
    model.coord_system = "spherical"
    model.gas = SubModel(model)
    model.gas_register(
        "density",
        Field(
            "density",
            Quantity(np.full(model.mesh.shape, 1.0e-18), "g/cm^3"),
            model.mesh.axis_names(),
        ),
    )
    model.dust = Dust(model)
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
    base_dir.mkdir(parents=True)
    params_text = Path(DEFAULT_PARAMS_FILE).read_text()
    (base_dir / "params.txt").write_text(params_text)
    temp_dir.mkdir(parents=True)
    mono_dir.mkdir(parents=True)
    (temp_dir / "params.txt").write_text(params_text)
    (mono_dir / "params.txt").write_text(params_text)

    wavelengths = np.array([0.0912, 0.11, 0.2067], dtype=np.float64)
    ncells = int(np.prod(model.mesh.shape))
    _write_temperature_binary(
        temp_dir / "dust_temperature.bdat",
        ncells=ncells,
        nspec=2,
    )
    _write_mean_intensity(
        mono_dir / "mean_intensity.bout",
        np.zeros((wavelengths.size, ncells)),
        frequencies=np.ones(wavelengths.size),
    )

    specs = uv_product_specs_from_config(
        get_config().get("radmc3d", {}).get("uv_products", {})
    )
    mesh_context = build_mesh_cache_context(model.mesh)
    temperature_context = {
        "nphot": 1000,
        "external_source_enabled": False,
        **mesh_context,
    }
    mono_context = {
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
    (temp_dir / "cache_context.json").write_text(json.dumps(temperature_context))
    (mono_dir / "cache_context.json").write_text(json.dumps(mono_context))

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
    manifest = {
        **expected,
        "rt_input_fingerprints": SegmentedRadRunner(model, base_dir)._rt_input_fingerprints(),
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
    summary_path = base_dir / "segments" / "segmented_rt_summary.json"
    summary_path.write_text(json.dumps(manifest))
    return SegmentedRadRunner(model, base_dir), expected, wavelengths, specs


def test_saved_segments_preserve_distinct_dust_bin_temperatures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inner segments replace every species while the public mean stays mesh-shaped."""
    runner, _, _, _ = _completed_segment_fixture(tmp_path)
    model = runner.base_model
    outer_dir = runner.base_model_dir / "segments" / "segment_00_full"
    outer_temperatures = Quantity(
        np.array([[[[10.0]], [[20.0]]], [[[40.0]], [[80.0]]]]), "K"
    )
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
    _write_mean_intensity(
        child_dir / "radmc3d_outputs" / "mcmono" / "mean_intensity.bout",
        np.ones((1, 1)),
        frequencies=np.array([1.0e15]),
    )
    summary_path = runner.base_model_dir / "segments" / "segmented_rt_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.pop("dust_temperature_transfer")
    summary["segments"][0]["is_final"] = False
    summary["segments"].append(
        {"level": 1, "work_dir": str(child_dir), "is_final": True}
    )
    summary_path.write_text(json.dumps(summary))
    monkeypatch.setattr(
        "diskbridge.radmc3d.segmented.validate_uv_chemistry_config",
        lambda *args, **kwargs: SimpleNamespace(products_enabled=False),
    )

    def postprocess_chi(rad, *args, **kwargs):
        rad.chi = Quantity(np.ones(rad.model.mesh.shape), "dimensionless")

    monkeypatch.setattr(RadModel, "_postprocess_chi", postprocess_chi)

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
        [
            model.dust[f"bin_{i}"].mass_fraction
            / model.dust[f"bin_{i}"].size.to("cm").magnitude
            for i in range(2)
        ]
    )
    expected_mean = np.average(expected_bins, axis=0, weights=weights)
    assert result["temperature"].shape == model.mesh.shape
    np.testing.assert_allclose(result["temperature"].magnitude, expected_mean)
    np.testing.assert_allclose(restored.dust_temperature.magnitude, expected_mean)


def test_completed_terminal_products_are_accepted_before_scout_budget(tmp_path: Path) -> None:
    runner, expected, wavelengths, specs = _completed_segment_fixture(tmp_path)

    compatible, reason = runner._validate_completed_segmented_rt(
        expected_summary=expected,
        wavelengths_um=wavelengths,
        product_specs=specs,
    )

    assert compatible, reason


@pytest.mark.parametrize("saved_transfer", [None, "species_zero"])
def test_completed_terminal_products_reject_old_dust_temperature_transfer(
    tmp_path: Path,
    saved_transfer: str | None,
) -> None:
    runner, expected, wavelengths, specs = _completed_segment_fixture(tmp_path)
    summary_path = runner.base_model_dir / "segments" / "segmented_rt_summary.json"
    summary = json.loads(summary_path.read_text())
    if saved_transfer is None:
        summary.pop("dust_temperature_transfer")
    else:
        summary["dust_temperature_transfer"] = saved_transfer
    summary_path.write_text(json.dumps(summary))

    compatible, reason = runner._validate_completed_segmented_rt(
        expected_summary=expected,
        wavelengths_um=wavelengths,
        product_specs=specs,
    )

    assert not compatible
    assert "dust_temperature_transfer" in reason


def test_completed_terminal_products_reject_changed_final_budget(tmp_path: Path) -> None:
    runner, expected, wavelengths, specs = _completed_segment_fixture(tmp_path)
    expected["nphot_thermal_final"] = 2000

    compatible, reason = runner._validate_completed_segmented_rt(
        expected_summary=expected,
        wavelengths_um=wavelengths,
        product_specs=specs,
    )

    assert not compatible
    assert "nphot_thermal_final" in reason


def test_completed_terminal_products_reject_truncated_binary(tmp_path: Path) -> None:
    runner, expected, wavelengths, specs = _completed_segment_fixture(tmp_path)
    mean_path = (
        runner.base_model_dir
        / "segments"
        / "segment_00_full"
        / "radmc3d_outputs"
        / "mcmono"
        / "mean_intensity.bout"
    )
    mean_path.write_bytes(mean_path.read_bytes()[:-8])

    compatible, reason = runner._validate_completed_segmented_rt(
        expected_summary=expected,
        wavelengths_um=wavelengths,
        product_specs=specs,
    )

    assert not compatible
    assert "Incomplete mean-intensity payload" in reason


@pytest.mark.parametrize('changed_input', ['dust_density.binp', 'dustkapscatmat_mixed0.inp'])
def test_completed_terminal_products_reject_changed_physical_input(tmp_path: Path, changed_input: str) -> None:
    runner, expected, wavelengths, specs = _completed_segment_fixture(tmp_path)
    inputs_dir = runner.base_model_dir / "radmc3d_inputs"
    inputs_dir.mkdir()
    physical_input = inputs_dir / changed_input
    physical_input.write_bytes(b"original physical input")
    if changed_input.startswith('dustkapscatmat_'):
        (inputs_dir / 'dustopac.inp').write_text('2\n1\n10\n0\nmixed0\n')
    summary_path = runner.base_model_dir / "segments" / "segmented_rt_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["rt_input_fingerprints"] = runner._rt_input_fingerprints()
    summary_path.write_text(json.dumps(summary))
    physical_input.write_bytes(b"changed physical input")

    compatible, reason = runner._validate_completed_segmented_rt(
        expected_summary=expected,
        wavelengths_um=wavelengths,
        product_specs=specs,
    )

    assert not compatible
    assert reason == "continuum RT input fingerprints changed"


def test_completed_terminal_products_reject_changed_opacity_configuration(tmp_path: Path) -> None:
    """Changing grain shape invalidates reuse even when existing tables are untouched."""
    runner, expected, wavelengths, specs = _completed_segment_fixture(tmp_path)
    dust_bin = runner.base_model.dust.bins['bin_0']
    dust_bin.opacity = replace(dust_bin.opacity, method='dhs', fmax=.8)

    compatible, reason = runner._validate_completed_segmented_rt(
        expected_summary=expected,
        wavelengths_um=wavelengths,
        product_specs=specs,
    )

    assert not compatible
    assert reason == "continuum RT input fingerprints changed"


def test_force_is_the_only_way_to_bypass_completed_product_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import diskbridge

    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.array([1.0, 2.0]), "au")),
        theta=Axis(edges=Quantity(np.array([0.0, np.pi]), "radian")),
        phi=Axis(edges=Quantity(np.array([0.0, 2.0 * np.pi]), "radian")),
    )
    model.coord_system = "spherical"
    monkeypatch.setattr(
        diskbridge,
        "params",
        SimpleNamespace(
            segmented_tol=0.01,
            segmented_r_clip_min=Quantity(1.0, "au"),
            segmented_stop_factor=0.9,
            segmented_nphot_ratio=0.1,
            segmented_final_nphot_multiplier=1.0,
            segmented_max_splits=1,
            nphot_thermal=100,
            nphot_mono=100,
            uv_n_wavelengths=5,
        ),
    )
    runner = SegmentedRadRunner(model, tmp_path)
    monkeypatch.setattr(
        runner,
        "_validate_completed_segmented_rt",
        lambda **kwargs: (True, "compatible"),
    )
    monkeypatch.setattr(
        runner,
        "load_segmented_rt_outputs",
        lambda **kwargs: {"loaded_existing": True},
    )

    assert runner.run_segmented_rt(force=False) == {"loaded_existing": True}

    monkeypatch.setattr(
        "diskbridge.radmc3d.writer.RadWriter.write_dustopac",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "diskbridge.radmc3d.writer.RadWriter.compute_and_write_dust_opacities",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("recompute entered")),
    )
    monkeypatch.setattr(
        runner,
        "_validate_completed_segmented_rt",
        lambda **kwargs: (False, "incompatible"),
    )
    with pytest.raises(RuntimeError, match="recompute entered"):
        runner.run_segmented_rt(force=False)

    called = False

    def fail_if_validated(**kwargs):
        nonlocal called
        called = True
        return True, "compatible"

    monkeypatch.setattr(runner, "_validate_completed_segmented_rt", fail_if_validated)
    with pytest.raises(RuntimeError, match="recompute entered"):
        runner.run_segmented_rt(force=True)
    assert not called


def test_full_nphot_retry_option_is_part_of_restart_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import diskbridge

    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.array([1.0, 2.0]), "au")),
        theta=Axis(edges=Quantity(np.array([0.0, np.pi]), "radian")),
        phi=Axis(edges=Quantity(np.array([0.0, 2.0 * np.pi]), "radian")),
    )
    model.coord_system = "spherical"
    monkeypatch.setattr(
        diskbridge,
        "params",
        SimpleNamespace(
            segmented_tol=0.01,
            segmented_r_clip_min=Quantity(1.0, "au"),
            segmented_stop_factor=0.9,
            segmented_nphot_ratio=0.1,
            segmented_final_nphot_multiplier=1.0,
            segmented_full_nphot_retry=False,
            segmented_max_splits=1,
            nphot_thermal=100,
            nphot_mono=100,
            uv_n_wavelengths=5,
        ),
    )
    runner = SegmentedRadRunner(model, tmp_path)
    captured: dict[str, object] = {}

    def accept_completed(**kwargs):
        captured.update(kwargs["expected_summary"])
        return True, "compatible"

    monkeypatch.setattr(runner, "_validate_completed_segmented_rt", accept_completed)
    monkeypatch.setattr(
        runner,
        "load_segmented_rt_outputs",
        lambda **kwargs: {"loaded_existing": True},
    )

    runner.run_segmented_rt(segmented_full_nphot_retry=True)

    assert captured["segmented_full_nphot_retry"] is True
    assert captured["dust_temperature_transfer"] == "per_bin"


def test_segment_uv_products_assign_draine_equivalent_outer_policy() -> None:
    rad = RadModel.__new__(RadModel)
    chi = Quantity(np.full((2, 1, 1), 4.0), "dimensionless")
    rad.uv_products = {"chi_broad": chi}
    rad.chi = chi
    rad.model = type("DummyModel", (), {"gas": {}})()

    runner = SegmentedRadRunner.__new__(SegmentedRadRunner)
    products = SegmentedRadRunner._segment_uv_product_fields(runner, rad, measured=False)

    for name in ["chi_broad", "G_CO_diss", "G_H2_diss", "G_C_ion", "G_CO_pdes"]:
        np.testing.assert_allclose(
            products[name].to("dimensionless").magnitude,
            chi.magnitude,
        )
    assert products["F_CO_pdes_photon"].to("1/(cm^2 s)").magnitude.shape == chi.magnitude.shape
    bands = products["F_CO_pdes_photon_bands"].to("1/(cm^2 s)").magnitude
    assert bands.shape[1:] == chi.magnitude.shape
    np.testing.assert_allclose(np.sum(bands, axis=0), products["F_CO_pdes_photon"].magnitude)


def test_measured_segment_requires_all_uv_products() -> None:
    rad = RadModel.__new__(RadModel)
    chi = Quantity(np.ones((1, 1, 1)), "dimensionless")
    rad.uv_products = {"chi_broad": chi}
    rad.chi = chi
    rad.model = type("DummyModel", (), {"gas": {}})()

    runner = SegmentedRadRunner.__new__(SegmentedRadRunner)
    with pytest.raises(RuntimeError, match="Measured UV-product segment is missing"):
        SegmentedRadRunner._segment_uv_product_fields(runner, rad, measured=True)

    rad.uv_products = {
        name: (
            Quantity(np.ones((1, 1, 1)), "1/(cm^2 s)")
            if name in {"F_CO_pdes_photon", "F_CO_pdes_photon_bands"}
            else chi
        )
        for name in UV_PRODUCT_MERGED_FIELD_NAMES
    }
    products = SegmentedRadRunner._segment_uv_product_fields(runner, rad, measured=True)
    assert set(products) == set(UV_PRODUCT_MERGED_FIELD_NAMES)


def test_segmented_uv_merge_preserves_leading_band_axis() -> None:
    rad = RadModel.__new__(RadModel)
    rad.chi = Quantity(np.full((3, 2, 2), 2.0), "dimensionless")
    rad.model = type("DummyModel", (), {"gas": {}})()
    rad.uv_products = {}
    for name in UV_PRODUCT_MERGED_FIELD_NAMES:
        if name == "F_CO_pdes_photon_bands":
            rad.uv_products[name] = Quantity(np.full((3, 3, 2, 2), 2.0), "1/(cm^2 s)")
        elif name == "F_CO_pdes_photon":
            rad.uv_products[name] = Quantity(np.full((3, 2, 2), 2.0), "1/(cm^2 s)")
        else:
            rad.uv_products[name] = Quantity(np.full((3, 2, 2), 2.0), "dimensionless")

    merged_uv_products = {}
    for name in UV_PRODUCT_MERGED_FIELD_NAMES:
        if name == "F_CO_pdes_photon_bands":
            merged_uv_products[name] = Quantity(np.zeros((3, 5, 2, 2)), "1/(cm^2 s)")
        elif name == "F_CO_pdes_photon":
            merged_uv_products[name] = Quantity(np.zeros((5, 2, 2)), "1/(cm^2 s)")
        else:
            merged_uv_products[name] = Quantity(np.zeros((5, 2, 2)), "dimensionless")

    runner = SegmentedRadRunner.__new__(SegmentedRadRunner)
    indexer = SimpleNamespace(axis_slices={"r": slice(1, 4)})
    products, measured_mask, segment_id = runner._merge_segment_uv_products(
        merged_uv_products=merged_uv_products,
        uv_product_measured_mask=np.zeros((5, 2, 2), dtype=bool),
        segment_id=np.zeros((5, 2, 2), dtype=np.int32),
        rad=rad,
        indexer=indexer,
        axis_order=("r", "theta", "phi"),
        segment_level=4,
        measured=True,
    )

    bands = products["F_CO_pdes_photon_bands"].magnitude
    assert bands.shape == (3, 5, 2, 2)
    np.testing.assert_allclose(bands[:, 1:4, :, :], 2.0)
    np.testing.assert_allclose(bands[:, [0, 4], :, :], 0.0)
    np.testing.assert_array_equal(measured_mask[1:4, :, :], True)
    np.testing.assert_array_equal(measured_mask[[0, 4], :, :], False)
    np.testing.assert_array_equal(segment_id[1:4, :, :], 4)
    np.testing.assert_array_equal(segment_id[[0, 4], :, :], 0)


def test_segmented_uv_registration_skips_non_mesh_shaped_products() -> None:
    class FakeModel:
        mesh = SimpleNamespace(shape=(5, 2, 2))

        def __init__(self):
            self.gas = {}

        def gas_register(self, name, field):
            self.gas[name] = field

    model = FakeModel()
    runner = SegmentedRadRunner.__new__(SegmentedRadRunner)
    runner.base_model = model

    products = {
        "chi_broad": Quantity(np.ones((5, 2, 2)), "dimensionless"),
        "F_CO_pdes_photon_bands": Quantity(np.ones((3, 5, 2, 2)), "1/(cm^2 s)"),
    }
    runner._register_mesh_shaped_uv_products(products, ("r", "theta", "phi"))

    assert set(model.gas) == {"chi_broad"}
    assert model.gas["chi_broad"].axis_order == ("r", "theta", "phi")
