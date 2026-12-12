"""Tests for saved-chemistry loading, cache-context hashing, and OPR preservation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge import Quantity
from diskbridge.chemistry import load_chemistry_outputs, run_chemistry
from diskbridge.chemistry.models.gow17.cache import _gow17_cache_context
from diskbridge.chemistry.types import ChemistryResult
from diskbridge.model.field import Field
from diskbridge.radmc3d.cache import write_cache_context
from diskbridge.radmc3d.model import RadModel


def _touch_inputs(root: Path, *species: str) -> Path:
    inputs = root / "radmc3d_inputs"
    inputs.mkdir(parents=True)
    for name in species:
        (inputs / f"numberdens_{name}.binp").touch()
    (inputs / "gas_temperature.binp").touch()
    return inputs


def _cache_rad_model(tmp_path: Path, make_spherical_model) -> RadModel:
    model = make_spherical_model(
        r_edges_au=np.array([1.0, 2.0]),
        theta_edges_rad=np.array([0.2, 2.9]),
        phi_edges_rad=np.array([0.0, 2.0 * np.pi]),
        with_dust=True,
        gas_fields={"density": (1.0, "g/cm^3"), "microturbulence": (1.0, "km/s")},
    )
    model.dust.set_distribution(
        amin=Quantity(0.01, "micron"), amax=Quantity(1.0, "micron"), nbin=2, mode="proportional"
    )
    rad = RadModel(model, model_dir=tmp_path)
    rad.set_dust_temperatures(Quantity(np.array([20.0, 40.0]).reshape((2,) + model.mesh.shape), "K"))
    return rad


def test_load_saved_outputs_selects_exact_species_and_requires_all(tmp_path: Path):
    _touch_inputs(tmp_path, "co", "hco+", "p-h2")
    loaded: list[str] = []
    fields = {"co": np.array([1.0, 4.0]), "hco+": np.array([0.1, 0.2]), "p-h2": np.array([3.0, 6.0])}

    rad = SimpleNamespace(
        data=SimpleNamespace(
            readGasDens=lambda *, fname, ispec: (loaded.append(ispec), Quantity(fields[ispec], "cm^-3"))[1],
            readGasTemp=lambda *, fname: Quantity(np.full((2,), 25.0), "K"),
        ),
        gas_temperature=None,
        ensure_nH=lambda: Quantity(np.array([10.0, 20.0]), "cm^-3"),
    )
    rad.read_gas_temperature = lambda path: (
        setattr(rad, "gas_temperature", rad.data.readGasTemp(fname=path)) or rad.gas_temperature
    )

    result = load_chemistry_outputs(rad, tmp_path, species=["co", "p-h2", "co"])
    assert loaded == ["co", "p-h2"]
    assert set(result.number_densities) == set(result.abundances) == {"co", "p-h2"}
    np.testing.assert_allclose(result.abundances["co"].to("dimensionless").magnitude, [0.1, 0.2])
    np.testing.assert_allclose(result.abundances["p-h2"].to("dimensionless").magnitude, [0.3, 0.3])
    np.testing.assert_allclose(rad.gas_temperature.to("K").magnitude, [25.0, 25.0])

    with pytest.raises(FileNotFoundError, match=r"numberdens_catom\.binp"):
        load_chemistry_outputs(rad, tmp_path, species=["co", "catom"])


def test_chemistry_cache_tracks_dust_temperatures_physics_identities_and_uv_units(
    tmp_path: Path, make_spherical_model
):
    """Cache context records physics identities, per-bin dust T, and unit-normalized UV fields."""
    rad_a = _cache_rad_model(tmp_path / "a", make_spherical_model)
    rad_b = _cache_rad_model(tmp_path / "b", make_spherical_model)
    shape = rad_a.model.mesh.shape
    axes = rad_a.model.mesh.axis_names()
    for name in ("G_CO_diss", "G_H2_diss", "G_C_ion"):
        rad_a.model.gas.register(name, Field(name, Quantity(np.full(shape, 2.5), "dimensionless"), axes))
        rad_b.model.gas.register(name, Field(name, Quantity(np.full(shape, 250.0), "percent"), axes))

    ctx_a = _gow17_cache_context(rad_a, {})
    ctx_b = _gow17_cache_context(rad_b, {})
    for key in ("shielding_ray_geometry", "shielding_angular_weighting", "dust_temperature_weighting"):
        assert key in ctx_a
    for name in ("G_CO_diss", "G_H2_diss", "G_C_ion"):
        assert ctx_a["model"]["gas_fields"][name]["unit"] == "dimensionless"
        assert ctx_a["model"]["gas_fields"][name] == ctx_b["model"]["gas_fields"][name]

    rad_a.model.dust["temperature_bin_1"].data.magnitude[...] = 41.0
    changed = _gow17_cache_context(rad_a, {})
    assert ctx_a["model"]["gas_fields"] == changed["model"]["gas_fields"]
    assert ctx_a["model"]["dust"]["bins"]["bin_1"]["temperature"] != changed["model"]["dust"]["bins"]["bin_1"]["temperature"]


@pytest.mark.parametrize("load_existing", [False, True])
def test_saved_chemistry_loads_temperatures_only_when_hashing(
    tmp_path: Path, make_spherical_model, load_existing: bool
):
    """Cache reuse reads real bin temperatures; explicit loading needs no RT."""
    rad = _cache_rad_model(tmp_path, make_spherical_model)
    temperatures = rad.dust_temperature_bins.copy()
    rad.writer.write_dust_temperature(temperatures, output_dir=tmp_path, nspec=2)
    output = tmp_path / "chemistry"
    for species in ("co", "h2", "h+", "he"):
        rad.writer.write_number_density(species, Quantity(np.ones(rad.model.mesh.shape), "cm^-3"), output_dir=output)
    write_cache_context(output, _gow17_cache_context(rad, {}))

    for index in range(2):
        rad.model.dust._dust_fields.pop(f"temperature_bin_{index}")
    if load_existing:
        (tmp_path / "dust_temperature.bdat").unlink()

    result = run_chemistry(rad, "gow17", output_dir=output, write=True, load_existing=load_existing)
    assert result.meta["loaded_from_cache"]
    if load_existing:
        assert not any(f"temperature_bin_{i}" in rad.model.dust for i in range(2))
    else:
        np.testing.assert_array_equal(rad.dust_temperature_bins.magnitude, temperatures.magnitude)


@pytest.mark.parametrize("load_existing", [False, True])
def test_run_chemistry_preserves_saved_files_and_opr_when_loaded(
    tmp_path: Path, make_spherical_model, load_existing: bool
):
    """Cache hits and load_existing do not clobber saved p-h2/o-h2 or rewrite files."""
    rad = _cache_rad_model(tmp_path, make_spherical_model)
    rad.writer.write_dust_temperature(rad.dust_temperature_bins, output_dir=tmp_path, nspec=2)
    output = tmp_path / "chemistry"
    shape = rad.model.mesh.shape
    for species, value in (("co", 1.0), ("h2", 10.0), ("p-h2", 4.0), ("o-h2", 6.0), ("h+", 0.1), ("he", 1.0)):
        rad.writer.write_number_density(species, Quantity(np.full(shape, value), "cm^-3"), output_dir=output)
    sentinel_meta = '{"sentinel": true, "line_h2_opr": 1.5}\n'
    (output / "chemistry_meta.json").write_text(sentinel_meta)
    write_cache_context(output, _gow17_cache_context(rad, {}))
    before = {p.relative_to(output): p.read_bytes() for p in sorted(output.rglob("*")) if p.is_file()}

    result = run_chemistry(rad, "gow17", output_dir=output, write=True, load_existing=load_existing)
    assert result.meta["loaded_from_cache"] is True
    np.testing.assert_allclose(result.number_densities["p-h2"].to("cm^-3").magnitude, 4.0)
    np.testing.assert_allclose(result.number_densities["o-h2"].to("cm^-3").magnitude, 6.0)
    after = {p.relative_to(output): p.read_bytes() for p in sorted(output.rglob("*")) if p.is_file()}
    assert after == before


def test_run_chemistry_uses_config_toml_default_line_h2_opr(tmp_path: Path, make_spherical_model, monkeypatch):
    """Fresh GOW17 runs resolve line_h2_opr through config rather than hardcoded 3.0."""
    rad = _cache_rad_model(tmp_path, make_spherical_model)
    shape = rad.model.mesh.shape

    def fake_model(_rad, _cfg):
        return ChemistryResult(
            abundances={"h2": Quantity(np.full(shape, 0.5), "dimensionless")},
            number_densities={
                "h2": Quantity(np.full(shape, 10.0), "cm^-3"),
                "h+": Quantity(np.full(shape, 0.1), "cm^-3"),
                "he": Quantity(np.full(shape, 1.0), "cm^-3"),
            },
            meta={},
        )

    monkeypatch.setattr("diskbridge.chemistry.api.get_model_callable", lambda _name: fake_model)
    monkeypatch.setattr("diskbridge.chemistry.api.resolve_model_config", lambda section, overrides=None: {"line_h2_opr": 1.0})

    result = run_chemistry(rad, "gow17", config={}, write=False, use_cache=False)
    assert result.meta["line_h2_opr"] == pytest.approx(1.0)
    np.testing.assert_allclose(result.number_densities["p-h2"].to("cm^-3").magnitude, 5.0)
    np.testing.assert_allclose(result.number_densities["o-h2"].to("cm^-3").magnitude, 5.0)
