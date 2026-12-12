"""Tests for native scalar/matrix dustkappa reading, band-averaged kext, and inventory linking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from diskbridge.radmc3d.dustkappa_reader import (
    band_average_kext,
    load_kext_uv_for_bins,
    read_dust_opacity_paths,
    read_dustkappa,
)
from diskbridge.radmc3d.utils import create_radmc3d_symlinks, link_dust_opacities


def _write_dustkappa_file(path: Path, lam_um, kabs, kscat, g) -> None:
    lines = ["# Test opacity file", "3", str(len(lam_um))]
    lines.extend(f"{a:13.6e}  {b:13.6e}  {c:13.6e}  {d:13.6e}" for a, b, c, d in zip(lam_um, kabs, kscat, g))
    path.write_text("\n".join(lines) + "\n")


def _write_inventory(directory: Path, entries) -> None:
    lines = ["2 Format number", f"{len(entries)} Number of species", "------------------"]
    for style, name in entries:
        lines.extend([f"{style} Input style", "0 Thermal grain", f"{name} Species extension", "------------------"])
    (directory / "dustopac.inp").write_text("\n".join(lines) + "\n")


def _write_matrix_file(path: Path, lam, kabs, kscat, g) -> None:
    lines = ["1", str(len(lam)), "5"]
    lines.extend(f"{a} {b} {c} {d}" for a, b, c, d in zip(lam, kabs, kscat, g))
    lines.extend(["0", "45", "90", "135", "180"])
    lines.extend(["1 0 1 1 0 1"] * (5 * len(lam)))
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    ("fmt", "row", "expected"),
    [
        (1, "0.1 12", (12, 0, 0)),
        (2, "0.1 12 4", (12, 4, 0)),
        (3, "0.1 12 4 .5", (12, 4, 0.5)),
    ],
)
def test_read_dustkappa_native_scalar_formats(tmp_path: Path, fmt: int, row: str, expected: tuple):
    path = tmp_path / "dustkappa_grain.inp"
    path.write_text(f"{fmt}\n1\n{row}\n")
    np.testing.assert_allclose([a[0] for a in read_dustkappa(path)], [0.1, *expected])


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("1\n1\n0.1 12 4 .5\n", "exactly 2 opacity columns"),
        ("9\n3\n0.1 1.0 0.5 0.3\n0.2 0.8 0.4 0.3\n0.5 0.4 0.2 0.3\n", "formats 1, 2, and 3"),
    ],
)
def test_read_dustkappa_rejects_malformed_format(tmp_path: Path, content: str, match: str):
    path = tmp_path / "dustkappa_bad.inp"
    path.write_text(content)
    with pytest.raises(ValueError, match=match):
        read_dustkappa(path)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"uv_min_um": 0.0912, "uv_max_um": 0.2}, 150.0),
        ({"uv_min_um": 0.0912, "uv_max_um": 0.1118, "weighting": "photon", "reference_spectrum": "draine"}, 150.0),
    ],
)
def test_band_average_kext_constant_and_varying_profiles(tmp_path: Path, kwargs: dict, expected: float):
    lam = np.logspace(-1.5, 1.5, 120)
    const_path = tmp_path / "dustkappa_const0.inp"
    _write_dustkappa_file(const_path, lam, np.full_like(lam, 100.0), np.full_like(lam, 50.0), np.full_like(lam, 0.5))
    np.testing.assert_allclose(band_average_kext(const_path, **kwargs), expected, rtol=1e-3)


def test_band_average_kext_varying_bounds_and_no_overlap_error(tmp_path: Path):
    lam = np.logspace(-1.5, 1.5, 200)
    vary_path = tmp_path / "dustkappa_vary0.inp"
    _write_dustkappa_file(vary_path, lam, 1000.0 / lam, 500.0 / lam, np.full_like(lam, 0.4))
    assert 7500.0 < band_average_kext(vary_path, uv_min_um=0.1, uv_max_um=0.2) < 15000.0

    nir_path = tmp_path / "dustkappa_nir0.inp"
    _write_dustkappa_file(nir_path, np.array([1.0, 10.0, 100.0]), np.array([10.0, 1.0, 0.1]), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="does not overlap"):
        band_average_kext(nir_path, uv_min_um=0.09, uv_max_um=0.2)


def test_inventory_drives_matrix_and_scalar_uv_extinction_order_and_missing_returns_none(tmp_path: Path):
    """Dust-density bin order follows dustopac.inp, and missing inventories/bins return None."""
    assert load_kext_uv_for_bins(tmp_path, 1, 0.1, 0.2) is None

    lam = np.array([0.1, 0.15, 0.2])
    _write_dustkappa_file(tmp_path / "dustkappa_carbon1.inp", lam, np.full(3, 20.0), np.full(3, 10.0), np.zeros(3))
    _write_inventory(tmp_path, [(10, "ice0"), (1, "carbon1")])
    assert load_kext_uv_for_bins(tmp_path, 2, 0.1, 0.2) is None

    _write_matrix_file(tmp_path / "dustkapscatmat_ice0.inp", lam, np.full(3, 100.0), np.full(3, 50.0), np.full(3, 0.7))
    paths = read_dust_opacity_paths(tmp_path)
    assert [p.name for p in paths] == ["dustkapscatmat_ice0.inp", "dustkappa_carbon1.inp"]
    np.testing.assert_allclose(load_kext_uv_for_bins(tmp_path, 2, 0.1, 0.2), [150.0, 30.0])
    with pytest.raises(ValueError, match="expected 3 dust bins"):
        load_kext_uv_for_bins(tmp_path, 3, 0.1, 0.2)


def test_opacity_links_follow_inventory_and_reject_path_traversal(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    _write_matrix_file(source / "dustkapscatmat_ice0.inp", [0.1, 0.2], [1, 1], [2, 2], [0, 0])
    (source / "dustkappa_unreferenced.inp").write_text("obsolete table")
    _write_inventory(source, [(10, "ice0")])

    target = tmp_path / "target"
    link_dust_opacities(source, target)
    assert {p.name for p in target.iterdir()} == {"dustopac.inp", "dustkapscatmat_ice0.inp"}

    run = tmp_path / "run"
    run.mkdir()
    links = []
    create_radmc3d_symlinks(run, target, ["dustopac.inp"], links)
    assert {p.name for p in run.iterdir()} == {"dustopac.inp", "dustkapscatmat_ice0.inp"}

    bad = tmp_path / "bad"
    bad.mkdir()
    _write_inventory(bad, [(10, "../outside")])
    with pytest.raises(ValueError, match="species name"):
        read_dust_opacity_paths(bad)
