"""Protect canonical RADMC-3D cache identity for synthetic meshes."""

from types import SimpleNamespace

import numpy as np

from diskbridge._units import units
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.cache import build_mesh_cache_context
from diskbridge.radmc3d.model import _external_source_cache_context
from diskbridge.utils import sha256_file


def _cartesian_mesh(x_edges: np.ndarray) -> Mesh:
    return Mesh.cartesian(
        x=Axis(edges=np.asarray(x_edges) * units("cm")),
        y=Axis(edges=np.array([0.0, 1.0, 2.0]) * units("cm")),
        z=Axis(edges=np.array([0.0, 1.0]) * units("cm")),
    )


def test_mesh_cache_context_is_stable_and_geometry_sensitive() -> None:
    reference = build_mesh_cache_context(_cartesian_mesh(np.array([0.0, 1.0, 2.0])))
    identical = build_mesh_cache_context(_cartesian_mesh(np.array([0.0, 1.0, 2.0])))
    changed_edges = build_mesh_cache_context(_cartesian_mesh(np.array([0.0, 1.5, 2.0])))
    changed_shape = build_mesh_cache_context(_cartesian_mesh(np.array([0.0, 0.5, 1.0, 2.0])))

    assert reference == identical
    assert reference["mesh_shape"] == [2, 2, 1]
    assert reference["mesh_edge_sha256"]["x"] != changed_edges["mesh_edge_sha256"]["x"]
    assert reference["mesh_shape"] != changed_shape["mesh_shape"]


def test_external_source_cache_context_hashes_exact_input(tmp_path) -> None:
    params = SimpleNamespace(external_uv=True)
    source = tmp_path / "external_source.inp"
    source.write_text("first spectrum\n")

    first = _external_source_cache_context(params, source)
    source.write_text("second spectrum\n")
    second = _external_source_cache_context(params, source)

    assert first["external_source_sha256"] != second["external_source_sha256"]
    assert second["external_source_sha256"] == sha256_file(source)
    assert _external_source_cache_context(
        SimpleNamespace(external_uv=False),
        None,
    ) == {"external_source_enabled": False}


def test_opacity_cache_identity_tracks_recipe_and_native_matrix(tmp_path):
    """A matrix rewrite or a physical recipe change invalidates RT reuse."""
    from diskbridge import DustOpacity, Quantity
    from diskbridge.radmc3d.cache import build_dust_opacity_cache_context

    grain = SimpleNamespace(
        opacity=DustOpacity(material="astrosil"), opacity_species="astrosil0",
        size=Quantity(1., "micron"), density_material=Quantity(3.3, "g/cm^3"),
    )
    model = SimpleNamespace(dust=SimpleNamespace(bins={"bin_0": grain}))
    matrix = tmp_path / "dustkapscatmat_astrosil0.inp"
    matrix.write_text("first native table\n")
    first = build_dust_opacity_cache_context(model, tmp_path)
    matrix.write_text("second native table\n")
    second = build_dust_opacity_cache_context(model, tmp_path)
    grain.opacity = DustOpacity(material="astrosil", method="dhs", fmax=.8)
    third = build_dust_opacity_cache_context(model, tmp_path)
    assert first != second
    assert second != third
    assert second["dust_opacity"]["input_sha256"][matrix.name] == sha256_file(matrix)
