"""Protect RADMC-3D field serialization with the first grid index fastest."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from diskbridge._units import units
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.line_transfer.external_populations import (
    _flat_levelpop_radmc_order,
)
from diskbridge.radmc3d.writer import RadWriter


def _cartesian_mesh() -> Mesh:
    return Mesh(
        "cartesian",
        {
            "x": Axis(edges=np.arange(3.0) * units.cm),
            "y": Axis(edges=np.arange(4.0) * units.cm),
            "z": Axis(edges=np.arange(5.0) * units.cm),
        },
    )


def _spherical_mesh() -> Mesh:
    return Mesh(
        "spherical",
        {
            "r": Axis(edges=np.arange(1.0, 4.0) * units.cm),
            "theta": Axis(edges=np.linspace(0.25, 2.75, 4) * units.rad),
            "phi": Axis(edges=np.linspace(0.0, 2.0 * np.pi, 5) * units.rad),
        },
    )


def _read_scalar_binp(path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int64, count=3)
    assert raw.tolist() == [1, 8, 24]
    return np.fromfile(path, dtype=np.float64, offset=24)


def _first_index_fastest(array: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            array[first, second, third]
            for third in range(array.shape[2])
            for second in range(array.shape[1])
            for first in range(array.shape[0])
        ]
    )


def test_cartesian_scalar_and_vector_flattening_use_x_fastest_order():
    mesh = _cartesian_mesh()
    scalar = np.arange(24.0).reshape(2, 3, 4)
    expected = _first_index_fastest(scalar)

    flat = RadWriter.flatten_scalar_to_radmc_order(mesh, scalar)
    vectors = RadWriter.flatten_vector_to_radmc_order(
        mesh,
        (scalar, scalar + 100.0, scalar + 200.0),
    )

    np.testing.assert_array_equal(flat, expected)
    np.testing.assert_array_equal(vectors[:, 0], expected)
    np.testing.assert_array_equal(vectors[:, 1], expected + 100.0)
    np.testing.assert_array_equal(vectors[:, 2], expected + 200.0)


def test_spherical_scalar_flattening_keeps_r_fastest_order():
    scalar = np.arange(24.0).reshape(2, 3, 4)
    expected = _first_index_fastest(scalar)

    flat = RadWriter.flatten_scalar_to_radmc_order(_spherical_mesh(), scalar)

    np.testing.assert_array_equal(flat, expected)


def test_cartesian_gas_writers_share_canonical_radmc_order(tmp_path):
    mesh = _cartesian_mesh()
    writer = RadWriter(SimpleNamespace(mesh=mesh), organize_files=False)
    scalar = np.arange(1.0, 25.0).reshape(2, 3, 4)
    expected = RadWriter.flatten_scalar_to_radmc_order(mesh, scalar)

    writer.write_gas_temperature(scalar * units.K, tmp_path)
    writer.write_number_density("co", scalar * units("cm^-3"), tmp_path)
    writer.write_microturbulence(scalar * units("cm/s"), tmp_path)
    writer.write_gas_velocity(
        scalar * units("cm/s"),
        (scalar + 100.0) * units("cm/s"),
        (scalar + 200.0) * units("cm/s"),
        tmp_path,
    )

    np.testing.assert_array_equal(
        _read_scalar_binp(tmp_path / "gas_temperature.binp"),
        expected,
    )
    np.testing.assert_array_equal(
        _read_scalar_binp(tmp_path / "numberdens_co.binp"),
        expected,
    )
    np.testing.assert_array_equal(
        _read_scalar_binp(tmp_path / "microturbulence.binp"),
        expected,
    )
    velocity = np.fromfile(tmp_path / "gas_velocity.binp", dtype=np.float64, offset=24)
    np.testing.assert_array_equal(
        velocity.reshape(-1, 3),
        np.column_stack((expected, expected + 100.0, expected + 200.0)),
    )


def test_cartesian_external_levelpop_rows_use_x_fastest_order():
    mesh = _cartesian_mesh()
    number_density = np.arange(1.0, 25.0).reshape(2, 3, 4)
    indices = np.argwhere(np.ones(mesh.shape, dtype=bool)).astype(np.int64)
    fractions = np.tile(np.array([0.25, 0.75]), (indices.shape[0], 1))
    density_candidates = number_density[tuple(indices.T)]

    rows = _flat_levelpop_radmc_order(
        mesh=mesh,
        molecule=SimpleNamespace(
            nlev=2,
            energy_erg=np.array([0.0, 1.0e-15]),
            weight=np.array([1.0, 3.0]),
        ),
        fracpop_cand=fractions,
        n_species_cand=density_candidates,
        cell_idx=indices,
        n_species=number_density,
        Tgas=np.full(number_density.shape, 30.0),
    )

    expected = RadWriter.flatten_scalar_to_radmc_order(mesh, number_density)
    np.testing.assert_array_equal(rows[:, 0], 0.25 * expected)
    np.testing.assert_array_equal(rows[:, 1], 0.75 * expected)
