"""Tests for HEALPix shielding ray geometry, DDA integration, and thread invariance.

Protects:
- Numba thread-count independence and scoped TBB packet scheduling
- exact Cartesian +x match to the 1-D outer half-cell convention
- spherical radial, oblique, polar-cutout, and cavity re-entry column paths
- early-exit row initialization and starward source-to-face columns
"""

from __future__ import annotations

import numpy as np
import pytest
from numba import (
    get_num_threads,
    get_parallel_chunksize,
    set_num_threads,
    set_parallel_chunksize,
)

import diskbridge.raytracing.dda as dda_module
from diskbridge._units import Quantity
from diskbridge.chemistry.shielding.columns_1d import (
    column_to_outer_boundary_1d,
    compute_co_shielding_1d,
    compute_pdr_shielding_1d,
)
from diskbridge.chemistry.shielding.healpix_columns import (
    compute_column_rays_healpix,
    compute_gradv_nh_weighted,
)
from diskbridge.chemistry.shielding.visser_shielding import VisserShielding
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.raytracing import (
    CartesianHealpixRayTracer,
    SphericalHealpixRayTracer,
    integrate_rays_multi,
    integrate_starward_rays_multi,
)
from diskbridge.raytracing.intersections import (
    _t_to_phi_boundary_from_trig,
    _t_to_radius_boundary,
    _t_to_theta_boundary_from_cos,
)


def _make_uniform_cartesian_mesh(ncells: int = 4, L_cm: float = 4.0) -> Mesh:
    edges_q = Quantity(np.linspace(-L_cm, L_cm, ncells + 1), "cm")
    return Mesh.cartesian(x=Axis(edges=edges_q), y=Axis(edges=edges_q), z=Axis(edges=edges_q))


def _make_small_spherical_mesh() -> Mesh:
    return Mesh.spherical(
        r=Axis(edges=Quantity(np.linspace(1.0, 5.0, 5), "cm")),
        theta=Axis(edges=Quantity(np.linspace(0.3, np.pi - 0.3, 5), "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "rad")),
    )


@pytest.mark.parametrize(
    "mesh",
    [_make_uniform_cartesian_mesh(ncells=4, L_cm=4.0), _make_small_spherical_mesh()],
    ids=("cartesian", "spherical"),
)
def test_healpix_columns_are_exactly_independent_of_numba_thread_count(mesh):
    """Cyclic worker assignment must preserve every native output row."""
    original_threads = get_num_threads()
    if original_threads < 2:
        pytest.skip("thread-count comparison requires at least two Numba workers")
    shape = mesh.shape
    field = 1.0 + np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    mask = np.ones(shape, dtype=bool)
    try:
        set_num_threads(1)
        idx_one, dirs_one, cols_one = compute_column_rays_healpix(
            mesh,
            {"density": field},
            nside=1,
            candidate_mask=mask,
        )
        set_num_threads(min(4, original_threads))
        idx_many, dirs_many, cols_many = compute_column_rays_healpix(
            mesh,
            {"density": field},
            nside=1,
            candidate_mask=mask,
        )
    finally:
        set_num_threads(original_threads)

    np.testing.assert_array_equal(idx_many, idx_one)
    np.testing.assert_array_equal(dirs_many, dirs_one)
    np.testing.assert_array_equal(cols_many["density"], cols_one["density"])


def test_spherical_tbb_packets_are_exact_and_scheduler_state_is_scoped(monkeypatch):
    """TBB packet scheduling must preserve rays and not leak caller state."""
    assert dda_module._spherical_parallel_chunksize(4096, 4, "tbb") > 0
    assert dda_module._spherical_parallel_chunksize(4096, 4, "omp") == 0
    assert dda_module._spherical_parallel_chunksize(4096, 4, "workqueue") == 0

    original_threads = get_num_threads()
    original_chunksize = get_parallel_chunksize()
    if original_threads < 2:
        pytest.skip("thread-count comparison requires at least two Numba workers")
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.geomspace(1.0, 30.0, 10), "cm")),
        theta=Axis(edges=Quantity(np.linspace(0.2, np.pi - 0.2, 9), "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 10), "rad")),
    )
    base = np.arange(np.prod(mesh.shape), dtype=np.float64).reshape(mesh.shape)
    fields = {
        "a": np.ascontiguousarray(1.0 + base),
        "b": np.ascontiguousarray(np.exp((base % 31.0) / 31.0)),
    }
    mask = np.ones(mesh.shape, dtype=bool)
    try:
        set_num_threads(min(4, original_threads))
        set_parallel_chunksize(7)
        monkeypatch.setattr(dda_module, "threading_layer", lambda: "workqueue")
        idx_static, dirs_static, cols_static = compute_column_rays_healpix(
            mesh, fields, nside=1, candidate_mask=mask
        )
        assert get_parallel_chunksize() == 7

        monkeypatch.setattr(dda_module, "threading_layer", lambda: "tbb")
        idx_tbb, dirs_tbb, cols_tbb = compute_column_rays_healpix(
            mesh, fields, nside=1, candidate_mask=mask
        )
        assert get_parallel_chunksize() == 7
    finally:
        set_parallel_chunksize(original_chunksize)
        set_num_threads(original_threads)

    np.testing.assert_array_equal(idx_tbb, idx_static)
    np.testing.assert_array_equal(dirs_tbb, dirs_static)
    for name in fields:
        np.testing.assert_array_equal(cols_tbb[name], cols_static[name])


def test_cartesian_plus_x_column_matches_1d_half_cell_convention():
    """The source-centre-to-face DDA segment is already a half cell."""
    x_edges = np.linspace(0.0, 4.0, 5)
    mesh_1d = Mesh.cartesian(
        x=Axis(edges=Quantity(x_edges, "cm")),
        y=Axis(edges=Quantity([0.0, 1.0], "cm")),
        z=Axis(edges=Quantity([0.0, 1.0], "cm")),
    )
    mesh_3d = Mesh.cartesian(
        x=Axis(edges=Quantity(x_edges, "cm")),
        y=Axis(edges=Quantity([-40.0, 0.0, 40.0], "cm")),
        z=Axis(edges=Quantity([-40.0, 40.0], "cm")),
    )
    density_1d = np.arange(1.0, 5.0).reshape(4, 1, 1)
    density_3d = np.broadcast_to(density_1d, mesh_3d.shape).copy()

    expected = column_to_outer_boundary_1d(
        mesh_1d, density_1d, axis_name="x", axis_index=0, outer="max"
    )[:, 0, 0]
    candidate_idx, directions, columns = compute_column_rays_healpix(
        mesh_3d,
        {"density": density_3d},
        nside=1,
        candidate_mask=np.ones(mesh_3d.shape, dtype=bool),
    )
    normal_pixel = np.flatnonzero(
        np.all(np.isclose(directions, np.array([1.0, 0.0, 0.0]), atol=1.0e-14), axis=1)
    )
    assert normal_pixel.size == 1
    actual = np.empty(mesh_3d.shape, dtype=np.float64)
    actual[tuple(candidate_idx.T)] = columns["density"][:, int(normal_pixel[0])]

    np.testing.assert_allclose(actual[:, 0, 0], expected, rtol=0.0, atol=1.0e-14)
    np.testing.assert_allclose(actual[:, 1, 0], expected, rtol=0.0, atol=1.0e-14)


def test_spherical_radial_column_includes_source_to_face_segment():
    """A radial DDA ray integrates its source-to-face and full outer segments."""
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.arange(1.0, 6.0), "cm")),
        theta=Axis(edges=Quantity([0.0, np.pi], "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "rad")),
    )
    tracer = SphericalHealpixRayTracer(mesh, nside=1)
    center = np.asarray([tracer.cell_center_xyz(1, 0, 0)])
    direction = center / np.linalg.norm(center, axis=1, keepdims=True)
    radial_density = np.arange(1.0, 5.0).reshape(4, 1, 1)
    fields = np.broadcast_to(radial_density, mesh.shape)[..., None].copy()

    column = integrate_rays_multi(tracer, center, direction, fields)

    expected = (tracer.r_edges[2] - tracer.r_centers[1]) * 2.0 + 3.0 + 4.0
    np.testing.assert_allclose(column[0, 0, 0], expected)


def test_spherical_oblique_uniform_columns_match_outer_chord_minus_cavity():
    """A uniform shell contributes the outer path minus its vacuum chord."""
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.arange(1.0, 6.0), "cm")),
        theta=Axis(edges=Quantity(np.linspace(0.0, np.pi, 5), "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 9), "rad")),
    )
    tracer = SphericalHealpixRayTracer(mesh, nside=1)
    source_indices = np.asarray(
        [[3, 1, 0], [2, 2, 4], [1, 0, 6], [3, 3, 2], [1, 3, 0]],
        dtype=np.int64,
    )
    centers = np.asarray(
        [tracer.cell_center_xyz(*index) for index in source_indices],
        dtype=np.float64,
    )
    directions = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.3, 0.4, np.sqrt(0.75)],
            [-0.7, 0.2, np.sqrt(0.47)],
            [-np.cos(np.pi / 8.0), -np.sin(np.pi / 8.0), 0.0],
        ],
        dtype=np.float64,
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    fields = np.ones((*mesh.shape, 1), dtype=np.float64)

    actual = integrate_rays_multi(tracer, centers, directions, fields)[0]
    expected = np.empty_like(actual)
    for i, center in enumerate(centers):
        radius2 = float(center @ center)
        for j, direction in enumerate(directions):
            projection = float(center @ direction)
            outer = -projection + np.sqrt(
                projection * projection + tracer.r_edges[-1] ** 2 - radius2
            )
            inner_discriminant = (
                projection * projection + tracer.r_edges[0] ** 2 - radius2
            )
            cavity_length = 0.0
            if inner_discriminant >= 0.0:
                half_chord = np.sqrt(inner_discriminant)
                cavity_entry = -projection - half_chord
                if cavity_entry > 0.0:
                    cavity_length = 2.0 * half_chord
            expected[i, j] = outer - cavity_length

    np.testing.assert_allclose(actual, expected, rtol=2.0e-9, atol=2.0e-9)


@pytest.mark.parametrize("z_sign", [-1.0, 1.0], ids=("south", "north"))
@pytest.mark.parametrize(
    "theta_edges,expected_paths",
    [
        pytest.param(
            [np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
            [np.sqrt(96.0) - 1.0, 1.0],
            id="polar-cutout",
        ),
        pytest.param(
            [0.0, np.pi / 2.0, np.pi],
            [np.sqrt(96.0) + 3.0, np.sqrt(91.0) - 2.0],
            id="full-sphere",
        ),
    ],
)
def test_spherical_polar_paths_include_material_after_vacuum(
    z_sign, theta_edges, expected_paths
):
    """A transverse ray returns from the polar void; a polar ray stays outside."""
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity([1.0, 4.0, 10.0], "cm")),
        theta=Axis(edges=Quantity(theta_edges, "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "rad")),
    )
    tracer = SphericalHealpixRayTracer(mesh, nside=1)
    root_two = np.sqrt(2.0)
    centers = np.array([[3.0 / root_two, 3.0 / root_two, z_sign * 2.0]])
    directions = np.array([
        [-1.0 / root_two, -1.0 / root_two, 0.0],
        [0.0, 0.0, z_sign],
    ])
    fields = np.ones((*mesh.shape, 1), dtype=np.float64)

    actual = integrate_rays_multi(tracer, centers, directions, fields)[0, 0, :]
    np.testing.assert_allclose(actual, expected_paths, rtol=2.0e-9, atol=2.0e-9)


def test_spherical_cavity_reentry_uses_far_side_fields():
    """Near and far shells contribute their own fields; the cavity adds none."""
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity([1.0, 2.0, 3.0], "cm")),
        theta=Axis(edges=Quantity([0.0, np.pi], "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "rad")),
    )
    tracer = SphericalHealpixRayTracer(mesh, nside=1)
    root_two = np.sqrt(2.0)
    centers = np.array([[1.5 / root_two, 1.5 / root_two, 0.0]])
    directions = np.array([[-1.0 / root_two, -1.0 / root_two, 0.0]])
    density = np.zeros(mesh.shape, dtype=np.float64)
    density[:, 0, 0] = [2.0, 3.0]
    density[:, 0, 2] = [7.0, 11.0]
    fields = np.stack((np.ones(mesh.shape), density, 3.0 * density), axis=-1)

    actual = integrate_rays_multi(tracer, centers, directions, fields)[:, 0, 0]
    np.testing.assert_allclose(actual, [2.5, 19.0, 57.0], rtol=2.0e-9, atol=2.0e-9)


@pytest.mark.parametrize(
    "mesh,tracer_cls",
    [
        (_make_uniform_cartesian_mesh(ncells=2, L_cm=2.0), CartesianHealpixRayTracer),
        (_make_small_spherical_mesh(), SphericalHealpixRayTracer),
    ],
    ids=("cartesian", "spherical"),
)
def test_ray_outputs_are_zero_when_direction_exits_before_traversal(mesh, tracer_cls):
    """Parallel first-touch must initialize rows that take an early exit."""
    tracer = tracer_cls(mesh, nside=1)
    center = np.asarray([tracer.cell_center_xyz(0, 0, 0)], dtype=np.float64)
    directions = np.zeros((1, 3), dtype=np.float64)
    fields = np.ones((*mesh.shape, 2), dtype=np.float64)

    columns = integrate_rays_multi(tracer, center, directions, fields)
    np.testing.assert_array_equal(columns, np.zeros((2, 1, 1), dtype=np.float64))


@pytest.mark.parametrize("geometry", ["cartesian", "spherical"])
def test_starward_column_includes_source_to_face_segment(geometry):
    """A starward ray integrates its source-to-face and full inner segments."""
    radial_density = np.arange(1.0, 5.0).reshape(4, 1, 1)
    if geometry == "cartesian":
        mesh = Mesh.cartesian(
            x=Axis(edges=Quantity(np.arange(5.0), "cm")),
            y=Axis(edges=Quantity([-1.0, 1.0], "cm")),
            z=Axis(edges=Quantity([-1.0, 1.0], "cm")),
        )
        tracer = CartesianHealpixRayTracer(mesh, nside=1)
        center = np.array([[3.5, 0.0, 0.0]])
        candidate_idx = None
        source_segment = 0.5
    else:
        mesh = Mesh.spherical(
            r=Axis(edges=Quantity(np.arange(1.0, 6.0), "cm")),
            theta=Axis(edges=Quantity([0.0, np.pi], "rad")),
            phi=Axis(edges=Quantity([0.0, 2.0 * np.pi], "rad")),
        )
        tracer = SphericalHealpixRayTracer(mesh, nside=1)
        center = np.asarray([tracer.cell_center_xyz(3, 0, 0)])
        candidate_idx = np.array([[3, 0, 0]], dtype=np.int64)
        source_segment = tracer.r_centers[3] - tracer.r_edges[3]

    column = integrate_starward_rays_multi(
        tracer, center, radial_density[..., None], candidate_idx=candidate_idx
    )
    np.testing.assert_allclose(column[0, 0], source_segment * 4.0 + 3.0 + 2.0 + 1.0)


def test_nonuniform_cartesian_outward_and_starward_columns_are_exact():
    """Edge-based Cartesian DDA integrates exact columns on stretched meshes."""
    mesh = Mesh.cartesian(
        x=Axis(edges=Quantity([0.0, 1.0, 4.0, 10.0], "cm")),
        y=Axis(edges=Quantity([0.0, 2.0, 7.0], "cm")),
        z=Axis(edges=Quantity([-1.0, 1.0, 5.0], "cm")),
    )
    tracer = CartesianHealpixRayTracer(mesh, nside=1)
    slab_density = np.array([2.0, 5.0, 11.0], dtype=np.float64)
    density = np.broadcast_to(slab_density[:, None, None], mesh.shape).copy()
    ones = np.ones(mesh.shape, dtype=np.float64)
    fields = np.stack([ones, density], axis=-1)

    centers = np.asarray(
        [tracer.cell_center_xyz(0, 0, 0), tracer.cell_center_xyz(2, 0, 0)],
        dtype=np.float64,
    )
    directions = np.asarray(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.6, 0.8, 0.0]],
        dtype=np.float64,
    )
    out = integrate_rays_multi(tracer, centers, directions, fields)

    # Cell (0,0,0) at (0.5, 1.0, 0.0): +x traverses [0.5,1], [1,4], [4,10];
    # oblique (0.6,0.8,0) exits y=7 at t=7.5 (x=5.0).
    np.testing.assert_allclose(out[:, 0, 0], [9.5, 82.0], rtol=1.0e-13)
    np.testing.assert_allclose(out[:, 0, 1], [0.5, 1.0], rtol=1.0e-13)
    np.testing.assert_allclose(out[:, 0, 2], [7.5, 45.0], rtol=1.0e-13)
    # Cell (2,0,0) at (7.0, 1.0, 0.0): -x traverses [4,7], [1,4], [0,1].
    np.testing.assert_allclose(out[:, 1, 1], [7.0, 50.0], rtol=1.0e-13)

    # Starward ray from (2,1,0) at (7.0, 4.5, 0.0) toward origin, with and without stop radius.
    star_center = np.asarray([tracer.cell_center_xyz(2, 1, 0)], dtype=np.float64)
    r0 = float(np.hypot(7.0, 4.5))
    star_zero = integrate_starward_rays_multi(tracer, star_center, fields, stop_radius_cm=0.0)
    np.testing.assert_allclose(star_zero[0], [r0, 50.0 * r0 / 7.0], rtol=1.0e-13)

    stop_r = 2.0
    x_stop = 7.0 * (stop_r / r0)  # lies inside slab [1.0, 4.0]
    expected_col_stop = (r0 / 7.0) * (3.0 * 11.0 + (4.0 - x_stop) * 5.0)
    star_stop = integrate_starward_rays_multi(tracer, star_center, fields, stop_radius_cm=stop_r)
    np.testing.assert_allclose(star_stop[0], [r0 - stop_r, expected_col_stop], rtol=1.0e-13)


def test_spherical_dda_equatorial_crossing_matches_boundary_stepping():
    """Even-nt grids with cos(theta_edge) ~ 1e-16 step accurately across z=0."""
    r_edges = np.linspace(1.0, 5.0, 5)
    theta_edges = np.linspace(0.2, np.pi - 0.2, 7)  # nt=6 -> theta_edges[3] = pi/2
    phi_edges = np.linspace(0.0, 2.0 * np.pi, 5)
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity(r_edges, "cm")),
        theta=Axis(edges=Quantity(theta_edges, "rad")),
        phi=Axis(edges=Quantity(phi_edges, "rad")),
    )
    tracer = SphericalHealpixRayTracer(mesh, nside=1)

    rng = np.random.default_rng(17)
    field = rng.uniform(1.0, 10.0, size=mesh.shape)
    centers = np.asarray(
        [
            tracer.cell_center_xyz(1, 2, 0),
            tracer.cell_center_xyz(2, 3, 2),
        ],
        dtype=np.float64,
    )
    directions = np.asarray(
        [
            [0.6, 0.2, -np.sqrt(1.0 - 0.4)],
            [-0.4, 0.5, np.sqrt(1.0 - 0.41)],
            [0.0, -0.7, -np.sqrt(1.0 - 0.49)],
        ],
        dtype=np.float64,
    )

    # Exact reference step-by-step marcher via the scalar boundary primitives.
    expected = np.zeros((centers.shape[0], directions.shape[0]), dtype=np.float64)
    tc = np.cos(theta_edges)
    cp = np.cos(phi_edges)
    sp = np.sin(phi_edges)
    two_pi = 2.0 * np.pi
    for ci, (x0, y0, z0) in enumerate(centers):
        for di, (dx, dy, dz) in enumerate(directions):
            x, y, z = float(x0), float(y0), float(z0)
            acc = 0.0
            for _ in range(1000):
                r = float(np.sqrt(x * x + y * y + z * z))
                if r >= r_edges[-1]:
                    break
                ir = int(np.searchsorted(r_edges, r, side="right") - 1)
                it = int(
                    np.searchsorted(
                        theta_edges, float(np.arctan2(np.hypot(x, y), z)), side="right"
                    )
                    - 1
                )
                ph = float(np.arctan2(y, x))
                if ph < 0.0:
                    ph += two_pi
                ip = int(np.searchsorted(phi_edges, ph, side="right") - 1)
                in_m = 0 <= ir < 4 and 0 <= it < 6 and 0 <= ip < 4
                tmin = np.inf
                if in_m:
                    for rr in (r_edges[ir], r_edges[ir + 1]):
                        tmin = min(tmin, float(_t_to_radius_boundary(x, y, z, dx, dy, dz, rr)))
                    for ti in (it, it + 1):
                        tmin = min(tmin, float(_t_to_theta_boundary_from_cos(x, y, z, dx, dy, dz, tc[ti])))
                    for pi in (ip, ip + 1):
                        tmin = min(tmin, float(_t_to_phi_boundary_from_trig(x, y, dx, dy, cp[pi], sp[pi])))
                else:
                    for rr in (r_edges[0], r_edges[-1]):
                        tmin = min(tmin, float(_t_to_radius_boundary(x, y, z, dx, dy, dz, rr)))
                    for ti in (0, 6):
                        tmin = min(tmin, float(_t_to_theta_boundary_from_cos(x, y, z, dx, dy, dz, tc[ti])))
                if not np.isfinite(tmin) or tmin <= 0.0:
                    break
                if in_m:
                    acc += float(field[ir, it, ip]) * tmin
                x += dx * tmin
                y += dy * tmin
                z += dz * tmin
                probe = 1.0e-9 * max(float(np.sqrt(x * x + y * y + z * z)), 1.0)
                x += dx * probe
                y += dy * probe
                z += dz * probe
            expected[ci, di] = acc

    actual = integrate_rays_multi(tracer, centers, directions, field[..., None])[0]
    np.testing.assert_allclose(actual, expected, rtol=1.0e-8, atol=1.0e-8)


def test_spherical_dda_field_specializations_reusable_out_and_stop_acc0():
    """Verify 1/3/6-field consistency, preallocated out=, and stop_acc0=750."""
    mesh = _make_small_spherical_mesh()
    tracer = SphericalHealpixRayTracer(mesh, nside=1)
    rng = np.random.default_rng(42)
    base_field = rng.uniform(50.0, 600.0, size=mesh.shape)
    centers = tracer.cell_centers_xyz(
        np.indices(mesh.shape).reshape(3, -1).T
    )
    directions = tracer.dirs

    out1_buf = np.empty((1, centers.shape[0], directions.shape[0]), dtype=np.float64)
    out1 = integrate_rays_multi(
        tracer, centers, directions, base_field[..., None], out=out1_buf
    )
    assert out1 is out1_buf

    fields3 = np.stack([base_field, 2.0 * base_field, 0.5 * base_field], axis=-1)
    out3 = integrate_rays_multi(tracer, centers, directions, fields3)

    fields6 = np.stack([base_field * (k + 1) for k in range(6)], axis=-1)
    out6 = integrate_rays_multi(tracer, centers, directions, fields6)

    np.testing.assert_allclose(out3[0], out1[0], rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(out3[1], 2.0 * out1[0], rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(out6[0], out1[0], rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(out6[5], 6.0 * out1[0], rtol=1.0e-13, atol=1.0e-13)

    out_capped = integrate_rays_multi(
        tracer, centers, directions, base_field[..., None], stop_acc0=750.0
    )
    assert np.max(out1[0]) > 750.0
    np.testing.assert_array_equal(np.exp(-out_capped[0]), np.exp(-out1[0]))


def test_compute_gradv_nh_weighted_includes_azimuthal_projection():
    """Keplerian line-of-sight shear vanishes on radial/azimuthal axes and peaks at 45 deg."""
    dirs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
        ],
        dtype=np.float64,
    )
    NH_rays = np.zeros((1, 3), dtype=np.float64)
    Omega = np.array([1.0e-10], dtype=np.float64)
    eR = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    L_cell = np.array([1.0e13], dtype=np.float64)

    g_rad = compute_gradv_nh_weighted(NH_rays[:, :1], dirs[:1], Omega, eR, L_cell, b_kms=0.0, q=1.5, gmin=1.0e-30)
    g_azi = compute_gradv_nh_weighted(NH_rays[:, 1:2], dirs[1:2], Omega, eR, L_cell, b_kms=0.0, q=1.5, gmin=1.0e-30)
    g_45 = compute_gradv_nh_weighted(NH_rays[:, 2:3], dirs[2:3], Omega, eR, L_cell, b_kms=0.0, q=1.5, gmin=1.0e-30)

    assert g_rad[0] == pytest.approx(1.0e-30)
    assert g_azi[0] == pytest.approx(1.0e-30)
    assert g_45[0] == pytest.approx(0.5 * 1.5 * 1.0e-10, rel=1.0e-12)


def test_1d_shielding_both_evaluates_each_side_coherently():
    """outer='both' averages coherent min/max-side shielding rather than mixing columns across sides."""
    mesh = Mesh.cartesian(
        x=Axis(edges=Quantity(np.linspace(0.0, 4.0e19, 5), "cm")),
        y=Axis(edges=Quantity([0.0, 1.0], "cm")),
        z=Axis(edges=Quantity([0.0, 1.0], "cm")),
    )
    shape = mesh.shape
    nH = np.array([1.0e2, 1.0e2, 1.0e5, 1.0e5], dtype=np.float64).reshape(shape)
    nH2 = 0.5 * nH
    nCO = np.array([1.0e-2, 1.0e-2, 1.0e1, 1.0e1], dtype=np.float64).reshape(shape)
    nC = np.array([1.0e-1, 1.0e-1, 1.0e-3, 1.0e-3], dtype=np.float64).reshape(shape)
    chi = np.ones(shape, dtype=np.float64)
    b_H2_grid = np.array([3.0, 3.0, 0.5, 0.5], dtype=np.float64).reshape(shape)
    b_CO_grid = np.array([1.0, 1.0, 0.2, 0.2], dtype=np.float64).reshape(shape)
    visser = VisserShielding(auto_download=False)

    pdr_min = compute_pdr_shielding_1d(
        mesh, nH, chi, visser=visser, nCO=nCO, nC=nC, nH2=nH2,
        b_H2_kms=1.0, b_CO_kms=0.3, b_H2_kms_grid=b_H2_grid, b_CO_kms_grid=b_CO_grid, outer="min",
    )
    pdr_max = compute_pdr_shielding_1d(
        mesh, nH, chi, visser=visser, nCO=nCO, nC=nC, nH2=nH2,
        b_H2_kms=1.0, b_CO_kms=0.3, b_H2_kms_grid=b_H2_grid, b_CO_kms_grid=b_CO_grid, outer="max",
    )
    pdr_both = compute_pdr_shielding_1d(
        mesh, nH, chi, visser=visser, nCO=nCO, nC=nC, nH2=nH2,
        b_H2_kms=1.0, b_CO_kms=0.3, b_H2_kms_grid=b_H2_grid, b_CO_kms_grid=b_CO_grid, outer="both",
    )
    for k in range(3):
        np.testing.assert_allclose(pdr_both[k], 0.5 * (pdr_min[k] + pdr_max[k]), rtol=1.0e-14)
    np.testing.assert_allclose(pdr_both[3], pdr_both[0] * pdr_both[1], rtol=1.0e-14)

    tco_min, _ = compute_co_shielding_1d(
        mesh, nH, chi, visser=visser, nCO=nCO, nH2=nH2,
        b_CO_kms=0.3, b_CO_kms_grid=b_CO_grid, outer="min",
    )
    tco_max, _ = compute_co_shielding_1d(
        mesh, nH, chi, visser=visser, nCO=nCO, nH2=nH2,
        b_CO_kms=0.3, b_CO_kms_grid=b_CO_grid, outer="max",
    )
    tco_both, _ = compute_co_shielding_1d(
        mesh, nH, chi, visser=visser, nCO=nCO, nH2=nH2,
        b_CO_kms=0.3, b_CO_kms_grid=b_CO_grid, outer="both",
    )
    np.testing.assert_allclose(tco_both, 0.5 * (tco_min + tco_max), rtol=1.0e-14)
