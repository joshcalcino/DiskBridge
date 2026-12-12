"""Tests for velocity-coherent HEALPix column and escape-probability kernels.

Protects ``beta(tau)`` limits, Cartesian/spherical Doppler overlap and bulk
velocity invariance, stretched Cartesian grid exactness, spherical inner-cavity
and truncated-theta boundary policies, step-limit warnings, and equivalence
between the column and multi-line escape kernels.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.line_transfer.escape_healpix import (
    _beta_of_tau,
    _integrate_velocity_coherent_spherical,
    _unit_directions,
    compute_escape_probabilities_healpix,
    compute_velocity_coherent_columns_healpix,
)
from diskbridge.raytracing import CartesianHealpixRayTracer


def _spherical_tracer_and_grid():
    r_edges = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    theta_edges = np.array([0.35, 0.5 * np.pi, np.pi - 0.35], dtype=np.float64)
    phi_edges = np.linspace(0.0, 2.0 * np.pi, 5)
    tracer = SimpleNamespace(r_edges=r_edges, theta_edges=theta_edges, phi_edges=phi_edges)
    idx = np.array([[0, 0, 0], [0, 1, 2]], dtype=np.int64)
    centers = np.array(
        [[0.75, 0.75, 1.0606601717798212], [-0.75, -0.75, -1.0606601717798212]],
        dtype=np.float64,
    )
    return tracer, r_edges, theta_edges, phi_edges, idx, centers


def test_beta_of_tau_limits():
    assert _beta_of_tau(1.0e-8) == pytest.approx(1.0, rel=1e-7)
    assert _beta_of_tau(100.0) == pytest.approx(0.01, rel=1e-5)
    tau = 1.0e-5
    assert _beta_of_tau(tau) == pytest.approx((1.0 - np.exp(-tau)) / tau, rel=1e-8)


def test_cartesian_columns_match_analytic_lengths_bulk_invariance_and_doppler_overlap():
    edges = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    mesh = SimpleNamespace(coord_system="cartesian")
    tracer = SimpleNamespace(x_edges=edges, y_edges=edges, z_edges=edges)
    idx = np.array([[1, 1, 1]], dtype=np.int64)
    centers = np.array([[0.5, 0.5, 0.5]], dtype=np.float64)
    dirs = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, -1.0, -1.0]], dtype=np.float64)
    field = np.full((2, 2, 2), 3.0, dtype=np.float64)
    width = np.full((2, 2, 2), 2.0, dtype=np.float64)

    static = compute_velocity_coherent_columns_healpix(
        mesh=mesh, tracer=tracer, candidate_idx=idx, cell_centers=centers, dirs=dirs,
        density_over_width=field, velocity_xyz=np.zeros((2, 2, 2, 3)), a_line=width,
    )
    unit = dirs / np.linalg.norm(dirs, axis=1)[:, None]
    pos = np.divide(1.0 - centers[0], unit, out=np.full_like(unit, np.inf), where=unit > 0.0)
    neg = np.divide(-1.0 - centers[0], unit, out=np.full_like(unit, np.inf), where=unit < 0.0)
    np.testing.assert_allclose(static[0], 3.0 * np.minimum(np.min(pos, axis=1), np.min(neg, axis=1)), rtol=1.0e-12)

    shifted = compute_velocity_coherent_columns_healpix(
        mesh=mesh, tracer=tracer, candidate_idx=idx, cell_centers=centers, dirs=dirs,
        density_over_width=field, velocity_xyz=np.full((2, 2, 2, 3), 8.0e6), a_line=width,
    )
    np.testing.assert_allclose(static, shifted, rtol=1.0e-12)

    # Line-of-sight offset suppresses by exp(-(dv/a)^2); orthogonal offset has zero effect.
    slab_tracer = SimpleNamespace(
        x_edges=np.array([0.0, 1.0, 2.0]), y_edges=np.array([0.0, 1.0]), z_edges=np.array([0.0, 1.0])
    )
    v_los = np.zeros((2, 1, 1, 3))
    v_los[1, 0, 0, 0] = 2.0
    v_orth = np.zeros((2, 1, 1, 3))
    v_orth[1, 0, 0, 1] = 1.0e8
    common = dict(
        mesh=mesh, tracer=slab_tracer, candidate_idx=np.array([[0, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[0.5, 0.5, 0.5]]), dirs=np.array([[1.0, 0.0, 0.0]]),
        density_over_width=np.ones((2, 1, 1)), a_line=np.ones((2, 1, 1)),
    )
    np.testing.assert_allclose(
        compute_velocity_coherent_columns_healpix(**common, velocity_xyz=v_los)[0, 0],
        0.5 + np.exp(-4.0),
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        compute_velocity_coherent_columns_healpix(**common, velocity_xyz=v_orth)[0, 0],
        1.5,
        rtol=1.0e-12,
    )


def test_cartesian_velocity_coherent_columns_exact_on_nonuniform_grid():
    """Cartesian velocity-coherent DDA integrates exact columns on stretched meshes."""
    tracer = SimpleNamespace(
        x_edges=np.array([0.0, 1.0, 4.0, 10.0], dtype=np.float64),
        y_edges=np.array([0.0, 2.0, 7.0], dtype=np.float64),
        z_edges=np.array([-1.0, 1.0, 5.0], dtype=np.float64),
    )
    shape = (3, 2, 2)
    field = np.broadcast_to(np.array([2.0, 5.0, 11.0])[:, None, None], shape).copy()
    cols = compute_velocity_coherent_columns_healpix(
        mesh=SimpleNamespace(coord_system="cartesian"),
        tracer=tracer,
        candidate_idx=np.array([[0, 0, 0], [2, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[0.5, 1.0, 0.0], [7.0, 1.0, 0.0]], dtype=np.float64),
        dirs=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.6, 0.8, 0.0]], dtype=np.float64),
        density_over_width=field,
        velocity_xyz=np.zeros(shape + (3,), dtype=np.float64),
        a_line=np.ones(shape, dtype=np.float64),
    )
    np.testing.assert_allclose(cols[0], [82.0, 1.0, 45.0], rtol=1.0e-13)
    np.testing.assert_allclose(cols[1, 1], 50.0, rtol=1.0e-13)


def test_cartesian_escape_probabilities_monotonic_off_resonance_and_shape_guard(make_cartesian_mesh):
    """Escape probabilities decrease with opacity, skip off-resonance cells, and reject line-first alpha0."""
    mesh = make_cartesian_mesh(nx=6, ny=6, nz=6, half_width_cm=1.0)
    tracer = CartesianHealpixRayTracer(mesh, nside=1)
    idx = np.array([[3, 3, 3]], dtype=np.int64)
    centers = tracer.cell_centers_xyz(idx)
    vel = np.zeros((6, 6, 6, 3))
    a_line = np.full((6, 6, 6), 1.0e5)

    betas = [
        float(
            compute_escape_probabilities_healpix(
                mesh=mesh, tracer=tracer, candidate_idx=idx, cell_centers=centers, dirs=tracer.dirs,
                alpha0_stack=np.full((6, 6, 6, 1), alpha), velocity_xyz=vel, a_line=a_line, max_ray_steps=400,
            )[0, 0]
        )
        for alpha in (0.0, 0.1, 1.0, 10.0)
    ]
    assert betas[0] == pytest.approx(1.0, rel=1e-12)
    assert betas[0] > betas[1] > betas[2] > betas[3] and betas[3] < 0.5

    # Reject line-first (nlin, n0, n1, n2) shape.
    with pytest.raises(ValueError, match="alpha0_stack must have shape"):
        compute_escape_probabilities_healpix(
            mesh=mesh, tracer=tracer, candidate_idx=idx, cell_centers=centers, dirs=tracer.dirs,
            alpha0_stack=np.ones((3, 6, 6, 6)), velocity_xyz=vel, a_line=a_line,
        )

    # Off-resonance neighbor contributes zero optical depth across all lines.
    slab = Mesh.cartesian(
        x=Axis(edges=Quantity([0.0, 1.0, 2.0], "cm")),
        y=Axis(edges=Quantity([0.0, 1.0], "cm")),
        z=Axis(edges=Quantity([0.0, 1.0], "cm")),
    )
    slab_tracer = CartesianHealpixRayTracer(slab, nside=1)
    alpha0 = np.zeros((2, 1, 1, 3))
    alpha0[0, 0, 0, :] = [0.4, 1.2, 3.0]
    alpha0[1, 0, 0, :] = 1.0e6
    v_slab = np.zeros((2, 1, 1, 3))
    v_slab[1, 0, 0, 0] = 1.0e4  # dv/a = 100 -> exp(-1e4) == 0
    beta = compute_escape_probabilities_healpix(
        mesh=slab, tracer=slab_tracer, candidate_idx=np.array([[0, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[0.5, 0.5, 0.5]]), dirs=np.array([[1.0, 0.0, 0.0]]),
        alpha0_stack=alpha0, velocity_xyz=v_slab, a_line=np.full((2, 1, 1), 100.0),
    )
    np.testing.assert_allclose(beta[0], [_beta_of_tau(2.0 * 0.5 * a) for a in (0.4, 1.2, 3.0)], rtol=1.0e-13)


def test_spherical_path_length_bulk_velocity_invariance_and_pole_continuity():
    # Tangential chord length on spherical shell.
    cols = compute_velocity_coherent_columns_healpix(
        mesh=SimpleNamespace(coord_system="spherical"),
        tracer=SimpleNamespace(
            r_edges=np.array([1.0, 2.0, 3.0]),
            theta_edges=np.array([0.5 * np.pi - 0.1, 0.5 * np.pi + 0.1]),
            phi_edges=np.array([0.0, 2.0 * np.pi]),
        ),
        candidate_idx=np.array([[0, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[-1.5, 0.0, 0.0]]),
        dirs=np.array([[0.0, 1.0, 0.0]]),
        density_over_width=np.ones((2, 1, 1)),
        velocity_xyz=np.zeros((2, 1, 1, 3)),
        a_line=np.ones((2, 1, 1)),
    )
    np.testing.assert_allclose(cols[0, 0], np.sqrt(3.0**2 - 1.5**2), rtol=1.0e-12)

    # Uniform Cartesian bulk velocity invariance on spherical mesh.
    tracer, _, _, _, idx, centers = _spherical_tracer_and_grid()
    dirs = np.array([[0.2, 1.0, -0.1], [-0.7, 0.3, 0.4], [0.1, -0.4, 0.8]])
    field = np.arange(1.0, 17.0).reshape(2, 2, 4)
    common = dict(
        mesh=SimpleNamespace(coord_system="spherical"), tracer=tracer, candidate_idx=idx,
        cell_centers=centers, dirs=dirs, density_over_width=field, a_line=np.full((2, 2, 4), 0.5),
    )
    static = compute_velocity_coherent_columns_healpix(**common, velocity_xyz=np.zeros((2, 2, 4, 3)))
    shifted = compute_velocity_coherent_columns_healpix(**common, velocity_xyz=np.full((2, 2, 4, 3), 8.0e6))
    np.testing.assert_allclose(static, shifted, rtol=1.0e-12)

    # Full-sphere poles (theta=0, pi) are coordinate poles, not vacuum exteriors.
    root2 = np.sqrt(2.0)
    pole_common = dict(
        mesh=SimpleNamespace(coord_system="spherical"),
        tracer=SimpleNamespace(
            r_edges=np.array([1.0, 10.0]), theta_edges=np.array([0.0, 0.5 * np.pi, np.pi]), phi_edges=np.array([0.0, 2.0 * np.pi])
        ),
        candidate_idx=np.array([[0, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[root2, 0.0, root2]]),
        dirs=np.array([[-1.0, 0.0, 0.0]]),
        alpha0_stack=np.ones((1, 2, 1, 1)),
        velocity_xyz=np.zeros((1, 2, 1, 3)),
        a_line=np.ones((1, 2, 1)),
    )
    b_vac = compute_escape_probabilities_healpix(**pole_common, spherical_theta_boundary="vacuum")[0, 0]
    b_ext = compute_escape_probabilities_healpix(**pole_common, spherical_theta_boundary="boundary_cell_to_rmax")[0, 0]
    assert b_vac == pytest.approx(b_ext, rel=1.0e-13)


@pytest.mark.parametrize("phi_edges", [np.array([-np.pi, np.pi]), np.array([0.0, 2.0 * np.pi])])
def test_spherical_inner_and_theta_boundary_modes_match_analytic_lengths(phi_edges):
    """Spherical inner-cavity and truncated-theta policies match exact analytic chord lengths."""
    mesh = SimpleNamespace(coord_system="spherical")
    inner_common = dict(
        mesh=mesh,
        tracer=SimpleNamespace(r_edges=np.array([1.0, 2.0, 3.0]), theta_edges=np.array([0.0, np.pi]), phi_edges=phi_edges),
        candidate_idx=np.array([[0, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[1.5, 0.0, 0.0]]),
        dirs=np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        density_over_width=np.ones((2, 1, 1)),
        velocity_xyz=np.zeros((2, 1, 1, 3)),
        a_line=np.ones((2, 1, 1)),
    )
    np.testing.assert_allclose(
        compute_velocity_coherent_columns_healpix(**inner_common, spherical_inner_boundary="stop")[0],
        [0.5, 1.5],
        rtol=1.0e-13,
    )
    np.testing.assert_allclose(
        compute_velocity_coherent_columns_healpix(**inner_common, spherical_inner_boundary="vacuum_cavity")[0],
        [2.5, 1.5],
        rtol=1.0e-9,
    )

    theta_common = dict(
        mesh=mesh,
        tracer=SimpleNamespace(
            r_edges=np.array([1.0, 10.0]), theta_edges=np.array([0.25 * np.pi, 0.75 * np.pi]), phi_edges=phi_edges
        ),
        candidate_idx=np.array([[0, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[2.0, 0.0, 0.0]]),
        dirs=np.array([[0.0, 0.0, 1.0]]),
        density_over_width=np.ones((1, 1, 1)),
        velocity_xyz=np.zeros((1, 1, 1, 3)),
        a_line=np.ones((1, 1, 1)),
    )
    np.testing.assert_allclose(
        compute_velocity_coherent_columns_healpix(**theta_common, spherical_theta_boundary="vacuum")[0, 0],
        2.0,
        rtol=1.0e-13,
    )
    np.testing.assert_allclose(
        compute_velocity_coherent_columns_healpix(**theta_common, spherical_theta_boundary="boundary_cell_to_rmax")[0, 0],
        np.sqrt(96.0),
        rtol=1.0e-13,
    )


@pytest.mark.parametrize(
    ("inner_name", "inner_code", "theta_name", "theta_code"),
    [("stop", 0, "vacuum", 0), ("vacuum_cavity", 1, "boundary_cell_to_rmax", 1)],
)
def test_direction_major_spherical_kernel_matches_reference_through_inner_cavity(
    inner_name, inner_code, theta_name, theta_code
):
    """Direction-major column kernel matches the multi-line reference kernel across boundary modes."""
    tracer, r_edges, theta_edges, phi_edges, idx, centers = _spherical_tracer_and_grid()
    dirs = np.array([[-0.75, -0.75, -1.06], [0.75, 0.75, 1.06], [-0.6, -0.7, -0.3], [0.0, 0.0, 1.0]])
    field = np.arange(1.0, 17.0).reshape(2, 2, 4)
    width = 0.4 + 0.02 * field
    velocity = np.stack([0.3 * field, -0.2 * field**2, np.sin(field)], axis=-1)

    optimized = compute_velocity_coherent_columns_healpix(
        mesh=SimpleNamespace(coord_system="spherical"), tracer=tracer, candidate_idx=idx,
        cell_centers=centers, dirs=dirs, density_over_width=field, velocity_xyz=velocity, a_line=width,
        spherical_inner_boundary=inner_name, spherical_theta_boundary=theta_name,
    )
    reference, _ = _integrate_velocity_coherent_spherical(
        idx, centers, _unit_directions(dirs), np.ascontiguousarray(field[..., None]),
        velocity, width, r_edges, theta_edges, phi_edges,
        np.cos(theta_edges), np.cos(phi_edges), np.sin(phi_edges),
        200_000, 0, inner_code, theta_code,
    )
    np.testing.assert_allclose(optimized, reference[:, :, 0], rtol=1.0e-13)


def test_ray_step_limit_warns_and_returns_truncated_result(caplog):
    shape = (3, 1, 1)
    beta = compute_escape_probabilities_healpix(
        mesh=SimpleNamespace(coord_system="cartesian"),
        tracer=SimpleNamespace(x_edges=np.array([0.0, 1.0, 2.0, 3.0]), y_edges=np.array([0.0, 1.0]), z_edges=np.array([0.0, 1.0])),
        candidate_idx=np.array([[0, 0, 0], [0, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]),
        dirs=np.array([[1.0, 0.0, 0.0]]),
        alpha0_stack=np.ones((*shape, 1)),
        velocity_xyz=np.zeros((*shape, 3)),
        a_line=np.ones(shape),
        max_ray_steps=1,
        chunk_size=1,
    )
    assert np.isfinite(beta).all()
    np.testing.assert_allclose(beta[:, 0], _beta_of_tau(2.0 * 0.5), rtol=1.0e-13)
    assert "max_ray_steps=1" in caplog.text


def test_escape_probability_recovers_exact_sobolev_lvg_limit():
    """Both Cartesian and spherical escape kernels recover exact Sobolev (1 - exp(-tau_sob)) / tau_sob."""
    a_val = 1.0
    grad_v = 1.0
    tau_sob_values = np.array([0.1, 1.0, 5.0, 20.0], dtype=np.float64)
    expected = (1.0 - np.exp(-tau_sob_values)) / tau_sob_values
    alpha0_values = tau_sob_values / (np.sqrt(np.pi) * a_val / grad_v)

    # 1D uniform-gradient Cartesian grid: v_x(x) = G * x around x = 0.
    nx = 101
    x_edges = np.linspace(-10.1, 10.1, nx + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    cart_mesh = SimpleNamespace(coord_system="cartesian")
    cart_tracer = SimpleNamespace(
        x_edges=x_edges,
        y_edges=np.array([0.0, 1.0]),
        z_edges=np.array([0.0, 1.0]),
    )
    v_cart = np.zeros((nx, 1, 1, 3), dtype=np.float64)
    v_cart[:, 0, 0, 0] = grad_v * x_centers
    alpha0_cart = np.broadcast_to(alpha0_values, (nx, 1, 1, tau_sob_values.size)).copy()
    beta_cart = compute_escape_probabilities_healpix(
        mesh=cart_mesh,
        tracer=cart_tracer,
        candidate_idx=np.array([[50, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[0.0, 0.5, 0.5]], dtype=np.float64),
        dirs=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        alpha0_stack=alpha0_cart,
        velocity_xyz=v_cart,
        a_line=np.full((nx, 1, 1), a_val),
    )
    np.testing.assert_allclose(beta_cart[0], expected, rtol=1.0e-8)

    # 1D uniform-gradient spherical shell along +x: v_r(r) = G * r around r = 20.1.
    nr = 101
    r_edges = np.linspace(10.0, 30.2, nr + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    sph_mesh = SimpleNamespace(coord_system="spherical")
    sph_tracer = SimpleNamespace(
        r_edges=r_edges,
        theta_edges=np.array([0.5 * np.pi - 0.1, 0.5 * np.pi + 0.1]),
        phi_edges=np.array([-0.1, 0.1]),
    )
    v_sph = np.zeros((nr, 1, 1, 3), dtype=np.float64)
    v_sph[:, 0, 0, 0] = grad_v * r_centers
    alpha0_sph = np.broadcast_to(alpha0_values, (nr, 1, 1, tau_sob_values.size)).copy()
    beta_sph = compute_escape_probabilities_healpix(
        mesh=sph_mesh,
        tracer=sph_tracer,
        candidate_idx=np.array([[50, 0, 0]], dtype=np.int64),
        cell_centers=np.array([[r_centers[50], 0.0, 0.0]], dtype=np.float64),
        dirs=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        alpha0_stack=alpha0_sph,
        velocity_xyz=v_sph,
        a_line=np.full((nr, 1, 1), a_val),
        spherical_inner_boundary="stop",
    )
    np.testing.assert_allclose(beta_sph[0], expected, rtol=1.0e-8)


def test_axisymmetric_2d_spherical_rotates_keplerian_velocity_and_matches_3d():
    """2D ``nphi == 1`` spherical integration rotates ``(vx, vy)`` with ray azimuth."""
    r_edges = np.linspace(1.0, 4.0, 13)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    theta_edges = np.array([0.45 * np.pi, 0.55 * np.pi])
    nphi_3d = 128
    phi_edges_3d = np.linspace(0.0, 2.0 * np.pi, nphi_3d + 1)
    phi_centers_3d = 0.5 * (phi_edges_3d[:-1] + phi_edges_3d[1:])

    v_k = 1.0 / np.sqrt(r_centers)
    a_val = 0.08 * v_k[:, None, None]

    # In 2D nphi=1, cell center is phi_c = pi, where e_phi = (0, -1, 0).
    v_2d = np.zeros((r_centers.size, 1, 1, 3), dtype=np.float64)
    v_2d[:, 0, 0, 1] = -v_k

    # In 3D, each wedge stores v_phi = v_k at its cell center phi_c.
    v_3d = np.zeros((r_centers.size, 1, nphi_3d, 3), dtype=np.float64)
    v_3d[:, 0, :, 0] = -v_k[:, None] * np.sin(phi_centers_3d)[None, :]
    v_3d[:, 0, :, 1] = v_k[:, None] * np.cos(phi_centers_3d)[None, :]

    sph_mesh = SimpleNamespace(coord_system="spherical")
    tracer_2d = SimpleNamespace(
        r_edges=r_edges,
        theta_edges=theta_edges,
        phi_edges=np.array([0.0, 2.0 * np.pi]),
    )
    tracer_3d = SimpleNamespace(
        r_edges=r_edges,
        theta_edges=theta_edges,
        phi_edges=phi_edges_3d,
    )

    ir0 = 4
    r0 = r_centers[ir0]
    phi0 = phi_centers_3d[0]
    center0 = np.array([[r0 * np.cos(phi0), r0 * np.sin(phi0), 0.0]], dtype=np.float64)
    dirs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.6, 0.8, 0.0],
            [-0.5, 0.7, 0.2],
            [-0.8, -0.5, 0.0],
        ],
        dtype=np.float64,
    )

    cols_2d = compute_velocity_coherent_columns_healpix(
        mesh=sph_mesh,
        tracer=tracer_2d,
        candidate_idx=np.array([[ir0, 0, 0]], dtype=np.int64),
        cell_centers=center0,
        dirs=dirs,
        density_over_width=np.ones((r_centers.size, 1, 1)),
        velocity_xyz=v_2d,
        a_line=a_val,
    )
    cols_3d = compute_velocity_coherent_columns_healpix(
        mesh=sph_mesh,
        tracer=tracer_3d,
        candidate_idx=np.array([[ir0, 0, 0]], dtype=np.int64),
        cell_centers=center0,
        dirs=dirs,
        density_over_width=np.ones((r_centers.size, 1, nphi_3d)),
        velocity_xyz=v_3d,
        a_line=np.broadcast_to(a_val, (r_centers.size, 1, nphi_3d)).copy(),
    )
    np.testing.assert_allclose(cols_2d, cols_3d, rtol=0.05)

    beta_2d = compute_escape_probabilities_healpix(
        mesh=sph_mesh,
        tracer=tracer_2d,
        candidate_idx=np.array([[ir0, 0, 0]], dtype=np.int64),
        cell_centers=center0,
        dirs=dirs,
        alpha0_stack=np.full((r_centers.size, 1, 1, 2), 2.0),
        velocity_xyz=v_2d,
        a_line=a_val,
    )
    beta_3d = compute_escape_probabilities_healpix(
        mesh=sph_mesh,
        tracer=tracer_3d,
        candidate_idx=np.array([[ir0, 0, 0]], dtype=np.int64),
        cell_centers=center0,
        dirs=dirs,
        alpha0_stack=np.full((r_centers.size, 1, nphi_3d, 2), 2.0),
        velocity_xyz=v_3d,
        a_line=np.broadcast_to(a_val, (r_centers.size, 1, nphi_3d)).copy(),
    )
    np.testing.assert_allclose(beta_2d, beta_3d, rtol=0.05)

    # Azimuthal rotation invariance of the 2D axisymmetric kernel.
    angle = 1.1
    c_rot, s_rot = np.cos(angle), np.sin(angle)
    rot_z = np.array([[c_rot, -s_rot, 0.0], [s_rot, c_rot, 0.0], [0.0, 0.0, 1.0]])
    center_rot = center0 @ rot_z.T
    dirs_rot = dirs @ rot_z.T
    cols_rot = compute_velocity_coherent_columns_healpix(
        mesh=sph_mesh,
        tracer=tracer_2d,
        candidate_idx=np.array([[ir0, 0, 0]], dtype=np.int64),
        cell_centers=center_rot,
        dirs=dirs_rot,
        density_over_width=np.ones((r_centers.size, 1, 1)),
        velocity_xyz=v_2d,
        a_line=a_val,
    )
    beta_rot = compute_escape_probabilities_healpix(
        mesh=sph_mesh,
        tracer=tracer_2d,
        candidate_idx=np.array([[ir0, 0, 0]], dtype=np.int64),
        cell_centers=center_rot,
        dirs=dirs_rot,
        alpha0_stack=np.full((r_centers.size, 1, 1, 2), 2.0),
        velocity_xyz=v_2d,
        a_line=a_val,
    )
    np.testing.assert_allclose(cols_rot, cols_2d, rtol=1.0e-11)
    np.testing.assert_allclose(beta_rot, beta_2d, rtol=1.0e-11)
