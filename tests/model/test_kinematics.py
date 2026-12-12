"""Analytic checks for physical velocity gradients on native 3D meshes.

The cases protect Cartesian derivatives, covariant spherical metric terms,
and directional tensor contraction. Larger CO-cooling comparisons live under
``validation/gow17_co_cooling_2d``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from diskbridge._units import Quantity
from diskbridge.model.coords import cartesian_from_spherical
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.model.profiles import compute_cell_volumes
from diskbridge.model.kinematics import (
    projected_velocity_gradient_s1,
    symmetric_velocity_gradient_s1,
)


def _rad(mesh: Mesh, **fields):
    gas = {
        name: SimpleNamespace(data=Quantity(np.asarray(value), "cm/s"))
        for name, value in fields.items()
    }
    return SimpleNamespace(model=SimpleNamespace(mesh=mesh, gas=gas))


def test_cartesian_homologous_expansion_is_isotropic():
    centers = np.linspace(-2.0, 2.0, 5)
    mesh = Mesh.cartesian(
        x=Axis(centers=Quantity(centers, "cm")),
        y=Axis(centers=Quantity(centers, "cm")),
        z=Axis(centers=Quantity(centers, "cm")),
    )
    x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
    expansion = 3.0e-7
    tensor = symmetric_velocity_gradient_s1(
        _rad(mesh, vx=expansion * x, vy=expansion * y, vz=expansion * z)
    )

    expected = np.zeros_like(tensor)
    expected[..., :3] = expansion
    np.testing.assert_allclose(tensor, expected, rtol=1.0e-13, atol=1.0e-20)

    directions = np.array([[1.0, 2.0, -3.0], [-1.0, 0.5, 0.25]])
    gradients = projected_velocity_gradient_s1(
        mesh,
        tensor,
        np.array([[1, 2, 3], [3, 1, 2]]),
        directions,
    )
    np.testing.assert_allclose(gradients, expansion, rtol=1.0e-13)


def test_cartesian_rigid_rotation_has_zero_symmetric_gradient():
    centers = np.linspace(-2.0, 2.0, 5)
    mesh = Mesh.cartesian(
        x=Axis(centers=Quantity(centers, "cm")),
        y=Axis(centers=Quantity(centers, "cm")),
        z=Axis(centers=Quantity(centers, "cm")),
    )
    x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
    omega = 2.0e-6
    tensor = symmetric_velocity_gradient_s1(
        _rad(mesh, vx=-omega * y, vy=omega * x, vz=np.zeros_like(z))
    )

    np.testing.assert_allclose(tensor, 0.0, atol=1.0e-20)


def test_cartesian_linear_shear_contracts_in_non_axis_direction():
    centers = np.linspace(-2.0, 2.0, 5)
    mesh = Mesh.cartesian(
        x=Axis(centers=Quantity(centers, "cm")),
        y=Axis(centers=Quantity(centers, "cm")),
        z=Axis(centers=Quantity(centers, "cm")),
    )
    x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
    shear = 4.0e-6
    tensor = symmetric_velocity_gradient_s1(
        _rad(mesh, vx=shear * y, vy=np.zeros_like(x), vz=np.zeros_like(z))
    )
    direction = np.array([[1.0, 1.0, 0.0]]) / np.sqrt(2.0)
    gradient = projected_velocity_gradient_s1(
        mesh, tensor, np.array([[2, 2, 2]]), direction
    )

    np.testing.assert_allclose(gradient[0, 0], 0.5 * shear, rtol=1.0e-13)


def test_spherical_homologous_expansion_includes_metric_terms():
    r = np.linspace(1.0, 4.0, 5)
    theta = np.linspace(0.35, np.pi - 0.35, 7)
    phi_edges = np.linspace(0.0, 2.0 * np.pi, 9)
    mesh = Mesh.spherical(
        r=Axis(centers=Quantity(r, "cm")),
        theta=Axis(centers=Quantity(theta, "rad")),
        phi=Axis(edges=Quantity(phi_edges, "rad")),
    )
    radius = r[:, None, None]
    shape = mesh.shape
    expansion = 5.0e-7
    vr = np.broadcast_to(expansion * radius, shape)
    zeros = np.zeros(shape)
    tensor = symmetric_velocity_gradient_s1(
        _rad(mesh, vr=vr, vtheta=zeros, vphi=zeros)
    )

    expected = np.zeros_like(tensor)
    expected[..., :3] = expansion
    np.testing.assert_allclose(tensor, expected, rtol=2.0e-13, atol=1.0e-20)


def test_spherical_uniform_cartesian_translation_cancels_covariant_terms():
    r = np.linspace(1.0, 4.0, 5)
    theta = np.linspace(0.3, np.pi - 0.3, 33)
    phi_edges = np.linspace(0.0, 2.0 * np.pi, 65)
    mesh = Mesh.spherical(
        r=Axis(centers=Quantity(r, "cm")),
        theta=Axis(centers=Quantity(theta, "rad")),
        phi=Axis(edges=Quantity(phi_edges, "rad")),
    )
    th = theta[None, :, None]
    ph = mesh.centers_f64("phi", "rad")[None, None, :]
    shape = mesh.shape
    speed = 2.0e5
    vr = np.broadcast_to(speed * np.sin(th) * np.cos(ph), shape)
    vt = np.broadcast_to(speed * np.cos(th) * np.cos(ph), shape)
    vp = np.broadcast_to(-speed * np.sin(ph), shape)
    tensor = symmetric_velocity_gradient_s1(
        _rad(mesh, vr=vr, vtheta=vt, vphi=vp)
    )

    # Centered angular finite differences converge to the exact zero tensor;
    # inspect interior theta cells to exclude the one-sided boundary stencil.
    scale = speed / r[0]
    assert np.max(np.abs(tensor[:, 2:-2])) < 5.0e-3 * scale


def test_spherical_keplerian_rotation_recovers_local_shear():
    """Covariant derivatives recover both Keplerian shear components."""

    r = np.geomspace(1.0, 100.0, 65)
    theta = np.linspace(0.3, np.pi - 0.3, 65)
    phi_edges = np.linspace(0.0, 2.0 * np.pi, 9)
    mesh = Mesh.spherical(
        r=Axis(centers=Quantity(r, "cm")),
        theta=Axis(centers=Quantity(theta, "rad")),
        phi=Axis(edges=Quantity(phi_edges, "rad")),
    )
    radius = r[:, None, None]
    angle = theta[None, :, None]
    shape = mesh.shape
    vphi = np.broadcast_to(
        4.0e5 / np.sqrt(radius * np.sin(angle)),
        shape,
    )
    zeros = np.zeros(shape)
    tensor = symmetric_velocity_gradient_s1(
        _rad(mesh, vr=zeros, vtheta=zeros, vphi=vphi)
    )

    expected_rphi = -0.75 * vphi / radius
    expected_thetaphi = -0.75 * vphi / radius / np.tan(angle)
    interior = (slice(2, -2), slice(2, -2), slice(None))
    np.testing.assert_allclose(
        tensor[interior + (4,)],
        expected_rphi[interior],
        rtol=3.0e-3,
        atol=0.0,
    )
    np.testing.assert_allclose(
        tensor[interior + (5,)],
        expected_thetaphi[interior],
        rtol=4.0e-3,
        atol=1.0e-8,
    )


def test_cartesian_from_spherical_uses_canonical_r_theta_phi_order():
    r = Quantity(np.array([2.0]), "cm")
    theta = Quantity(np.array([np.pi / 3.0]), "rad")
    phi = Quantity(np.array([np.pi / 2.0]), "rad")

    x, y, z = cartesian_from_spherical(r, theta, phi)

    np.testing.assert_allclose(x.to("cm").magnitude, [0.0], atol=1e-15)
    np.testing.assert_allclose(y.to("cm").magnitude, [np.sqrt(3.0)], rtol=1e-14)
    np.testing.assert_allclose(z.to("cm").magnitude, [1.0], rtol=1e-14)


def test_compute_cell_volumes_accepts_mesh_directly():
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.array([1.0, 2.0]), "cm")),
        theta=Axis(edges=Quantity(np.array([0.0, np.pi]), "rad")),
        phi=Axis(edges=Quantity(np.array([0.0, 2.0 * np.pi]), "rad")),
    )
    volumes = compute_cell_volumes(mesh)
    expected = (4.0 * np.pi / 3.0) * (2.0**3 - 1.0**3)
    np.testing.assert_allclose(volumes, [[[expected]]], rtol=1e-14)
