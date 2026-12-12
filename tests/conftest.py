"""Shared pytest fixtures for tiny synthetic DiskBridge meshes and models."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.model.core import Model, SubModel
from diskbridge.model.dust import Dust
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh


def _build_spherical_mesh(
    nr: int = 4,
    ntheta: int = 4,
    nphi: int = 2,
    *,
    r_edges_au: np.ndarray | None = None,
    theta_edges_rad: np.ndarray | None = None,
    phi_edges_rad: np.ndarray | None = None,
) -> Mesh:
    r_e = (
        np.geomspace(1.0, 100.0, nr + 1)
        if r_edges_au is None
        else np.asarray(r_edges_au, dtype=np.float64)
    )
    t_e = (
        np.linspace(0.25 * np.pi, 0.75 * np.pi, ntheta + 1)
        if theta_edges_rad is None
        else np.asarray(theta_edges_rad, dtype=np.float64)
    )
    p_e = (
        np.linspace(0.0, 2.0 * np.pi, nphi + 1)
        if phi_edges_rad is None
        else np.asarray(phi_edges_rad, dtype=np.float64)
    )
    return Mesh.spherical(
        r=Axis(edges=Quantity(r_e, "au")),
        theta=Axis(edges=Quantity(t_e, "radian")),
        phi=Axis(edges=Quantity(p_e, "radian")),
    )


def _build_cartesian_mesh(
    nx: int = 3,
    ny: int = 3,
    nz: int = 3,
    *,
    half_width_cm: float = 1.0,
) -> Mesh:
    return Mesh.cartesian(
        x=Axis(edges=Quantity(np.linspace(-half_width_cm, half_width_cm, nx + 1), "cm")),
        y=Axis(edges=Quantity(np.linspace(-half_width_cm, half_width_cm, ny + 1), "cm")),
        z=Axis(edges=Quantity(np.linspace(-half_width_cm, half_width_cm, nz + 1), "cm")),
    )


def _build_model(
    mesh: Mesh,
    *,
    with_dust: bool = False,
    gas_fields: dict[str, tuple[np.ndarray | float, str]] | None = None,
) -> Model:
    model = Model()
    model.mesh = mesh
    model.coord_system = mesh.coord_system
    model.gas = SubModel(model)
    if with_dust:
        model.dust = Dust(model)
    if gas_fields:
        shape = mesh.shape
        axis_order = mesh.axis_names()
        for name, (values, unit) in gas_fields.items():
            arr = (
                np.full(shape, float(values), dtype=np.float64)
                if np.ndim(values) == 0
                else np.asarray(values, dtype=np.float64)
            )
            model.gas_register(
                name,
                Field(
                    quantity=name,
                    data=Quantity(arr, unit),
                    axis_order=axis_order,
                ),
            )
    return model


@pytest.fixture
def make_cartesian_mesh() -> Callable[..., Mesh]:
    """Return a factory for small synthetic uniform Cartesian meshes."""
    return _build_cartesian_mesh


@pytest.fixture
def make_spherical_model() -> Callable[..., Model]:
    """Return a factory for small synthetic spherical Models."""

    def _factory(
        nr: int = 4,
        ntheta: int = 4,
        nphi: int = 2,
        *,
        r_edges_au: np.ndarray | None = None,
        theta_edges_rad: np.ndarray | None = None,
        phi_edges_rad: np.ndarray | None = None,
        with_dust: bool = False,
        gas_fields: dict[str, tuple[np.ndarray | float, str]] | None = None,
    ) -> Model:
        mesh = _build_spherical_mesh(
            nr=nr,
            ntheta=ntheta,
            nphi=nphi,
            r_edges_au=r_edges_au,
            theta_edges_rad=theta_edges_rad,
            phi_edges_rad=phi_edges_rad,
        )
        return _build_model(mesh, with_dust=with_dust, gas_fields=gas_fields)

    return _factory


@pytest.fixture
def make_cartesian_model() -> Callable[..., Model]:
    """Return a factory for small synthetic Cartesian Models."""

    def _factory(
        nx: int = 3,
        ny: int = 3,
        nz: int = 3,
        *,
        half_width_cm: float = 1.0,
        with_dust: bool = False,
        gas_fields: dict[str, tuple[np.ndarray | float, str]] | None = None,
    ) -> Model:
        mesh = _build_cartesian_mesh(nx=nx, ny=ny, nz=nz, half_width_cm=half_width_cm)
        return _build_model(mesh, with_dust=with_dust, gas_fields=gas_fields)

    return _factory


@pytest.fixture
def spherical_cell_volumes() -> Callable[[Mesh], np.ndarray]:
    """Return spherical cell volumes ``(nr, ntheta, nphi)`` in cm^3."""

    def _volumes(mesh: Mesh) -> np.ndarray:
        r_edges = mesh.edges_f64("r", "cm")
        t_edges = mesh.edges_f64("theta", "radian")
        p_edges = mesh.edges_f64("phi", "radian")
        dr3 = (r_edges[1:] ** 3 - r_edges[:-1] ** 3) / 3.0
        dcos = np.cos(t_edges[:-1]) - np.cos(t_edges[1:])
        dphi = np.diff(p_edges)
        return dr3[:, None, None] * dcos[None, :, None] * dphi[None, None, :]

    return _volumes
