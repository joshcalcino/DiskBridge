"""Protect pure NumPy/Pint slice and profile extraction on synthetic meshes.

Uses tiny synthetic spherical and Cartesian ``Model`` fixtures to verify
coordinate projections, Pint unit conversions, azimuthal reductions, and
radial/vertical profile extraction without invoking Matplotlib.
"""

from __future__ import annotations

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.model.core import Model, SubModel
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.visualization.extract import (
    midplane_slice,
    phi_average,
    radial_profile,
    resolve_field,
    slice_cartesian,
    slice_phi,
    vertical_profile,
)


def _spherical_model() -> Model:
    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.array([10.0, 50.0, 200.0, 500.0]), "au")),
        theta=Axis(edges=Quantity(np.linspace(0.3, np.pi - 0.3, 6), "radian")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "radian")),
    )
    model.coord_system = model.mesh.coord_system
    model.gas = SubModel(model)

    r_c = model.mesh.centers("r").to("au").magnitude[:, None, None]
    t_c = model.mesh.centers("theta").to("radian").magnitude[None, :, None]
    p_c = model.mesh.centers("phi").to("radian").magnitude[None, None, :]

    density = 1.0e-15 * (r_c / 100.0) ** (-1.0) * (1.0 + 0.1 * np.cos(p_c)) * np.ones_like(t_c)
    tgas = 100.0 * (r_c / 100.0) ** (-0.5) * np.ones_like(t_c) * np.ones_like(p_c)
    weight = np.where(np.abs(np.cos(t_c)) < 0.4, 1.0, 0.0) * np.ones_like(r_c) * np.ones_like(p_c)

    axes = model.mesh.axis_names()
    model.gas_register("density", Field("density", Quantity(density, "g/cm^3"), axes))
    model.gas_register("gas_temperature", Field("gas_temperature", Quantity(tgas, "K"), axes))
    model.gas_register("disk_weight", Field("disk_weight", Quantity(weight, "dimensionless"), axes))
    return model


def _cartesian_model() -> Model:
    model = Model()
    edges = Quantity(np.array([-100.0, 0.0, 100.0]), "au")
    model.mesh = Mesh.cartesian(x=Axis(edges=edges), y=Axis(edges=edges), z=Axis(edges=edges))
    model.coord_system = model.mesh.coord_system
    model.gas = SubModel(model)
    vals = np.arange(1, 9, dtype=float).reshape(2, 2, 2)
    model.gas_register("density", Field("density", Quantity(vals, "g/cm^3"), model.mesh.axis_names()))
    return model


@pytest.mark.parametrize("coords", ["R-z", "r-z/r", "R-z/R", "log-spherical"])
def test_phi_average_spherical_projections_and_unit_conversion(coords: str) -> None:
    model = _spherical_model()
    slc = phi_average(model, "density", coords=coords, length_unit="au", unit="kg/m^3")

    assert slc.values.shape == (3, 5)
    assert slc.x.shape == (3, 5)
    assert slc.y.shape == (3, 5)
    assert slc.coords == coords
    assert np.all(np.isfinite(slc.x_edges))
    assert np.all(np.isfinite(slc.y_edges))

    if coords == "r-z/r":
        assert slc.x_edges.shape == (4,)
        assert slc.y_edges.shape == (6,)
        assert np.all(np.diff(slc.y_edges) > 0.0)
    else:
        assert slc.x_edges.shape == (4, 6)
        assert slc.y_edges.shape == (4, 6)

    # 1 g/cm^3 == 1000 kg/m^3; azimuth average of cos(phi) over uniform grid is 0.
    r_c = model.mesh.centers("r").to("au").magnitude
    expected_kg_m3 = 1000.0 * 1.0e-15 * (r_c / 100.0) ** (-1.0)
    np.testing.assert_allclose(slc.values[:, 2], expected_kg_m3, rtol=1e-12)


def test_phi_average_weighted_and_slice_phi_with_pint_angle() -> None:
    model = _spherical_model()
    weighted = phi_average(model, "gas_temperature", weight="density")
    unweighted = phi_average(model, "gas_temperature")
    # gas_temperature is axisymmetric so weighted == unweighted
    np.testing.assert_allclose(weighted.values, unweighted.values, rtol=1e-13)

    slc_deg = slice_phi(model, "density", phi=Quantity(180.0, "deg"))
    slc_rad = slice_phi(model, "density", phi=np.pi)
    np.testing.assert_allclose(slc_deg.values, slc_rad.values, rtol=0.0, atol=0.0)


def test_midplane_and_cartesian_slices() -> None:
    sph = _spherical_model()
    mid = midplane_slice(sph, "density", length_unit="au")
    assert mid.values.shape == (3, 4)
    assert mid.x_edges.shape == (4, 5)
    assert mid.y_edges.shape == (4, 5)
    assert mid.coords == "xy"

    cart = _cartesian_model()
    c_mid = midplane_slice(cart, "density")
    c_xz = slice_cartesian(cart, "density", plane="xz", coord=Quantity(-50.0, "au"))
    assert c_mid.values.shape == (2, 2)
    assert c_xz.values.shape == (2, 2)
    assert c_xz.coords == "xz"


def test_radial_and_vertical_profiles_preserve_physical_scaling() -> None:
    model = _spherical_model()
    prof_mid = radial_profile(model, "gas_temperature", mode="midplane")
    prof_vol = radial_profile(model, "gas_temperature", mode="volume_mean")
    prof_sig = radial_profile(model, "density", mode="surface_density", unit="g/cm^2")

    np.testing.assert_allclose(prof_mid.values, prof_vol.values, rtol=1e-12)
    assert prof_sig.unit == "g / cm ** 2" or "g" in prof_sig.unit
    assert np.all(prof_sig.values > 0.0)

    # Vertical cut at cylindrical R=100 au should match exact radial interpolation at midplane.
    vprof = vertical_profile(model, "gas_temperature", radius=Quantity(100.0, "au"), z_coords="z/R")
    assert np.all(np.diff(vprof.coord) >= 0.0)
    mid_idx = int(np.argmin(np.abs(vprof.coord)))
    assert np.isfinite(vprof.values[mid_idx])
    expected_mid = float(np.interp(100.0, prof_mid.coord, prof_mid.values))
    assert vprof.values[mid_idx] == pytest.approx(expected_mid, rel=1e-12)


def test_resolve_field_supports_gas_and_missing_key_error() -> None:
    model = _spherical_model()
    field_obj, name = resolve_field(model, "density")
    assert name == "density"
    assert field_obj is model.gas["density"]
    with pytest.raises(KeyError):
        resolve_field(model, "nonexistent_field")
