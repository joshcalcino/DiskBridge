"""Tests for DiskBridge disk-mask weighting and connectivity contracts.

Uses synthetic spherical models via `Model.set_mask_from_joos_disk()` to verify
smoothing-width controls, fractional/pure disc weight bounds and axis alignment,
transonic poloidal Mach limits, axis radial-support exclusion without weight
truncation, error guards, and radial connectivity rejection of detached rings.
"""

from __future__ import annotations

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.model.field import Field


def _make_disk_model(
    make_spherical_model,
    *,
    r_edges_cm=(1.0, 2.0),
    theta_offsets=(-0.2, -0.1, 0.0, 0.1, 0.2),
    phi_edges=(0.0, 1.0),
    density=1.0e-24,
    pressure=1.0e-26,
    vr=0.01,
    vphi=1.0,
    vtheta=0.0,
):
    return make_spherical_model(
        r_edges_au=Quantity(np.asarray(r_edges_cm, dtype=float), "cm").to("au").magnitude,
        theta_edges_rad=np.pi / 2.0 + np.asarray(theta_offsets, dtype=float),
        phi_edges_rad=np.asarray(phi_edges, dtype=float),
        gas_fields={
            "density": (density, "g/cm^3"),
            "pressure": (pressure, "dyn/cm^2"),
            "vr": (vr, "cm/s"),
            "vphi": (vphi, "cm/s"),
            "vtheta": (vtheta, "cm/s"),
        },
    )


def test_zero_smoothing_widths_preserve_local_inflow(make_spherical_model):
    """A cell with supersonic inflow retains its local score when smoothing widths are zero."""
    model = _make_disk_model(make_spherical_model)
    vr = np.full(model.mesh.shape, -0.01)
    vr[0, 0, 0] = -0.12
    model.gas_register("vr", Field("vr", Quantity(vr, "cm/s"), model.mesh.axis_names()))
    kwargs = {"rho_core_min": Quantity(1e-25, "g/cm^3"), "r_max_for_axis": Quantity(2.0, "cm")}

    model.set_mask_from_joos_disk(**kwargs)
    assert model.gas["disk_weight"].data.magnitude[0, 0, 0] > 0.5

    model.set_mask_from_joos_disk(**kwargs, kinematic_smoothing_bins=(0.0, 0.0, 0.0))
    weight = model.gas["disk_weight"]
    assert weight.data.magnitude[0, 0, 0] < 0.5
    assert weight.data.magnitude[0, 1, 0] > 0.5
    assert weight.attrs["kinematic_smoothing_bins"] == (0.0, 0.0, 0.0)


def test_connected_mask_produces_fractional_and_nearly_pure_disc_weights(make_spherical_model):
    """Connected weights stay in [0, 1], allow nearly pure disc, and align disk_weight/disk_mask axes."""
    pure = _make_disk_model(make_spherical_model)
    pure.set_mask_from_joos_disk(
        rho_core_min=Quantity(5e-25, "g/cm^3"), r_max_for_axis=Quantity(2.0, "cm")
    )
    w_pure = pure.gas["disk_weight"].data.magnitude
    assert w_pure.max() > 0.999 and np.all((w_pure >= 0.0) & (w_pure <= 1.0))

    rho = np.array([0.12, 0.20, 0.20, 0.12]).reshape(1, 4, 1)
    soft = _make_disk_model(make_spherical_model, density=rho, pressure=0.01, vr=0.1, vphi=3.0)
    soft.set_mask_from_joos_disk(
        rho_core_min=Quantity(0.1, "g/cm^3"),
        r_max_for_axis=Quantity(2.0, "cm"),
        soft_delta={"mach": 0.20, "rot": 0.20},
        weight_m0=0.50,
        weight_floor=1e-4,
    )
    w = soft.gas["disk_weight"].data.to("dimensionless").magnitude
    assert np.nanmin(w) >= 0.0 and np.nanmax(w) <= 1.0 and np.any((w > 0.0) & (w < 1.0))
    np.testing.assert_allclose(
        soft.gas["disk_weight"].attrs["disk_axis_cartesian"],
        soft.gas["disk_mask"].attrs["disk_axis_cartesian"],
    )


def test_transonic_poloidal_limit_rejects_combined_poloidal_infall(make_spherical_model):
    """Combined subsonic vr + vtheta exceeding cs (M_pol > 1) must not seed disc weight."""
    model = _make_disk_model(
        make_spherical_model,
        phi_edges=np.linspace(0.0, 2.0 * np.pi, 5),
        density=1.0,
        pressure=0.01,
        vr=0.09,
        vtheta=0.09,
        vphi=1.0,
    )
    common = {
        "rho_core_min": Quantity(0.1, "g/cm^3"),
        "r_max_for_axis": Quantity(2.0, "cm"),
        "weight_m0": 0.50,
        "weight_floor": 1.0e-4,
    }
    model.set_mask_from_joos_disk(max_poloidal_mach=10.0, **common)
    loose = model.gas["disk_weight"].data.to("dimensionless").magnitude.copy()
    model.set_mask_from_joos_disk(max_poloidal_mach=1.0, **common)
    strict = model.gas["disk_weight"].data.to("dimensionless").magnitude
    assert np.any(loose > 0.0) and np.all(strict == 0.0) and np.all(strict <= loose)


def test_axis_radial_support_excludes_outer_stream_without_truncating_disk(make_spherical_model):
    """r_max_for_axis isolates inner-disc orientation without truncating outer disc weight."""
    extended = _make_disk_model(
        make_spherical_model, r_edges_cm=(1.0, 2.0, 3.0), density=0.2, pressure=0.01, vr=0.1, vphi=3.0
    )
    extended.set_mask_from_joos_disk(
        rho_core_min=Quantity(0.1, "g/cm^3"), r_max_for_axis=Quantity(2.0, "cm"), weight_m0=0.5
    )
    assert np.any(extended.gas["disk_weight"].data.magnitude[1] > 0.0)

    # Massive transverse outer stream tilts the axis only when included inside r_max_for_axis.
    stream = _make_disk_model(
        make_spherical_model,
        r_edges_cm=(1.0, 2.0, 10.0),
        theta_offsets=(-0.1, 0.0, 0.1),
        phi_edges=(-0.05, 0.05),
        density=np.broadcast_to(np.array([1.0, 100.0])[:, None, None], (2, 2, 1)).copy(),
        pressure=0.01,
        vr=0.0,
        vphi=np.broadcast_to(np.array([1.0, 0.0])[:, None, None], (2, 2, 1)).copy(),
        vtheta=np.broadcast_to(np.array([0.0, -10.0])[:, None, None], (2, 2, 1)).copy(),
    )
    stream.set_mask_from_joos_disk(
        rho_core_min=Quantity(0.5, "g/cm^3"), r_max_for_axis=Quantity(2.0, "cm")
    )
    np.testing.assert_allclose(
        stream.gas["disk_weight"].attrs["disk_axis_cartesian"], [0.0, 0.0, 1.0], atol=1e-12
    )
    stream.set_mask_from_joos_disk(
        rho_core_min=Quantity(0.5, "g/cm^3"), r_max_for_axis=Quantity(10.0, "cm")
    )
    assert abs(stream.gas["disk_weight"].attrs["disk_axis_cartesian"][1]) > 0.99

    with pytest.raises(ValueError, match="No cells satisfy"):
        stream.set_mask_from_joos_disk(
            rho_core_min=Quantity(1.0e6, "g/cm^3"), r_max_for_axis=Quantity(2.0, "cm")
        )
    zero_l = _make_disk_model(make_spherical_model, vr=0.0, vphi=0.0, vtheta=0.0)
    with pytest.raises(ValueError, match="angular momentum is zero"):
        zero_l.set_mask_from_joos_disk(
            rho_core_min=Quantity(1e-25, "g/cm^3"), r_max_for_axis=Quantity(2.0, "cm")
        )


def test_connected_mask_rejects_detached_outer_ring(make_spherical_model):
    """Radial connectivity rejects a rotating outer ring separated by a non-disc inflow gap."""
    nr, ntheta, nphi = 8, 4, 6
    shape = (nr, ntheta, nphi)
    vr = np.full(shape, 0.01)
    vphi = np.full(shape, 3.0)
    # Shells 3..4 form a non-rotating supersonic inflow gap blocking radial connectivity.
    vr[3:5] = -2.0
    vphi[3:5] = 0.0

    model = _make_disk_model(
        make_spherical_model,
        r_edges_cm=np.arange(1.0, nr + 2.0),
        theta_offsets=(-0.2, -0.1, 0.0, 0.1, 0.2),
        phi_edges=np.linspace(0.0, 2.0 * np.pi, nphi + 1),
        density=1.0,
        pressure=0.01,
        vr=vr,
        vphi=vphi,
    )
    model.set_mask_from_joos_disk(
        rho_core_min=Quantity(0.1, "g/cm^3"),
        r_max_for_axis=Quantity(4.0, "cm"),
        kinematic_smoothing_bins=(0.0, 0.0, 0.0),
        weight_m0=0.5,
        weight_floor=1e-4,
    )
    w = model.gas["disk_weight"].data.magnitude
    assert np.all(w[:3, 1:3, :] > 0.5)
    assert np.all(w[3:5] == 0.0)
    assert np.all(w[5:] == 0.0)
