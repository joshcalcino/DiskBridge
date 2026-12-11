"""Tests for DiskBridge disk-mask weighting and connectivity contracts.

Uses synthetic spherical models to verify soft-cut bounds and complement
precision, smoothing-width controls, poloidal Mach limits, axis-support
orientation, cylindrical footpoints, and radial/vertical connectivity.
"""

from __future__ import annotations

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.model.coords import spherical_grids
from diskbridge.model.field import Field
from diskbridge.model.masking import (
    DiskFrameData,
    JoosCriterionData,
    _apply_connected_midplane_coherence,
    _apply_vertical_connectivity,
    _build_disk_weight,
    _compute_disk_orientation,
    _connectivity_gate,
    _cylindrical_midplane_support,
    _soft_cut_from_ratio,
)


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
    model = make_spherical_model(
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
    return model


def _make_frame(shape: tuple[int, int, int], *, radius=None, theta=None, phi=None) -> DiskFrameData:
    nr = shape[0]
    r = np.broadcast_to((np.arange(nr, dtype=float) + 0.5)[:, None, None], shape) if radius is None else radius
    zeros = np.zeros(shape, dtype=float)
    return DiskFrameData(
        k_hat=np.array([0.0, 0.0, 1.0]),
        R_d=r,
        z_d=zeros,
        vR_d=Quantity(zeros, "cm/s"),
        vphi_d=Quantity(zeros, "cm/s"),
        vz_d=Quantity(zeros, "cm/s"),
        theta_from_midplane=zeros if theta is None else theta,
        phi_d=phi,
    )


def test_soft_cut_threshold_monotonicity_and_high_score_complement():
    """Soft cut crosses 0.5 at q=1, increases monotonically, and keeps smooth high-score complements."""
    s = _soft_cut_from_ratio(np.array([0.5, 1.0, 2.0]), delta=0.20, floor=0.0)
    assert s[1] == pytest.approx(0.5)
    assert s[0] < s[1] < s[2]

    logits = np.array([8.0, 9.0, 10.0])
    score = _soft_cut_from_ratio(np.exp(0.20 * logits), delta=0.20, floor=1.0e-4)
    complement = 1.0 - score
    assert np.all((score > 0.0) & (score < 1.0)) and np.all(np.diff(score) > 0.0)
    np.testing.assert_allclose(complement, 1.0 / (1.0 + np.exp(logits)), rtol=1.0e-11)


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
    pure.set_mask_from_joos_disk(rho_core_min=Quantity(5e-25, "g/cm^3"), r_max_for_axis=Quantity(2.0, "cm"))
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


def test_transonic_poloidal_limit_rejects_fast_and_combined_poloidal_infall(make_spherical_model):
    """Supersonic poloidal flow (including combined subsonic vr + vtheta) must not seed disc weight."""
    # Combined radial + vertical speeds (0.09, 0.09) exceed cs=0.1 -> M_pol = sqrt(2)*0.9 > 1,
    # over full 2pi azimuth so vtheta cancels in L and stays poloidal in the disc frame.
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


def test_axis_support_radius_does_not_truncate_disk_weight(make_spherical_model):
    model = _make_disk_model(make_spherical_model, r_edges_cm=(1.0, 2.0, 3.0), density=0.2, pressure=0.01, vr=0.1, vphi=3.0)
    model.set_mask_from_joos_disk(rho_core_min=Quantity(0.1, "g/cm^3"), r_max_for_axis=Quantity(2.0, "cm"), weight_m0=0.5)
    assert np.any(model.gas["disk_weight"].data.magnitude[1] > 0.0)


def test_axis_radial_support_excludes_massive_outer_stream(make_spherical_model):
    """A distant transverse flow must not rotate an inner-disc axis."""
    model = make_spherical_model(
        r_edges_au=Quantity(np.array([1.0, 2.0, 10.0]), "cm").to("au").magnitude,
        theta_edges_rad=np.pi / 2.0 + np.array([-0.05, 0.05]),
        phi_edges_rad=np.array([-0.05, 0.05]),
    )
    r_grid, theta_grid, phi_grid = spherical_grids(
        model.mesh.centers("r"), model.mesh.centers("theta"), model.mesh.centers("phi")
    )
    shape = model.mesh.shape
    rho = Quantity(np.array([1.0, 100.0]).reshape(shape), "g/cm^3")
    dV = Quantity(np.ones(shape), "cm^3")
    vr = Quantity(np.zeros(shape), "cm/s")
    vphi = Quantity(np.array([1.0, 0.0]).reshape(shape), "cm/s")
    vtheta = Quantity(np.array([0.0, -10.0]).reshape(shape), "cm/s")

    inner_axis = _compute_disk_orientation(
        model, rho, dV, r_grid, theta_grid, phi_grid, vr, vphi, vtheta, Quantity(0.5, "g/cm^3"), Quantity(2.0, "cm")
    )
    full_axis = _compute_disk_orientation(
        model, rho, dV, r_grid, theta_grid, phi_grid, vr, vphi, vtheta, Quantity(0.5, "g/cm^3"), Quantity(10.0, "cm")
    )
    np.testing.assert_allclose(inner_axis, [0.0, 0.0, 1.0], atol=1e-12)
    assert abs(full_axis[1]) > 0.99

    with pytest.raises(ValueError, match="No cells satisfy"):
        _compute_disk_orientation(
            model, rho, dV, r_grid, theta_grid, phi_grid, vr, vphi, vtheta, Quantity(1.0e6, "g/cm^3"), Quantity(2.0, "cm")
        )
    with pytest.raises(ValueError, match="angular momentum is zero"):
        _compute_disk_orientation(
            model, rho, dV, r_grid, theta_grid, phi_grid, vr, Quantity(np.zeros(shape), "cm/s"),
            Quantity(np.zeros(shape), "cm/s"), Quantity(0.5, "g/cm^3"), Quantity(2.0, "cm"),
        )


def test_cylindrical_support_uses_the_cells_midplane_footpoint():
    """An elevated outer-shell cell connects to its inner cylindrical footpoint."""
    shape = (2, 3, 2)
    local = np.zeros(shape, dtype=float)
    local[0, 1, :], local[1, 1, :], local[1, 2, :] = 0.9, 0.1, 0.8
    radius = np.empty(shape, dtype=float)
    radius[0], radius[1], radius[1, 2, :] = 0.5, 1.5, 0.5
    frame = _make_frame(
        shape,
        radius=radius,
        theta=np.broadcast_to(np.array([-0.2, 0.0, 0.2])[None, :, None], shape),
        phi=np.broadcast_to(np.array([-0.5 * np.pi, 0.5 * np.pi])[None, None, :], shape),
    )
    valid = np.ones(shape, dtype=bool)
    r_edges = Quantity(np.array([0.0, 1.0, 2.0]), "cm")

    support = _cylindrical_midplane_support(local, frame, valid, r_edges)
    np.testing.assert_allclose(support[0], 0.9)
    np.testing.assert_allclose(support[1], 0.1)
    _, radial, _, _, _ = _apply_connected_midplane_coherence(
        _connectivity_gate(local, 0.5), support, frame, valid, r_edges, seed_min=0.5, floor=1e-4
    )
    np.testing.assert_allclose(np.minimum(local[1, 2], radial[1, 2]), 0.8)
    assert np.all(radial[1, 1] < 0.5)


def test_connected_coherence_rejects_narrow_streamer_and_detached_island():
    """Only radially connected, annularly coherent midplane gas remains disc."""
    nr, nphi = 16, 10
    shape = (nr, 1, nphi)
    support = np.zeros((nr, nphi), dtype=float)
    support[:6] = 0.9
    support[6:, 0] = 0.9
    support[8:11, 1] = 0.9

    coherent, radial, radial_support, coverage, coherence = _apply_connected_midplane_coherence(
        np.full(shape, 0.9), support, _make_frame(shape), np.ones(shape, dtype=bool),
        Quantity(np.arange(nr + 1, dtype=float), "cm"), seed_min=0.5, floor=1.0e-4,
    )
    np.testing.assert_allclose(radial_support[:6], 1.0)
    np.testing.assert_allclose(radial_support[6:, 0], 1.0)
    assert np.all(radial_support[8:11, 1] == 0.0) and np.all(radial[8:11, 0, 1] == 0.0)
    assert coverage[-1] == pytest.approx(0.1)
    assert np.all((coherence >= 0.0) & (coherence <= 1.0)) and np.all(np.diff(coherence) <= 0.0)
    assert coherence[-1] < 0.5 and np.all(coherent[-1, 0] < 0.5)


@pytest.mark.parametrize("support_value", [0.0, 0.5, 0.8, 1.0])
def test_connected_coherence_retains_a_full_coherent_annulus(support_value):
    """Full support admits pure disc without rounding up partial weights."""
    nr, nphi = 8, 6
    shape = (nr, 1, nphi)
    coherent, _, _, coverage, coherence = _apply_connected_midplane_coherence(
        np.full(shape, support_value), np.full((nr, nphi), support_value),
        _make_frame(shape), np.ones(shape, dtype=bool),
        Quantity(np.arange(nr + 1, dtype=float), "cm"), seed_min=0.5, floor=1.0e-4,
    )
    expected_gate = 0.0 if support_value == 0.0 else 1.0
    np.testing.assert_allclose(coverage, expected_gate)
    np.testing.assert_allclose(coherent, support_value)
    np.testing.assert_allclose(coherence, expected_gate, rtol=0.0, atol=2 * np.finfo(float).eps)


@pytest.mark.parametrize("direction", ["radial", "vertical"])
def test_connected_gates_preserve_passing_scores_and_taper_weak_links(direction):
    """Passing links leave local fractions intact; failing links attenuate smoothly."""
    shape = (12, 6, 8)
    frame = _make_frame(shape, theta=np.broadcast_to(np.linspace(-0.5, 0.5, 6)[None, :, None], shape))
    target = (11, 3, 0) if direction == "radial" else (11, 5, 0)
    sampled = []
    for link_score in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6):
        local = np.full(shape, 0.95)
        local[0] = 0.6
        if direction == "radial":
            local[5] = link_score
        else:
            local[:, 4] = link_score
        criteria = JoosCriterionData(valid=np.ones(shape, dtype=bool), q_pol=(local / (1 - local)) ** 0.2, q_rot=np.full(shape, 1e6))
        weight = _build_disk_weight(
            criteria, frame, soft_delta=0.2, weight_m0=0.5, weight_floor=1e-4,
            r_edges=Quantity(np.arange(13), "cm"), theta_edges=np.linspace(-0.6, 0.6, 7),
        )
        assert np.all(weight <= local + 1e-12)
        sampled.append(weight[target])
        if link_score >= 0.5:
            np.testing.assert_allclose(weight, local, rtol=1e-7, atol=1e-7)
    assert sampled[0] == 0.0 and sampled[-1] == pytest.approx(0.95)
    assert 0.0 < sampled[1] < sampled[2] < sampled[3] < sampled[4]


def test_vertical_connectivity_rejects_reentry_on_each_side():
    """A failed layer blocks re-entry without erasing the opposite side."""
    shape = (1, 6, 4)
    values = np.zeros(shape, dtype=float)
    values[:, 2:4, :], values[:, :2, :], values[:, 4:, 0], values[:, 5, 1] = 0.9, 0.8, 0.9, 0.9
    frame = _make_frame(
        shape,
        radius=np.full(shape, 0.5),
        theta=np.broadcast_to(np.array([-1.25, -0.75, -0.25, 0.25, 0.75, 1.25])[None, :, None], shape),
    )
    vertical, support = _apply_vertical_connectivity(
        values, frame, np.ones(shape, dtype=bool), Quantity(np.array([0.0, 1.0]), "cm"), np.linspace(-1.5, 1.5, 7), floor=1.0e-4
    )
    assert support[0, 5, 1] == 0.0 and vertical[0, 5, 1] == 0.0
    assert vertical[0, 5, 0] == pytest.approx(0.9) and np.allclose(vertical[0, 0], 0.8)
