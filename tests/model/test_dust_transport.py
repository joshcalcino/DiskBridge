"""Tests for conservative radial dust transport and parameterized radial a_max."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erfc

from diskbridge import DustOpacity
from diskbridge._units import Quantity, units
from diskbridge.model.dust_transport import (
    _smooth_radial_amax_distribution,
    apply_radial_amax,
    apply_radial_dust_transport,
    build_smoothed_radial_gas_background,
    dust_diffusivity,
    evolve_radial_surface_density,
    pressure_drift_velocity,
)
from diskbridge.model.field import Field


def _transport_inputs(n: int = 8):
    edges = Quantity(np.linspace(1.0, 9.0, n + 1), "au")
    sigma_d = Quantity(np.linspace(1.0, 2.0, n), "g/cm^2")
    sigma_g = Quantity(np.full(n, 100.0), "g/cm^2")
    return edges, sigma_d, sigma_g


def _make_disc_model(
    make_spherical_model,
    *,
    r_edges_au,
    theta_offsets,
    phi_edges=(0.0, np.pi, 2.0 * np.pi),
    density_scale=1.0e-14,
    t0=120.0,
    angular_pattern=None,
    weight=1.0,
    disk_axis=(0.0, 0.0, 1.0),
    mstar_msun=1.0,
):
    model = make_spherical_model(
        r_edges_au=np.asarray(r_edges_au, dtype=float),
        theta_edges_rad=np.pi / 2.0 + np.asarray(theta_offsets, dtype=float),
        phi_edges_rad=np.asarray(phi_edges, dtype=float),
        with_dust=True,
    )
    model.variables["mstar"] = Quantity(mstar_msun, "solar_mass")
    shape, axes = model.mesh.shape, model.mesh.axis_names()
    radius = model.mesh.centers("r").to("au").magnitude
    density = density_scale * (radius / radius[0])[:, None, None] ** -2.0 * np.ones((1, shape[1], shape[2]))
    if angular_pattern is not None:
        density *= np.asarray(angular_pattern)[None, None, :]
    temperature = t0 * (radius / radius[0])[:, None, None] ** -0.5 * np.ones((1, shape[1], shape[2]))
    pressure = (Quantity(density, "g/cm^3") * units("k_B") * Quantity(temperature, "K") / (2.35 * units("m_H"))).to("dyn/cm^2")
    for name, data in (
        ("density", Quantity(density, "g/cm^3")),
        ("temperature", Quantity(temperature, "K")),
        ("pressure", pressure),
    ):
        model.gas_register(name, Field(name, data, axes))
    w_arr = np.full(shape, float(weight)) if np.ndim(weight) == 0 else np.asarray(weight, dtype=float)
    model.gas_register(
        "disk_weight",
        Field(
            "disk_weight",
            Quantity(w_arr, "dimensionless"),
            axes,
            attrs={"disk_axis_cartesian": disk_axis, "weight_m0": 0.5, "weight_floor": 1.0e-4},
        ),
    )
    return model


def test_smoothed_gas_background_preserves_power_law_and_removes_pressure_traps():
    radius = Quantity(np.geomspace(1.0, 100.0, 41), "au")
    r_au = radius.to("au").magnitude
    sigma = Quantity(100.0 * r_au**-1.5, "g/cm^2")
    temperature = Quantity(200.0 * r_au**-0.5, "K")
    pressure = Quantity(1.0e-4 * r_au**-2.5, "dyn/cm^2")

    bg = build_smoothed_radial_gas_background(radius, sigma, temperature, pressure, mean_molecular_weight=2.35, smoothing_bins=1)
    np.testing.assert_allclose(bg.surface_density.magnitude, sigma.magnitude)
    np.testing.assert_allclose(bg.pressure.magnitude, pressure.magnitude)
    np.testing.assert_allclose(bg.pressure_log_gradient, -2.5)
    ideal_p = (bg.midplane_density * units("k_B") * bg.temperature / (2.35 * units("m_H"))).to("dyn/cm^2")
    np.testing.assert_allclose(ideal_p.magnitude, bg.pressure.magnitude)

    # Pressure bump + outer cliff are smoothed into monotonic inward drift within gradient bounds.
    r2 = Quantity(np.geomspace(10.0, 1_000.0, 61), "au")
    r2_au = r2.to("au").magnitude
    s2 = 30.0 * (r2_au / 10.0) ** -1.5
    p2 = 1.0e-5 * (r2_au / 10.0) ** -2.5
    s2[35:39] *= 5.0
    p2[35:39] *= 20.0
    p2[50:] *= 1.0e-8
    bg2 = build_smoothed_radial_gas_background(
        r2, Quantity(s2, "g/cm^2"), Quantity(100.0 * (r2_au / 10.0) ** -0.4, "K"), Quantity(p2, "dyn/cm^2"),
        mean_molecular_weight=2.35, smoothing_bins=7, pressure_log_gradient_bounds=(-4.0, -0.2),
    )
    assert np.all(np.diff(bg2.pressure.magnitude) < 0.0)
    assert np.all(np.diff(bg2.surface_density.magnitude) <= 0.0)
    assert -4.0 <= np.min(bg2.pressure_log_gradient) and np.max(bg2.pressure_log_gradient) <= -0.2
    drift = pressure_drift_velocity(
        np.full(r2_au.shape, 0.1), Quantity(np.full(r2_au.shape, 1.0e5), "cm/s"),
        Quantity(np.full(r2_au.shape, 1.0e6), "cm/s"), bg2.pressure_log_gradient,
    )
    assert np.all(drift.magnitude < 0.0)


def test_pressure_drift_peaks_at_stokes_one_and_diffusivity_decreases():
    vel = pressure_drift_velocity(
        np.array([0.1, 1.0, 10.0]), Quantity(np.full(3, 1.0e5), "cm/s"),
        Quantity(np.full(3, 1.0e6), "cm/s"), np.full(3, -2.0),
    ).to("cm/s").magnitude
    assert np.all(vel < 0.0) and abs(vel[1]) > abs(vel[0]) and np.isclose(vel[0], vel[2])

    diff = dust_diffusivity(
        1.0e-3, Quantity(np.ones(3), "cm/s"), Quantity(np.ones(3), "cm"), np.array([0.0, 1.0, 10.0])
    ).to("cm^2/s").magnitude
    assert np.all(np.diff(diff) < 0.0)


def test_smooth_radial_amax_is_bounded_and_locally_normalized():
    """The smooth cutoff follows analytic a_max, conserves local sum, and depletes large grains."""
    radius = np.array([0.0, 100.0, 250.0, 500.0])
    sizes = np.array([10.0, 100.0, 1_000.0])
    radial_amax, retention, fractions = _smooth_radial_amax_distribution(
        radius, sizes, np.array([0.2, 0.3, 0.5]),
        minimum_grain_size=1.0, maximum_grain_size=1_000.0,
        reference_amax=100.0, reference_radius=250.0, radial_exponent=2.0, transition_width_dex=0.25,
    )
    expected_amax = np.array([1_000.0, 625.0, 100.0, 25.0])
    np.testing.assert_allclose(radial_amax, expected_amax)
    np.testing.assert_allclose(
        retention,
        0.5 * erfc((np.log10(sizes[:, None]) - np.log10(expected_amax[None, :])) / (np.sqrt(2.0) * 0.25)),
    )
    assert np.all(fractions >= 0.0) and np.allclose(np.sum(fractions, axis=0), 1.0)
    assert fractions[-1, -1] < fractions[-1, 0]
    with pytest.raises(ValueError, match="reference_amax"):
        _smooth_radial_amax_distribution(
            radius, sizes, np.array([0.2, 0.3, 0.5]),
            minimum_grain_size=1.0, maximum_grain_size=1_000.0,
            reference_amax=2_000.0, reference_radius=250.0, radial_exponent=2.0, transition_width_dex=0.25,
        )


def test_1d_surface_density_evolution_boundary_conservation_and_positivity():
    edges, sigma_d, sigma_g = _transport_inputs()
    # Zero duration is a no-op.
    e0, d0 = evolve_radial_surface_density(
        edges, sigma_d, sigma_g, Quantity(np.zeros(8), "cm/s"), Quantity(np.zeros(8), "cm^2/s"), Quantity(0.0, "yr")
    )
    assert np.array_equal(e0.magnitude, sigma_d.magnitude) and d0.n_steps == 0

    # Pure diffusion leaves through open outer boundary only.
    ed, dd = evolve_radial_surface_density(
        edges, sigma_d, sigma_g, Quantity(np.zeros(8), "cm/s"), Quantity(np.full(8, 1.0e14), "cm^2/s"), Quantity(100.0, "yr")
    )
    assert np.all(ed.magnitude >= 0.0) and ed[-1] < sigma_d[-1]
    assert dd.inner_mass_lost.to("g").magnitude == 0.0 and dd.outer_mass_lost.to("g").magnitude > 0.0
    assert np.isclose(dd.initial_mass.to("g").magnitude - dd.final_mass.to("g").magnitude, dd.outer_mass_lost.to("g").magnitude, rtol=1e-12)

    # Pure inward advection leaves through inner boundary only.
    ea, da = evolve_radial_surface_density(
        edges, sigma_d, sigma_g, Quantity(np.full(8, -1.0e3), "cm/s"), Quantity(np.zeros(8), "cm^2/s"), Quantity(1.0, "yr")
    )
    assert np.all(ea.magnitude >= 0.0) and da.outer_mass_lost.to("g").magnitude == 0.0
    assert np.isclose(da.initial_mass.to("g").magnitude - da.final_mass.to("g").magnitude, da.inner_mass_lost.to("g").magnitude, rtol=1e-10)

    # Diffusion stays positive and mass-conserving across a sharp gas edge.
    e_sharp, d_sharp = evolve_radial_surface_density(
        Quantity(np.linspace(1.0, 7.0, 7), "au"),
        Quantity(np.array([1.0, 0.3, 0.01, 0.0, 0.0, 0.0]), "g/cm^2"),
        Quantity(np.array([100.0, 30.0, 1.0, 1.0e-8, 1.0e-8, 1.0e-8]), "g/cm^2"),
        Quantity(np.zeros(6), "cm/s"),
        Quantity(np.full(6, 1.0e14), "cm^2/s"),
        Quantity(10.0, "yr"),
    )
    assert np.all(e_sharp.magnitude >= 0.0)
    assert np.isclose(d_sharp.final_mass.to("g").magnitude, d_sharp.initial_mass.to("g").magnitude, rtol=1e-12)


def test_apply_radial_transport_registers_cylindrical_settled_density(make_spherical_model, spherical_cell_volumes):
    """The model helper realizes its evolved column in tilted cylindrical disc annuli."""
    axis = (np.sin(0.5), 0.0, np.cos(0.5))
    model = _make_disc_model(
        make_spherical_model,
        r_edges_au=[10.0, 20.0, 30.0, 40.0, 50.0],
        theta_offsets=[-0.20, -0.05, 0.05, 0.20],
        phi_edges=[-0.5 * np.pi, 0.5 * np.pi, 1.5 * np.pi],
        angular_pattern=[0.8, 1.2],
        disk_axis=axis,
    )
    model.dust.add_component_from_mask(
        "disk_weight", mode="settling", amin=Quantity(10.0, "um"), amax=Quantity(1_000.0, "um"),
        nbin=2, dust_to_gas_ratio=0.01, alpha=0.01, delta=0.01, mean_molecular_weight=2.35,
    )
    initial = [model.dust[f"bin_{i}"]["density"].data.to("g/cm^3").magnitude.copy() for i in range(2)]

    result = apply_radial_dust_transport(model, Quantity(50_000.0, "yr"), smoothing_bins=1)
    assert len(result.bins) == 2

    r_edges = model.mesh.edges("r").to("cm").magnitude
    rg, tg, pg = np.meshgrid(
        model.mesh.centers("r").to("cm").magnitude,
        model.mesh.centers("theta").to("radian").magnitude,
        model.mesh.centers("phi").to("radian").magnitude,
        indexing="ij",
    )
    height = rg * (np.sin(tg) * np.cos(pg) * axis[0] + np.cos(tg) * axis[2])
    r_bin = np.digitize(np.sqrt(np.maximum(rg**2 - height**2, 0.0)), r_edges) - 1
    volume = spherical_cell_volumes(model.mesh)
    valid = (r_bin >= 0) & (r_bin < r_edges.size - 1)
    for i, bin_res in enumerate(result.bins):
        field = model.dust[f"bin_{i}"]["density"]
        rho = field.data.to("g/cm^3").magnitude
        assert field.attrs["radial_transport"] is True and field.attrs["transport_coordinate"] == "disc_cylindrical_radius"
        assert bin_res.final_mean_radius < bin_res.initial_mean_radius
        assert np.all(np.isfinite(rho)) and np.all(rho >= 0.0)
        assert np.max(np.abs(rho - initial[i])) > 1e-6 * np.max(initial[i])
        realized = np.bincount(r_bin[valid], weights=(rho * volume)[valid], minlength=r_edges.size - 1) / (np.pi * np.diff(r_edges**2))
        np.testing.assert_allclose(realized, bin_res.final_surface_density.to("g/cm^2").magnitude, rtol=2e-14)
        diag = bin_res.diagnostics
        accounted = (diag.final_mass + diag.inner_mass_lost + diag.outer_mass_lost).to("g").magnitude
        assert np.isclose(accounted, diag.initial_mass.to("g").magnitude)


def test_transport_does_not_amplify_unsupported_soft_weight_blob(make_spherical_model):
    """An isolated outer mask tail is excluded from the 1-D disc reservoir."""
    weight = np.zeros((5, 3, 2), dtype=float)
    weight[:3] = 1.0
    weight[-1, 0, 0] = 2.0e-4
    model = _make_disc_model(
        make_spherical_model, r_edges_au=np.arange(10.0, 70.0, 10.0), theta_offsets=[-0.25, -0.08, 0.08, 0.25], weight=weight
    )
    model.dust.add_component_from_mask(
        "disk_weight", mode="settling", amin=Quantity(0.09, "um"), amax=Quantity(0.11, "um"),
        nbin=1, dust_to_gas_ratio=0.01, alpha=0.01, delta=0.01, mean_molecular_weight=2.35,
    )
    initial = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude.copy()

    result = apply_radial_dust_transport(model, Quantity(50_000.0, "yr"), smoothing_bins=1)
    transported = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude
    assert np.array_equal(result.active_annuli, np.array([True, True, True, False, False]))
    assert initial[-1, 0, 0] > 0.0 and transported[-1, 0, 0] == initial[-1, 0, 0]
    assert np.max(np.abs(transported[:3] - initial[:3])) > 0.0


def test_radial_amax_sets_total_column_through_connected_soft_tail(make_spherical_model):
    """Radial a_max extends through connected soft-weight annuli below 0.5."""
    weight = np.zeros((5, 3, 2), dtype=float)
    weight[:3], weight[3], weight[4] = 1.0, 0.1, 0.01
    model = _make_disc_model(
        make_spherical_model, r_edges_au=np.arange(10.0, 70.0, 10.0), theta_offsets=[-0.25, -0.08, 0.08, 0.25],
        density_scale=2.0e-13, t0=100.0, weight=weight,
    )
    model.gas["density"].data.magnitude[2] *= 1.0e-4
    model.dust.add_component_from_mask(
        "disk_weight", mode="settling", amin=Quantity(0.1, "um"), amax=Quantity(1_000.0, "um"),
        nbin=2, power_index=3.0, dust_to_gas_ratio=0.01, alpha=0.01, delta=0.01, mean_molecular_weight=2.35,
    )

    result = apply_radial_amax(
        model, reference_amax=Quantity(100.0, "um"), reference_radius=Quantity(25.0, "au"),
        radial_exponent=2.0, transition_width_dex=0.25,
    )
    assert np.all(result.active_annuli)
    fractions = np.asarray([b.mass_fraction for b in result.bins])
    np.testing.assert_allclose(np.sum(fractions, axis=0), 1.0)
    assert fractions[-1, 2] < fractions[-1, 0]
    final_total = np.sum([b.final_surface_density.to("g/cm^2").magnitude for b in result.bins], axis=0)
    np.testing.assert_allclose(final_total, result.dust_to_gas_ratio * result.disc_gas_surface_density.to("g/cm^2").magnitude)
    assert np.all(np.diff(result.maximum_grain_size.to("um").magnitude) < 0.0)


def _underresolved_settling_model(make_spherical_model, *, outer_density, soft_weight, theta_offsets=(-0.04, -0.01, 0.02), theta_weight=None):
    shape = (4, len(theta_offsets) - 1, 2)
    weight = np.broadcast_to(np.array([1.0, soft_weight]), shape).copy()
    if theta_weight is not None:
        weight *= np.asarray(theta_weight)[None, :, None]
    model = make_spherical_model(
        r_edges_au=[10.0, 20.0, 30.0, 40.0, 50.0],
        theta_edges_rad=np.pi / 2.0 + np.asarray(theta_offsets),
        phi_edges_rad=[0.0, np.pi, 2.0 * np.pi],
        with_dust=True,
        gas_fields={
            "density": (np.broadcast_to(np.array([1e-12, 1e-12, outer_density, outer_density])[:, None, None], shape), "g/cm^3"),
            "temperature": (10.0, "K"),
        },
    )
    model.variables["mstar"] = Quantity(2.0, "solar_mass")
    model.gas_register(
        "disk_weight",
        Field("disk_weight", Quantity(weight, "dimensionless"), model.mesh.axis_names(),
              attrs={"disk_axis_cartesian": (0.0, 0.0, 1.0), "weight_m0": 0.5, "weight_floor": 1.0e-4}),
    )
    model.dust.add_component_from_mask(
        "disk_weight", mode="settling", amin=Quantity(10.0, "um"), amax=Quantity(1_000.0, "um"),
        nbin=2, power_index=3.0, dust_to_gas_ratio=0.01, alpha=0.01, mean_molecular_weight=2.35,
        opacity=DustOpacity("mix_2species_60silicates_40carbons"),
    )
    return model


def test_radial_amax_normalizes_underflowed_tails_and_preserves_symmetry(make_spherical_model, spherical_cell_volumes):
    """Positive targets normalize underflowed integrated tails and assign equal mass to symmetric inner boundaries."""
    model = _underresolved_settling_model(
        make_spherical_model, outer_density=2.0e-18, soft_weight=1.0,
        theta_offsets=(-0.03, -0.01, 0.01, 0.04), theta_weight=(1.0, 0.0, 1.0),
    )
    for i in range(2):
        assert np.all(model.dust[f"bin_{i}"]["density"].data.magnitude[2:] == 0.0)

    result = apply_radial_amax(model, reference_amax=Quantity(100.0, "um"), reference_radius=Quantity(25.0, "au"))
    r_edges = model.mesh.edges("r").to("cm").magnitude
    volume = spherical_cell_volumes(model.mesh)
    total = np.zeros(4)
    for i, bin_res in enumerate(result.bins):
        density = model.dust[f"bin_{i}"]["density"].data.to("g/cm^3").magnitude
        cell_mass = density * volume
        assert np.all(np.isfinite(density)) and np.all(density >= 0.0) and np.all(density[:, 1, :] == 0.0)
        np.testing.assert_allclose(cell_mass[2:, 0, :], cell_mass[2:, 2, :], rtol=2e-10)
        realized = np.sum(cell_mass, axis=(1, 2)) / (np.pi * np.diff(r_edges**2))
        np.testing.assert_allclose(realized, bin_res.final_surface_density.to("g/cm^2").magnitude, rtol=2e-14)
        total += realized
    np.testing.assert_allclose(total, 0.01 * result.disc_gas_surface_density.to("g/cm^2").magnitude, rtol=2e-14)


def test_radial_amax_handles_vacuum_annuli_and_absent_template(make_spherical_model):
    """Vacuum annuli stay empty; a floor-only mask raises rather than manufacturing dust."""
    vacuum = _underresolved_settling_model(make_spherical_model, outer_density=0.0, soft_weight=0.2)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = apply_radial_amax(vacuum, reference_amax=Quantity(100.0, "um"), reference_radius=Quantity(25.0, "au"))
    for i, bin_res in enumerate(res.bins):
        assert np.all(bin_res.final_surface_density.magnitude[2:] == 0.0)
        assert np.all(vacuum.dust[f"bin_{i}"]["density"].data.magnitude[2:] == 0.0)

    floor_only = _underresolved_settling_model(make_spherical_model, outer_density=1.0e-22, soft_weight=1.0e-4)
    floor_only.dust._components[0].mask.data.magnitude[...] = 1.0e-4
    with pytest.raises(ValueError, match="no coherent reconstruction template"):
        apply_radial_amax(floor_only, reference_amax=Quantity(100.0, "um"), reference_radius=Quantity(25.0, "au"))
