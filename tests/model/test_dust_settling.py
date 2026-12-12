"""Conservative spherical-cell averages of a prescribed settled Gaussian.

Public dust setup is checked against independent quadrature and analytic thin
layer limits on tiny synthetic meshes. Gas reference properties are constant
within native radial/azimuthal columns; the physical scale height is held fixed
when checking grid-partition additivity.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from diskbridge import DustOpacity
from diskbridge._units import Quantity, units
from diskbridge.model.core import Model, SubModel
from diskbridge.model.dust import Dust, DustDistribution, stokes_number
from diskbridge.model.dust_transport import apply_radial_dust_transport
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh


def _settled_model(
    *, radial_edges=(10.0, 20.0), theta_offsets=(-0.2, 0.0, 0.2),
    theta_edges=None, phi_edges=(0.0, 2.0 * np.pi), gas_height_au=1.0,
    gas_density=1.0e-14, grain_edges_um=(90.0, 110.0), nbin=1, weight=None,
    disk_axis=None,
):
    model = Model()
    resolved_theta = (
        np.asarray(theta_edges, dtype=float)
        if theta_edges is not None
        else np.pi / 2.0 + np.asarray(theta_offsets, dtype=float)
    )
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity(radial_edges, "au")),
        theta=Axis(edges=Quantity(resolved_theta, "rad")),
        phi=Axis(edges=Quantity(phi_edges, "rad")),
    )
    model.coord_system = model.mesh.coord_system
    model.variables["mstar"] = Quantity(1.0, "solar_mass")
    model.gas = SubModel(model)
    model.dust = Dust(model)
    radius = model.mesh.centers("r")
    omega = (units("newtonian_constant_of_gravitation") * model.variables["mstar"] / radius**3)**0.5
    sound_speed = Quantity(gas_height_au, "au") * omega
    temperature = (2.35 * units("m_H") * sound_speed**2 / units("k_B")).to("K")
    shape = model.mesh.shape
    for name, values in (
        ("density", Quantity(np.broadcast_to(gas_density, shape), "g/cm^3")),
        ("temperature", Quantity(np.broadcast_to(temperature.magnitude[:, None, None], shape), "K")),
    ):
        model.gas_register(name, Field(name, values, model.mesh.axis_names()))
    options = dict(
        amin=Quantity(grain_edges_um[0], "um"),
        amax=Quantity(grain_edges_um[1], "um"), nbin=nbin, power_index=3.0,
        dust_to_gas_ratio=0.01, mode="settling", alpha=0.01, delta=0.01,
        mean_molecular_weight=2.35,
        opacity=DustOpacity("mix_2species_60silicates_40carbons"),
    )
    if weight is None and disk_axis is None:
        model.dust.set_distribution(**options)
    else:
        weight_arr = np.ones(shape) if weight is None else np.broadcast_to(weight, shape)
        attrs = {"disk_axis_cartesian": disk_axis} if disk_axis is not None else {}
        model.gas_register(
            "dust_weight", Field(
                "dust_weight", Quantity(weight_arr, "dimensionless"),
                model.mesh.axis_names(), attrs=attrs,
            ),
        )
        model.dust.add_component_from_mask("dust_weight", **options)
    return model


def _reference_profile(model, grain_index=0):
    """Derive the prescribed amplitude and height from the public gas/grain state."""
    grain = model.dust[f"bin_{grain_index}"]
    midplane = np.argmin(np.abs(model.mesh.centers("theta").magnitude - np.pi / 2.0))
    density = model.gas["density"].data[:, midplane, :]
    temperature = model.gas["temperature"].data[:, midplane, :]
    radius = model.mesh.centers("r")[:, None]
    omega = (units("newtonian_constant_of_gravitation") * model.variables["mstar"] / radius**3)**0.5
    sound_speed = (units("k_B") * temperature / (2.35 * units("m_H")))**0.5
    thermal_speed = np.sqrt(8.0 / np.pi) * sound_speed
    gas_height = sound_speed / omega
    stokes = (grain.density_material * grain.size * omega / (density * thermal_speed)).to("dimensionless").magnitude
    dust_height = gas_height * np.sqrt(0.01 / (stokes + 0.01))
    amplitude = density * 0.01 * grain.mass_fraction * gas_height / dust_height
    return amplitude.to("g/cm^3").magnitude, dust_height.to("au").magnitude


def _spherical_volume(model):
    radius = model.mesh.edges("r").to("cm").magnitude
    theta = model.mesh.edges("theta").to("rad").magnitude
    phi = model.mesh.edges("phi").to("rad").magnitude
    return (
        np.diff(radius**3)[:, None, None] / 3.0
        * (np.cos(theta[:-1]) - np.cos(theta[1:]))[None, :, None]
        * np.diff(phi)[None, None, :]
    )


def _quadrature_average(r_inner, r_outer, theta_lower, theta_upper, height):
    """Numerically integrate the original Gaussian, without an analytic primitive."""
    mu_lower, mu_upper = np.cos(theta_upper), np.cos(theta_lower)

    def angular_integral(radius):
        points = [0.0] if mu_lower < 0.0 < mu_upper else None
        return quad(
            lambda mu: np.exp(-0.5 * (radius * mu / height)**2),
            mu_lower, mu_upper, points=points, epsabs=0.0, epsrel=2.0e-12,
        )[0]

    integral = quad(
        lambda radius: radius**2 * angular_integral(radius),
        r_inner, r_outer, epsabs=0.0, epsrel=2.0e-12,
    )[0]
    volume = (r_outer**3 - r_inner**3) / 3.0 * (mu_upper - mu_lower)
    return integral / volume


def test_spherical_cell_averages_match_independent_quadrature():
    """Curved radial/theta boundaries and azimuthal gas properties are integrated."""
    model = _settled_model(
        radial_edges=(5.0, 12.0, 24.0),
        theta_offsets=(-0.42, -0.08, 0.015, 0.20, 0.40),
        phi_edges=(0.0, 0.7, 2.0 * np.pi), gas_height_au=1.5,
        gas_density=np.array([1.0e-13, 4.0e-14])[None, None, :],
        grain_edges_um=(30.0, 300.0), nbin=2,
    )
    radial_edges = model.mesh.edges("r").to("au").magnitude
    theta_edges = model.mesh.edges("theta").magnitude
    for grain_index in range(2):
        amplitude, height = _reference_profile(model, grain_index)
        expected = np.empty(model.mesh.shape)
        for i, j, k in np.ndindex(model.mesh.shape):
            expected[i, j, k] = amplitude[i, k] * _quadrature_average(
                radial_edges[i], radial_edges[i + 1],
                theta_edges[j], theta_edges[j + 1], height[i, k],
            )
        actual = model.dust[f"bin_{grain_index}"]["density"].data.to("g/cm^3").magnitude
        np.testing.assert_allclose(actual, expected, rtol=2.0e-10, atol=0.0)


def test_unresolved_midplane_boundary_shares_mass_equally():
    """Two cells containing opposite halves of a thin Gaussian each retain half."""
    model = _settled_model(gas_height_au=0.1, gas_density=1.0e-22)
    amplitude, height = _reference_profile(model)
    density = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude
    mass = density * _spherical_volume(model)
    np.testing.assert_allclose(mass[:, 0, :], mass[:, 1, :], rtol=2.0e-10, atol=0.0)
    assert np.all(np.isfinite(density)) and np.all(density > 0.0)
    radius = model.mesh.edges("r").to("cm").magnitude
    height_cm = Quantity(height, "au").to("cm").magnitude
    expected_half_mass = (
        amplitude * np.sqrt(np.pi / 2.0) * height_cm
        * np.diff(radius**2)[:, None] / 2.0
        * np.diff(model.mesh.edges("phi").magnitude)[None, :]
    )
    np.testing.assert_allclose(mass[:, 0, :], expected_half_mass, rtol=2.0e-10, atol=0.0)


def test_unresolved_layer_inside_one_cell_retains_its_column_mass():
    """An offset boundary does not move mass to the nearest cell centre."""
    model = _settled_model(
        theta_offsets=(-0.2, -0.01, 0.2), gas_height_au=0.1, gas_density=1.0e-22,
    )
    density = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude
    assert density[0, 0, 0] == 0.0
    assert density[0, 1, 0] > 0.0
    amplitude, height = _reference_profile(model)
    radius = model.mesh.edges("r").to("cm").magnitude
    expected_mass = (
        amplitude * np.sqrt(2.0 * np.pi) * Quantity(height, "au").to("cm").magnitude
        * np.diff(radius**2)[:, None] / 2.0
        * np.diff(model.mesh.edges("phi").magnitude)[None, :]
    )
    np.testing.assert_allclose(
        np.sum(density * _spherical_volume(model), axis=1), expected_mass,
        rtol=2.0e-10, atol=0.0,
    )


def test_integrated_mass_is_additive_under_radial_and_vertical_partition():
    """Partitioning cells leaves the integral of an unchanged physical profile fixed."""
    masses = []
    for radial_edges, theta_offsets in (
        ((10.0, 20.0), (-0.2, 0.2)),
        ((10.0, 11.0, 16.0, 20.0), (-0.2, -0.06, 0.0, 0.01, 0.2)),
    ):
        model = _settled_model(radial_edges=radial_edges, theta_offsets=theta_offsets)
        density = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude
        masses.append(np.sum(density * _spherical_volume(model)))
    np.testing.assert_allclose(masses[0], masses[1], rtol=2.0e-10, atol=0.0)


def test_resolved_cell_average_approaches_centre_density():
    """Cell averages converge to point values as both cell dimensions shrink."""
    model = _settled_model(
        radial_edges=(14.99999, 15.00001), theta_offsets=(0.009999, 0.010001),
    )
    amplitude, height = _reference_profile(model)
    radius = model.mesh.centers("r").to("au").magnitude[:, None]
    theta = model.mesh.centers("theta").magnitude[0]
    expected = amplitude * np.exp(-0.5 * (radius * np.cos(theta) / height)**2)
    actual = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude[:, 0, :]
    np.testing.assert_allclose(actual, expected, rtol=2.0e-8, atol=0.0)


def test_broad_gaussian_has_constant_density_limit():
    """A profile almost constant across a curved cell does not lose precision."""
    model = _settled_model(gas_height_au=1.0e8)
    amplitude, _ = _reference_profile(model)
    actual = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude
    np.testing.assert_allclose(actual, np.broadcast_to(amplitude[:, None, :], actual.shape), rtol=2.0e-13, atol=0.0)


def test_cell_average_applies_clipped_piecewise_constant_mask():
    weight = np.array([-0.1, 0.25, 1.0, 1.1])[None, :, None]
    options = dict(theta_offsets=(-0.2, -0.08, 0.0, 0.05, 0.2))
    unmasked, masked = _settled_model(**options), _settled_model(weight=weight, **options)
    unmasked_density = unmasked.dust["bin_0"]["density"].data.to("g/cm^3").magnitude
    masked_density = masked.dust["bin_0"]["density"].data.to("g/cm^3").magnitude
    np.testing.assert_allclose(masked_density, unmasked_density * np.clip(weight, 0.0, 1.0), rtol=2.0e-14, atol=0.0)


def test_representable_gaussian_tail_is_finite_and_nonzero():
    """Far-tail cell averages survive subtraction of nearly equal Gaussian CDFs."""
    preliminary = _settled_model(radial_edges=(14.99, 15.01))
    _, height = _reference_profile(preliminary)
    offsets = np.arcsin(np.array([10.0, 10.1]) * height[0, 0] / 15.0)
    model = _settled_model(radial_edges=(14.99, 15.01), theta_offsets=offsets)
    amplitude, height = _reference_profile(model)
    theta = model.mesh.edges("theta").magnitude
    expected = amplitude[0, 0] * _quadrature_average(14.99, 15.01, theta[0], theta[1], height[0, 0])
    actual = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude[0, 0, 0]
    assert np.isfinite(actual) and actual > 0.0
    assert actual == pytest.approx(expected, rel=2.0e-9, abs=0.0)


def test_epstein_stokes_number_matches_midplane_surface_density_identity():
    """Vertically isothermal Gaussian midplane St_0 equals (pi / 2) * rho_s * a / Sigma_g."""
    grain_size = Quantity(100.0, "um")
    grain_density = Quantity(2.0, "g/cm^3")
    sigma_g = Quantity(10.0, "g/cm^2")
    expected = (np.pi / 2.0 * grain_density * grain_size / sigma_g).to("dimensionless").magnitude

    for temperature_k, omega_s, mu in (
        (25.0, 1.0e-7, 2.35),
        (120.0, 3.5e-8, 2.3),
        (300.0, 2.0e-6, 1.4),
    ):
        temperature = Quantity(temperature_k, "K")
        omega = Quantity(omega_s, "1/s")
        sound_speed = np.sqrt(units("k_B") * temperature / (mu * units("m_H")))
        gas_height = sound_speed / omega
        rho_g0 = sigma_g / (np.sqrt(2.0 * np.pi) * gas_height)
        st = stokes_number(
            grain_size=grain_size,
            gas_density=rho_g0,
            gas_temperature=temperature,
            keplerian_freq=omega,
            grain_density=grain_density,
            mean_molecular_weight=mu,
        )
        assert st.dimensionless
        assert st.to("dimensionless").magnitude == pytest.approx(expected, rel=1.0e-12, abs=0.0)


@pytest.mark.parametrize(("gas_height_au", "gas_density"), [(1.0, 1.0e-18), (0.002, 1.0e-22)])
def test_tilted_settling_preserves_full_shell_mass_across_tilt_angles(gas_height_au, gas_density):
    """Total mass on a full spherical shell is invariant under arbitrary disk-axis tilts."""
    full_sphere = dict(
        theta_edges=np.linspace(0.0, np.pi, 9),
        phi_edges=np.linspace(0.0, 2.0 * np.pi, 7),
        gas_height_au=gas_height_au,
        gas_density=gas_density,
    )
    ref_model = _settled_model(**full_sphere, disk_axis=(0.0, 0.0, 1.0))
    ref_mass = float(
        np.sum(ref_model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude * _spherical_volume(ref_model))
    )
    assert ref_mass > 0.0

    for tilt_deg, az_deg in ((23.0, 37.0), (60.0, 115.0), (90.0, 22.0)):
        t_rad, a_rad = np.radians(tilt_deg), np.radians(az_deg)
        axis = (float(np.sin(t_rad) * np.cos(a_rad)), float(np.sin(t_rad) * np.sin(a_rad)), float(np.cos(t_rad)))
        tilted = _settled_model(**full_sphere, disk_axis=axis)
        tilted_mass = float(
            np.sum(tilted.dust["bin_0"]["density"].data.to("g/cm^3").magnitude * _spherical_volume(tilted))
        )
        np.testing.assert_allclose(tilted_mass, ref_mass, rtol=1.0e-5, atol=0.0)


def test_tilted_settling_peaks_on_tilted_midplane_and_respects_axis_sign():
    """Settled dust tracks the tilted midplane, ignores axis sign, and rejects invalid axes."""
    tilt_rad = np.radians(25.0)
    axis = (float(np.sin(tilt_rad)), 0.0, float(np.cos(tilt_rad)))
    ntheta, nphi = 37, 16
    grid = dict(
        radial_edges=(10.0, 12.0),
        theta_edges=np.linspace(0.0, np.pi, ntheta + 1),
        phi_edges=np.linspace(0.0, 2.0 * np.pi, nphi + 1),
        gas_height_au=0.5,
    )
    probe = _settled_model(**grid, disk_axis=axis)
    theta = probe.mesh.centers("theta").to("radian").magnitude[None, :, None]
    phi = probe.mesh.centers("phi").to("radian").magnitude[None, None, :]
    r_cm = probe.mesh.centers("r").to("cm").magnitude[:, None, None]
    z_disk = r_cm * (np.sin(theta) * np.cos(phi) * axis[0] + np.cos(theta) * axis[2])
    gas_3d = 1.0e-14 * np.exp(-0.5 * (z_disk / Quantity(0.5, "au").to("cm").magnitude) ** 2)

    tilted = _settled_model(**grid, gas_density=gas_3d, disk_axis=axis)
    rho_tilted = tilted.dust["bin_0"]["density"].data.to("g/cm^3").magnitude[0]
    theta_centers = tilted.mesh.centers("theta").to("radian").magnitude
    it_eq = int(np.argmin(np.abs(theta_centers - 0.5 * np.pi)))
    it_plus = int(np.argmin(np.abs(theta_centers - (0.5 * np.pi + tilt_rad))))
    it_minus = int(np.argmin(np.abs(theta_centers - (0.5 * np.pi - tilt_rad))))
    assert int(np.argmax(rho_tilted[:, 0])) == it_plus
    assert int(np.argmax(rho_tilted[:, nphi // 2])) == it_minus
    assert rho_tilted[it_plus, 0] > 5.0 * rho_tilted[it_eq, 0]
    assert rho_tilted[it_minus, nphi // 2] > 5.0 * rho_tilted[it_eq, nphi // 2]

    flipped = _settled_model(**grid, gas_density=gas_3d, disk_axis=(-axis[0], -axis[1], -axis[2]))
    np.testing.assert_allclose(
        flipped.dust["bin_0"]["density"].data.to("g/cm^3").magnitude[0], rho_tilted, rtol=1.0e-12, atol=0.0
    )
    with pytest.raises(ValueError, match="disk_axis_cartesian"):
        _ = _settled_model(**grid, disk_axis=(0.0, 0.0, 0.0)).dust["bin_0"]["density"]


def test_settling_and_transport_respect_uppercase_mstar_and_mass_scale(make_spherical_model):
    """Dust settling and radial transport resolve MSTAR and model.mass_scale."""
    def _build(*, use_uppercase: bool, mass_scale: float = 1.0):
        m = make_spherical_model(
            r_edges_au=[10.0, 20.0, 30.0],
            theta_edges_rad=np.pi / 2.0 + np.array([-0.2, 0.0, 0.2]),
            phi_edges_rad=[0.0, np.pi, 2.0 * np.pi],
            with_dust=True,
        )
        axes, shape = m.mesh.axis_names(), m.mesh.shape
        rho = Quantity(np.full(shape, 1.0e-13), "g/cm^3")
        temp = Quantity(np.full(shape, 80.0), "K")
        pres = (rho * units("k_B") * temp / (2.35 * units("m_H"))).to("dyn/cm^2")
        for name, data in (("density", rho), ("temperature", temp), ("pressure", pres)):
            m.gas_register(name, Field(name, data, axes))
        m.gas_register(
            "disk_weight",
            Field(
                "disk_weight",
                Quantity(np.ones(shape), "dimensionless"),
                axes,
                attrs={"disk_axis_cartesian": (0.0, 0.0, 1.0), "weight_m0": 0.5, "weight_floor": 1.0e-4},
            ),
        )
        m.mass_scale = mass_scale
        if use_uppercase:
            m.variables["MSTAR"] = Quantity(2.0, "solar_mass")
        elif mass_scale == 1.0:
            m.variables["mstar"] = Quantity(2.0, "solar_mass")
        m.dust.add_component_from_mask(
            "disk_weight", mode="settling", amin=Quantity(90.0, "um"), amax=Quantity(110.0, "um"),
            nbin=1, dust_to_gas_ratio=0.01, alpha=0.01, mean_molecular_weight=2.35,
        )
        return m

    m_lower = _build(use_uppercase=False)
    m_upper = _build(use_uppercase=True)
    m_scaled = _build(use_uppercase=False, mass_scale=2.0)

    for variant in (m_upper, m_scaled):
        np.testing.assert_allclose(
            variant.dust["bin_0"]["density"].data.to("g/cm^3").magnitude,
            m_lower.dust["bin_0"]["density"].data.to("g/cm^3").magnitude,
            rtol=1.0e-12,
        )
    r_lower = apply_radial_dust_transport(m_lower, Quantity(1_000.0, "yr"), smoothing_bins=1)
    for variant in (m_upper, m_scaled):
        r_var = apply_radial_dust_transport(variant, Quantity(1_000.0, "yr"), smoothing_bins=1)
        np.testing.assert_allclose(r_var.bins[0].stokes, r_lower.bins[0].stokes, rtol=1.0e-12)
