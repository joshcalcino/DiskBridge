"""Fast regression tests for model rescaling, downsampling, and dust setups.

Protects:
- power-law mass fractions at p = 4.0
- uppercase MSTAR and mass_scale propagation in settling and radial transport
- pressure and disk-parameter rescaling in Model._apply_rescaling
- mass-weighted temperature averaging and 2*pi phi divisibility in downsample_model
"""

from __future__ import annotations

import numpy as np
import pytest

from diskbridge._units import Quantity, units
from diskbridge.model.disk import Disk
from diskbridge.model.downsample import downsample_model
from diskbridge.model.dust import DustDistribution
from diskbridge.model.dust_transport import apply_radial_dust_transport
from diskbridge.model.field import Field
from diskbridge.model.profiles import compute_cell_volumes


def test_dust_distribution_p4_analytic_log_fractions():
    """Power-law index p = 4.0 gives equal mass per log-size bin without 0/0 NaNs."""
    dist = DustDistribution(
        amin=Quantity(0.01, "um"),
        amax=Quantity(100.0, "um"),
        nbin=4,
        grain_density=Quantity(2.0, "g/cm^3"),
        power_index=4.0,
    )
    assert np.all(np.isfinite(dist.mass_fractions))
    np.testing.assert_allclose(dist.mass_fractions, 0.25, rtol=1.0e-12)


def test_model_rescaling_updates_pressure_eos_and_disk_parameters(make_spherical_model):
    """Model._apply_rescaling preserves the ideal-gas EOS and rescales disk parameters."""
    model = make_spherical_model(
        nr=2,
        ntheta=2,
        nphi=2,
        gas_fields={
            "density": (1.0e-12, "g/cm^3"),
            "temperature": (100.0, "K"),
            "vr": (1.0e4, "cm/s"),
        },
    )
    mu = 2.35
    p_orig = (
        model.gas["density"].data
        * units("k_B")
        * model.gas["temperature"].data
        / (mu * units("m_H"))
    ).to("dyn/cm^2")
    model.gas_register("pressure", Field("pressure", p_orig, model.mesh.axis_names()))
    model.disk = Disk(
        model,
        {
            "aspectratio": Quantity(0.05, "dimensionless"),
            "flaringindex": Quantity(0.25, "dimensionless"),
            "r0": Quantity(1.0, "au"),
            "sigma0": Quantity(10.0, "g/cm^2"),
            "cs": Quantity(1.0e5, "cm/s"),
            "kinematicviscosity": Quantity(1.0e14, "cm^2/s"),
        },
    )

    length_scale = 3.0
    mass_scale = 2.0
    model._apply_rescaling(length_scale=length_scale, mass_scale=mass_scale)

    p_expected = (
        model.gas["density"].data
        * units("k_B")
        * model.gas["temperature"].data
        / (mu * units("m_H"))
    ).to("dyn/cm^2")
    np.testing.assert_allclose(
        model.gas["pressure"].data.to("dyn/cm^2").magnitude,
        p_expected.magnitude,
        rtol=1.0e-12,
    )
    assert model.disk.parameters["r0"].to("au").magnitude == pytest.approx(3.0)
    assert model.disk.parameters["sigma0"].to("g/cm^2").magnitude == pytest.approx(
        10.0 * mass_scale / length_scale**2
    )


def test_settling_and_transport_respect_uppercase_mstar_and_mass_scale(make_spherical_model):
    """Dust settling and radial transport resolve MSTAR and model.mass_scale."""
    def _build(*, use_uppercase: bool, mass_scale: float = 1.0):
        m = make_spherical_model(
            r_edges_au=[10.0, 20.0, 30.0],
            theta_edges_rad=np.pi / 2.0 + np.array([-0.2, 0.0, 0.2]),
            phi_edges_rad=[0.0, np.pi, 2.0 * np.pi],
            with_dust=True,
        )
        axes = m.mesh.axis_names()
        shape = m.mesh.shape
        rho = np.full(shape, 1.0e-13)
        temp = np.full(shape, 80.0)
        pres = (
            Quantity(rho, "g/cm^3") * units("k_B") * Quantity(temp, "K") / (2.35 * units("m_H"))
        ).to("dyn/cm^2")
        m.gas_register("density", Field("density", Quantity(rho, "g/cm^3"), axes))
        m.gas_register("temperature", Field("temperature", Quantity(temp, "K"), axes))
        m.gas_register("pressure", Field("pressure", pres, axes))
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
            "disk_weight",
            mode="settling",
            amin=Quantity(90.0, "um"),
            amax=Quantity(110.0, "um"),
            nbin=1,
            dust_to_gas_ratio=0.01,
            alpha=0.01,
            mean_molecular_weight=2.35,
        )
        return m

    m_lower = _build(use_uppercase=False)
    m_upper = _build(use_uppercase=True)
    m_scaled = _build(use_uppercase=False, mass_scale=2.0)

    np.testing.assert_allclose(
        m_upper.dust["bin_0"]["density"].data.to("g/cm^3").magnitude,
        m_lower.dust["bin_0"]["density"].data.to("g/cm^3").magnitude,
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        m_scaled.dust["bin_0"]["density"].data.to("g/cm^3").magnitude,
        m_lower.dust["bin_0"]["density"].data.to("g/cm^3").magnitude,
        rtol=1.0e-12,
    )

    r_lower = apply_radial_dust_transport(m_lower, Quantity(1_000.0, "yr"), smoothing_bins=1)
    r_upper = apply_radial_dust_transport(m_upper, Quantity(1_000.0, "yr"), smoothing_bins=1)
    r_scaled = apply_radial_dust_transport(m_scaled, Quantity(1_000.0, "yr"), smoothing_bins=1)
    np.testing.assert_allclose(r_upper.bins[0].stokes, r_lower.bins[0].stokes, rtol=1.0e-12)
    np.testing.assert_allclose(r_scaled.bins[0].stokes, r_lower.bins[0].stokes, rtol=1.0e-12)


def test_downsample_model_mass_weights_temperature_and_protects_2pi_periodicity(make_spherical_model):
    """Downsampling conserves thermal energy via mass-weighting and rejects broken 2*pi phi."""
    model = make_spherical_model(
        nr=2,
        ntheta=2,
        nphi=2,
        r_edges_au=[10.0, 20.0, 30.0],
        theta_edges_rad=[1.0, 1.5, 2.0],
        phi_edges_rad=[0.0, np.pi, 2.0 * np.pi],
    )
    axes = model.mesh.axis_names()
    rho = np.full(model.mesh.shape, 1.0e-16)
    rho[:, 0, :] = 1.0e-12
    temp = np.full(model.mesh.shape, 2000.0)
    temp[:, 0, :] = 20.0
    model.gas_register("density", Field("density", Quantity(rho, "g/cm^3"), axes))
    model.gas_register("temperature", Field("temperature", Quantity(temp, "K"), axes))

    coarse = downsample_model(model, factor=2)
    vol_in = compute_cell_volumes(model)
    vol_out = compute_cell_volumes(coarse)
    rho_out = coarse.gas["density"].data.to("g/cm^3").magnitude
    t_out = coarse.gas["temperature"].data.to("K").magnitude

    np.testing.assert_allclose(
        np.sum(rho_out * t_out * vol_out),
        np.sum(rho * temp * vol_in),
        rtol=1.0e-12,
    )

    odd_phi = make_spherical_model(nr=2, ntheta=2, nphi=3)
    odd_phi.gas_register("density", Field("density", Quantity(np.ones(odd_phi.mesh.shape), "g/cm^3"), odd_phi.mesh.axis_names()))
    with pytest.raises(ValueError, match="azimuthal periodicity"):
        downsample_model(odd_phi, factor={"r": 1, "theta": 1, "phi": 2})
