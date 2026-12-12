"""Protect per-component opacity materials, bulk densities, ISM references, and PAH fields.

Tiny synthetic grids exercise public dust setup, region forwarding, settling,
clipping, analytic power-law distribution edge cases, and PAH gas registration.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

import diskbridge
from diskbridge import DustOpacity, Quantity
from diskbridge._constants import M_H
from diskbridge.model.disk import Disk
from diskbridge.model.dust import DustDistribution
from diskbridge.model.dust_species import resolve_species_grain_density
from diskbridge.model.field import Field
from diskbridge.radmc3d.model import RadModel


COMPACT = "mix_2species_60silicates_40carbons"
ICE = "mix_2species_ice70"


@pytest.fixture
def material_params(monkeypatch):
    params = deepcopy(diskbridge.params)
    params.species = [COMPACT, ICE]
    params.grain_density = [Quantity(2.7, "g/cm^3"), Quantity(1.26, "g/cm^3")]
    params.amin = [Quantity(0.1, "um"), Quantity(0.01, "um")]
    params.amax = [Quantity(10, "um"), Quantity(1, "um")]
    params.nbins = [2, 1]
    params.pindex = [3.0, 3.5]
    params.dust_to_gas_ratio = [0.01, 0.02]
    monkeypatch.setattr(diskbridge, "params", params)
    return params


def _model(make_spherical_model):
    model = make_spherical_model(
        r_edges_au=[99.0, 101.0],
        theta_edges_rad=np.pi / 2 + np.array([-0.04, -0.02, -0.006, 0.006, 0.02, 0.04]),
        phi_edges_rad=[0.0, 2 * np.pi],
        with_dust=True,
        gas_fields={
            "density": (1.0e-15, "g/cm^3"),
            "temperature": (30.0, "K"),
            "disk_weight": (1.0, "dimensionless"),
        },
    )
    model.variables["mstar"] = Quantity(1, "solar_mass")
    return model


def test_component_materials_densities_and_validation_contracts(material_params, monkeypatch, make_spherical_model):
    """Per-component opacities, densities, container keys, and density/reference guards hold."""
    # Empty container & conflicting density guards.
    empty = _model(make_spherical_model)
    assert empty.dust.nbin == 0 and "density" not in empty.dust and empty.dust.component_density_fields() == {}
    with pytest.raises(KeyError, match="No dust bins configured"):
        _ = empty.dust["density"]
    op_compact = DustOpacity(COMPACT)
    with pytest.raises(ValueError, match="Set density on opacity"):
        empty.dust.set_distribution(opacity=op_compact, grain_density=Quantity(5, "g/cm^3"))
    with pytest.raises(ValueError, match="ism_opacity requires"):
        empty.dust.add_to_disk(include_ism=False, ism_opacity=op_compact)
    assert empty.dust._components == []

    # Mask + complement components pick per-component materials, densities, and sum to total density.
    model = _model(make_spherical_model)
    model.dust.add_component_from_mask("disk_weight")
    model.dust.add_component_from_mask("disk_weight", complement=True)
    assert [c.opacity.material for c in model.dust._components] == [COMPACT, ICE]
    assert [c.grain_density.to("g/cm^3").magnitude for c in model.dust._components] == [2.7, 1.26]
    disk_sp, ism_sp = (c.opacity.species_name for c in model.dust._components)
    assert disk_sp != ism_sp
    assert [g.opacity_species for g in model.dust.bins.values()] == [f"{disk_sp}0", f"{disk_sp}1", f"{ism_sp}2"]
    comp_fields = model.dust.component_density_fields()
    np.testing.assert_allclose(
        comp_fields[0].data.to("g/cm^3").magnitude + comp_fields[1].data.to("g/cm^3").magnitude,
        model.dust["density"].data.to("g/cm^3").magnitude,
        rtol=1e-14,
    )

    # add_to_disk keeps independent disk and ISM materials; duplicate unidentified components reject ISM ref.
    m2 = _model(make_spherical_model)
    disk_op, ism_op = DustOpacity(COMPACT, porosity=0.6), DustOpacity(ICE, porosity=0.1)
    m2.dust.add_to_disk(mode="proportional", opacity=disk_op, ism_opacity=ism_op)
    np.testing.assert_allclose(
        [c.grain_density.to("g/cm^3").magnitude for c in m2.dust._components], [1.08, 1.134]
    )

    dup = _model(make_spherical_model)
    dup.dust.add_component_from_mask("disk_weight")
    dup.dust.add_component_from_mask("disk_weight")
    with pytest.raises(RuntimeError, match="Cannot identify ISM dust reference"):
        dup.dust.h2_formation_reference_area_per_H()

    # Known/unknown species grain-density resolution and region mixture forwarding.
    with pytest.warns(UserWarning, match="fixed intrinsic density"):
        assert resolve_species_grain_density(COMPACT, Quantity(3.5, "g/cm^3")) == Quantity(2.7, "g/cm^3")
    with pytest.raises(ValueError, match="requires grain_density"):
        resolve_species_grain_density("my_custom_species")
    assert resolve_species_grain_density("my_custom_species", Quantity(3.1, "g/cm^3")) == Quantity(3.1, "g/cm^3")

    mix = DustOpacity(material={"sil-py": 0.6, "c-z": 0.4}, porosity=0.5)
    monkeypatch.setattr(
        DustOpacity, "resolve_material", lambda spec, **kw: (["sil-py", ".6", "c-z", ".4"], Quantity(1.45, "g/cm^3"))
    )
    reg_model = _model(make_spherical_model)
    region = Disk(reg_model, {"aspectratio": 0.1, "flaringindex": 0.25, "r0": Quantity(1, "au")})
    region.mask, region.is_disk_region = reg_model.gas["disk_weight"], True
    region.dust.set_distribution(opacity=mix)
    assert reg_model.dust._components[0].grain_density == Quantity(1.45, "g/cm^3")
    assert all(g.density_material == Quantity(1.45, "g/cm^3") for g in reg_model.dust.bins.values())


def test_porosity_changes_settling_while_dhs_shape_keeps_bulk_density(material_params, make_spherical_model):
    """Lower bulk density gives a broader settled layer at fixed grain radius."""
    specs = [DustOpacity(COMPACT), DustOpacity(COMPACT, porosity=0.5), DustOpacity(COMPACT, method="dhs", fmax=0.8)]
    profiles, densities, ref_areas = [], [], []
    for opacity in specs:
        model = _model(make_spherical_model)
        model.dust.set_distribution(
            amin=Quantity(90, "um"), amax=Quantity(110, "um"), nbin=1, opacity=opacity, mode="settling", alpha=0.01
        )
        densities.append(model.dust._components[0].grain_density.to("g/cm^3").magnitude)
        profiles.append(model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude.ravel())
        ref_areas.append(model.dust.h2_formation_reference_area_per_H().to("cm^2").magnitude)

    np.testing.assert_allclose(densities, [2.7, 1.35, 2.7])
    np.testing.assert_allclose(profiles[0], profiles[2])
    np.testing.assert_allclose(np.asarray(ref_areas) / ref_areas[0], [1.0, 2.0, 1.0])
    assert profiles[1][2] < profiles[0][2]
    assert profiles[1][0] / profiles[1][2] > profiles[0][0] / profiles[0][2]


def test_ism_reference_sums_materials_without_applying_spatial_mask(material_params, make_spherical_model):
    """Multiple ISM materials normalize the same local projected grain area without spatial weighting."""
    for name in ("species", "grain_density", "amin", "amax", "nbins", "pindex", "dust_to_gas_ratio"):
        values = getattr(material_params, name)
        setattr(material_params, name, [*values, values[-1]])
    model = _model(make_spherical_model)
    weight = np.linspace(0.0, 1.0, int(np.prod(model.mesh.shape))).reshape(model.mesh.shape)
    model.gas_register("disk_weight", Field("disk_weight", Quantity(weight, "dimensionless"), model.mesh.axis_names()))
    for complement, material, abundance, amin, amax, nbin in (
        (False, COMPACT, 0.01, 0.9, 1.1, 1),
        (True, COMPACT, 0.00625, 0.005, 0.25, 3),
        (True, ICE, 0.00375, 0.01, 0.2, 2),
    ):
        model.dust.add_component_from_mask(
            "disk_weight", complement=complement, opacity=DustOpacity(material),
            dust_to_gas_ratio=abundance, amin=Quantity(amin, "um"), amax=Quantity(amax, "um"),
            nbin=nbin, power_index=3.5,
        )

    nH = model.gas["density"].data.to("g/cm^3").magnitude / (1.4 * M_H)
    bin_areas = []
    for grain in model.dust.bins.values():
        a = grain.size.to("cm").magnitude
        m_g = (4.0 * np.pi / 3.0) * a**3 * grain.density_material.to("g/cm^3").magnitude
        bin_areas.append((grain["density"].data.to("g/cm^3").magnitude / m_g) * np.pi * a**2 / nH)
    local_area = np.sum(bin_areas, axis=0)
    reference = model.dust.h2_formation_reference_area_per_H().to("cm^2").magnitude
    np.testing.assert_allclose(reference, local_area[0, 0, 0], rtol=1e-14)
    rad = RadModel(model)
    np.testing.assert_allclose(rad.compute_h2_formation_surface_area().to("cm^2").magnitude, local_area, rtol=1e-14)
    np.testing.assert_allclose(rad.compute_sigma_d_per_H_from_dust().to("cm^2").magnitude, local_area, rtol=1e-14)


def test_clipping_preserves_materials_and_bulk_density_without_resolution(material_params, monkeypatch, make_spherical_model):
    model = _model(make_spherical_model)
    opacity = DustOpacity(COMPACT, porosity=0.5, method="dhs", fmax=0.7)
    model.dust.set_distribution(opacity=opacity)
    original = model.dust["bin_0"]["density"].data.to("g/cm^3").magnitude

    monkeypatch.setattr(
        DustOpacity, "resolve_material", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not resolve"))
    )
    clipped = model.clip_mesh(theta_min=Quantity(np.pi / 2 - 0.01, "rad"))
    assert clipped.dust._components[0].opacity is opacity
    assert clipped.dust._components[0].grain_density == Quantity(1.35, "g/cm^3")
    assert clipped.dust["bin_0"].opacity_species == model.dust["bin_0"].opacity_species
    np.testing.assert_array_equal(clipped.dust["bin_0"]["density"].data.to("g/cm^3").magnitude, original[:, 2:, :])


def test_add_pah_to_disk_uses_smooth_disk_weight_and_registers_gas_fields(make_spherical_model) -> None:
    model = make_spherical_model(
        r_edges_au=np.arange(1.0, 5.0),
        theta_edges_rad=[0.5, 1.5],
        phi_edges_rad=[0.0, 1.0],
        with_dust=True,
        gas_fields={
            "density": (1.0e4 * 1.4 * M_H, "g/cm^3"),
            "disk_weight": (np.array([0.0, 1.0, 0.5]).reshape(3, 1, 1), "dimensionless"),
        },
    )
    model.dust.add_pah_to_disk(f_pah_disk=0.01)
    np.testing.assert_allclose(
        model.gas["pah_abundance_rel_ism"].data.to("dimensionless").magnitude.reshape(-1), [1.0, 0.01, 0.505]
    )
    assert "pah_density" in model.gas and "pah_density" not in model.dust


def test_dust_distribution_p4_analytic_log_fractions() -> None:
    """Power-law index p = 4.0 gives equal mass per log-size bin without 0/0 NaNs."""
    dist = DustDistribution(
        amin=Quantity(0.01, "um"), amax=Quantity(100.0, "um"), nbin=4,
        grain_density=Quantity(2.0, "g/cm^3"), power_index=4.0,
    )
    assert np.all(np.isfinite(dist.mass_fractions))
    np.testing.assert_allclose(dist.mass_fractions, 0.25, rtol=1.0e-12)
