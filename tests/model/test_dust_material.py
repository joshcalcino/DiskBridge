"""Protect per-component opacity materials and their dynamical bulk densities.

Tiny synthetic grids exercise public dust setup, region forwarding, settling
and clipping. External material resolution is replaced only in the mixture
propagation case; executable/material calculations have their own opacity tests.
"""

from copy import deepcopy

import numpy as np
import pytest

import diskbridge
from diskbridge import DustOpacity, Quantity
from diskbridge._constants import M_H
from diskbridge.model.disk import Disk
from diskbridge.model.dust_species import resolve_species_grain_density
from diskbridge.model.field import Field
from diskbridge.radmc3d.model import RadModel


COMPACT = 'mix_2species_60silicates_40carbons'
ICE = 'mix_2species_ice70'


@pytest.fixture
def material_params(monkeypatch):
    params = deepcopy(diskbridge.params)
    params.species = [COMPACT, ICE]
    params.grain_density = [Quantity(2.7, 'g/cm^3'), Quantity(1.26, 'g/cm^3')]
    params.amin = [Quantity(.1, 'um'), Quantity(.01, 'um')]
    params.amax = [Quantity(10, 'um'), Quantity(1, 'um')]
    params.nbins = [2, 1]
    params.pindex = [3.0, 3.5]
    params.dust_to_gas_ratio = [.01, .02]
    monkeypatch.setattr(diskbridge, 'params', params)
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


def test_defaults_use_each_components_material_and_global_bin_names(material_params, make_spherical_model):
    global_model = _model(make_spherical_model)
    global_model.dust.set_distribution()
    assert global_model.dust._components[0].opacity.material == COMPACT
    assert global_model.dust._components[0].grain_density == Quantity(2.7, 'g/cm^3')

    model = _model(make_spherical_model)
    model.dust.add_component_from_mask('disk_weight')
    model.dust.add_component_from_mask('disk_weight', complement=True)

    assert [component.opacity.material for component in model.dust._components] == [COMPACT, ICE]
    assert [component.grain_density.to('g/cm^3').magnitude
            for component in model.dust._components] == [2.7, 1.26]
    disk_species = model.dust._components[0].opacity.species_name
    ism_species = model.dust._components[1].opacity.species_name
    assert disk_species != ism_species
    assert [grain.opacity_species for grain in model.dust.bins.values()] == [
        f'{disk_species}0', f'{disk_species}1', f'{ism_species}2',
    ]
    for name, (component_index, _) in model.dust._global_bins.items():
        component = model.dust._components[component_index]
        grain = model.dust[name]
        assert grain.opacity is component.opacity
        assert grain.density_material == component.grain_density


def test_explicit_mixture_density_reaches_region_distribution(material_params, monkeypatch, make_spherical_model):
    """A resolved mixture must not be overwritten by global preset defaults."""
    opacity = DustOpacity(material={'sil-py': .6, 'c-z': .4}, porosity=.5)
    calls = []

    def resolve(specification, opacity_dir=None, executable=None):
        calls.append(specification)
        assert specification is opacity
        return ['sil-py', '.6', 'c-z', '.4'], Quantity(1.45, 'g/cm^3')

    monkeypatch.setattr(DustOpacity, 'resolve_material', resolve)
    model = _model(make_spherical_model)
    region = Disk(model, {'aspectratio': .1, 'flaringindex': .25, 'r0': Quantity(1, 'au')})
    region.mask = model.gas['disk_weight']
    region.is_disk_region = True
    region.dust.set_distribution(opacity=opacity)

    component = model.dust._components[0]
    assert calls == [opacity]
    assert component.opacity is opacity
    assert component.grain_density == Quantity(1.45, 'g/cm^3')
    assert component.distribution.grain_density == Quantity(1.45, 'g/cm^3')
    assert all(grain.density_material == Quantity(1.45, 'g/cm^3')
               for grain in model.dust.bins.values())


def test_porosity_changes_settling_while_dhs_shape_keeps_bulk_density(material_params, make_spherical_model):
    """Lower bulk density gives a broader settled layer at fixed grain radius."""
    specifications = [
        DustOpacity(COMPACT),
        DustOpacity(COMPACT, porosity=.5),
        DustOpacity(COMPACT, method='dhs', fmax=.8),
    ]
    profiles, densities, reference_areas = [], [], []
    for opacity in specifications:
        model = _model(make_spherical_model)
        model.dust.set_distribution(
            amin=Quantity(90, 'um'), amax=Quantity(110, 'um'), nbin=1,
            opacity=opacity, mode='settling', alpha=.01,
        )
        component = model.dust._components[0]
        densities.append(component.grain_density.to('g/cm^3').magnitude)
        profiles.append(model.dust['bin_0']['density'].data.to('g/cm^3').magnitude.ravel())
        reference_areas.append(model.dust.h2_formation_reference_area_per_H().to('cm^2').magnitude)
        assert model.dust['bin_0'].opacity is opacity

    np.testing.assert_allclose(densities, [2.7, 1.35, 2.7])
    np.testing.assert_allclose(profiles[0], profiles[2])
    np.testing.assert_allclose(np.asarray(reference_areas)/reference_areas[0], [1., 2., 1.])
    midplane = 2
    assert profiles[1][midplane] < profiles[0][midplane]
    assert profiles[1][0]/profiles[1][midplane] > profiles[0][0]/profiles[0][midplane]


def test_add_to_disk_keeps_independent_disk_and_ism_materials(material_params, make_spherical_model):
    model = _model(make_spherical_model)
    disk_opacity = DustOpacity(COMPACT, porosity=.6)
    ism_opacity = DustOpacity(ICE, porosity=.1)
    model.dust.add_to_disk(mode='proportional', opacity=disk_opacity, ism_opacity=ism_opacity)

    assert [component.opacity for component in model.dust._components] == [disk_opacity, ism_opacity]
    np.testing.assert_allclose(
        [component.grain_density.to('g/cm^3').magnitude for component in model.dust._components],
        [1.08, 1.134],
    )


@pytest.mark.parametrize('mask_name', ['disk_mask', 'disk_weight'])
def test_ism_reference_sums_materials_without_applying_spatial_mask(material_params, mask_name, make_spherical_model):
    """Both ISM materials normalize the same local, physical-bin grain area."""
    for name in ('species', 'grain_density', 'amin', 'amax', 'nbins',
                 'pindex', 'dust_to_gas_ratio'):
        values = getattr(material_params, name)
        setattr(material_params, name, [*values, values[-1]])
    model = _model(make_spherical_model)
    shape = model.mesh.shape
    weight = np.linspace(0., 1., np.prod(shape)).reshape(shape)
    model.gas_register(mask_name, Field(
        mask_name, Quantity(weight, 'dimensionless'), model.mesh.axis_names()))
    populations = [
        (False, COMPACT, .01, .9, 1.1, 1),
        (True, COMPACT, .00625, .005, .25, 3),
        (True, ICE, .00375, .01, .2, 2),
    ]
    for complement, material, abundance, amin, amax, nbin in populations:
        model.dust.add_component_from_mask(
            mask_name, complement=complement, opacity=DustOpacity(material),
            dust_to_gas_ratio=abundance, amin=Quantity(amin, 'um'),
            amax=Quantity(amax, 'um'), nbin=nbin, power_index=3.5,
        )

    # Evaluate the physical projected area n_d*pi*a^2 per H nucleus directly
    # from every bin density; this includes each material's own bulk density.
    gas_density = model.gas['density'].data.to('g/cm^3').magnitude
    mass_per_H = 1.4 * Quantity(1, 'm_H').to('g').magnitude
    nH = gas_density / mass_per_H
    bin_areas = []
    for grain in model.dust.bins.values():
        radius = grain.size.to('cm').magnitude
        grain_mass = 4*np.pi/3 * radius**3 * grain.density_material.to('g/cm^3').magnitude
        grain_number_density = grain['density'].data.to('g/cm^3').magnitude / grain_mass
        bin_areas.append(grain_number_density * np.pi*radius**2 / nH)
    local_area = np.sum(bin_areas, axis=0)
    reference = model.dust.h2_formation_reference_area_per_H().to('cm^2').magnitude
    # The first cell contains complete ISM and no disc; a half-weight cell
    # still uses the same unmasked reference rather than half that reference.
    np.testing.assert_allclose(reference, local_area[0, 0, 0], rtol=1e-14)
    assert reference > np.sum(bin_areas[1:4], axis=0)[0, 0, 0]
    assert reference > np.sum(bin_areas[4:], axis=0)[0, 0, 0]
    rad = RadModel(model)
    np.testing.assert_allclose(
        rad.compute_h2_formation_surface_area().to('cm^2').magnitude,
        local_area, rtol=1e-14,
    )
    np.testing.assert_allclose(
        rad.compute_sigma_d_per_H_from_dust().to('cm^2').magnitude,
        local_area, rtol=1e-14,
    )


def test_multiple_unidentified_components_have_no_ism_reference(material_params, make_spherical_model):
    model = _model(make_spherical_model)
    model.dust.add_component_from_mask('disk_weight')
    model.dust.add_component_from_mask('disk_weight')
    with pytest.raises(RuntimeError, match='Cannot identify ISM dust reference'):
        model.dust.h2_formation_reference_area_per_H()


def test_conflicting_density_inputs_fail_without_creating_components(material_params, make_spherical_model):
    model = _model(make_spherical_model)
    opacity = DustOpacity(COMPACT)
    with pytest.raises(ValueError, match='Set density on opacity'):
        model.dust.set_distribution(opacity=opacity, grain_density=Quantity(5, 'g/cm^3'))
    with pytest.raises(ValueError, match='Set density on opacity'):
        model.dust.add_component_from_mask(
            'disk_weight', opacity=opacity, grain_density=Quantity(5, 'g/cm^3'))
    assert model.dust._components == []
    with pytest.raises(ValueError, match='ism_opacity requires'):
        model.dust.add_to_disk(include_ism=False, ism_opacity=opacity)


def test_clipping_preserves_materials_and_bulk_density_without_resolution(material_params, monkeypatch, make_spherical_model):
    model = _model(make_spherical_model)
    opacity = DustOpacity(COMPACT, porosity=.5, method='dhs', fmax=.7)
    model.dust.set_distribution(opacity=opacity)
    original = model.dust['bin_0']['density'].data.to('g/cm^3').magnitude

    def unexpected_resolution(*args, **kwargs):
        raise AssertionError('Clipping stored dust must not query material inputs')

    monkeypatch.setattr(DustOpacity, 'resolve_material', unexpected_resolution)
    clipped = model.clip_mesh(theta_min=Quantity(np.pi/2-.01, 'rad'))

    component = clipped.dust._components[0]
    assert component.opacity is opacity
    assert component.grain_density == Quantity(1.35, 'g/cm^3')
    assert clipped.dust['bin_0'].opacity is opacity
    assert clipped.dust['bin_0'].opacity_species == model.dust['bin_0'].opacity_species
    np.testing.assert_array_equal(
        clipped.dust['bin_0']['density'].data.to('g/cm^3').magnitude,
        original[:, 2:, :],
    )


def test_component_density_fields_sum_bins_per_component(material_params, make_spherical_model):
    """Dust.component_density_fields sums all size bins belonging to each component."""
    model = _model(make_spherical_model)
    assert model.dust.component_density_fields() == {}
    model.dust.add_component_from_mask("disk_weight", nbin=2)
    model.dust.add_component_from_mask("disk_weight", complement=True, nbin=1)

    comp_fields = model.dust.component_density_fields()
    assert set(comp_fields) == {0, 1}

    total = model.dust["density"].data.to("g/cm^3").magnitude
    comp_sum = (
        comp_fields[0].data.to("g/cm^3").magnitude
        + comp_fields[1].data.to("g/cm^3").magnitude
    )
    np.testing.assert_allclose(comp_sum, total, rtol=1e-14, atol=0.0)


def test_known_species_density_is_authoritative_with_warning() -> None:
    with pytest.warns(UserWarning, match="fixed intrinsic density"):
        rho_s = resolve_species_grain_density(
            COMPACT,
            Quantity(3.5, "g/cm^3"),
        )

    assert rho_s == Quantity(2.7, "g/cm^3")


def test_unknown_species_requires_explicit_grain_density() -> None:
    with pytest.raises(ValueError, match="requires grain_density"):
        resolve_species_grain_density("my_custom_species")

    rho_s = resolve_species_grain_density("my_custom_species", Quantity(3.1, "g/cm^3"))
    assert rho_s == Quantity(3.1, "g/cm^3")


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

    D_pah = model.gas["pah_abundance_rel_ism"].data.to("dimensionless").magnitude
    np.testing.assert_allclose(D_pah.reshape(-1), [1.0, 0.01, 0.505])
    assert "pah_density" in model.gas and "pah_density" not in model.dust


def test_multicomponent_and_empty_dust_container_contract(material_params, make_spherical_model) -> None:
    """Empty and mask-only multi-component Dust report membership and keys cleanly."""
    model = _model(make_spherical_model)
    assert model.dust.nbin == 0 and "density" not in model.dust and model.dust.keys() == []
    with pytest.raises(KeyError, match="No dust bins configured"):
        _ = model.dust["density"]

    model.dust.add_component_from_mask("disk_weight", complement=False, nbin=2)
    model.dust.add_component_from_mask("disk_weight", complement=True, nbin=1)

    assert model.dust.distribution is None and model.dust.nbin == 3
    assert "density" in model.dust and {"density", "bin_0", "bin_1", "bin_2"}.issubset(set(model.dust.keys()))
    total = model.dust["density"].data.to("g/cm^3").magnitude
    assert total.shape == model.mesh.shape and np.all(total > 0.0)
