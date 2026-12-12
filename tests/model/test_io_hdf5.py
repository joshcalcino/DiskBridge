"""Protect snapshot round trips of per-component materials and dust temperatures.

Tiny synthetic models check the persisted fields used by the canonical
all-grain temperature reduction without invoking RADMC-3D or chemistry.
"""

import h5py
import numpy as np

from diskbridge import DustOpacity, Quantity
from diskbridge.model.core import Model, SubModel
from diskbridge.model.dust import Dust
from diskbridge.model.field import Field
from diskbridge.model.io_hdf5 import load_model_hdf5
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.model import RadModel


def test_snapshot_preserves_bin_temperatures_and_effective_mean(tmp_path):
    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity([1.0, 2.0, 3.0], "au")),
        theta=Axis(edges=Quantity([0.2, 2.9], "rad")),
        phi=Axis(edges=Quantity([0.0, 2 * np.pi], "rad")),
    )
    model.coord_system = model.mesh.coord_system
    model.gas = SubModel(model)
    model.gas.register("density", Field(
        "density", Quantity(np.full(model.mesh.shape, 1.0e-15), "g/cm^3"),
        model.mesh.axis_names(),
    ))
    model.dust = Dust(model)
    model.dust.set_distribution(
        amin=Quantity(0.01, "micron"), amax=Quantity(1.0, "micron"), nbin=2,
        mode="proportional",
    )
    rad = RadModel(model, model_dir=tmp_path)
    temperatures = Quantity(np.array([20.0, 30.0, 60.0, 80.0]).reshape(
        (2,) + model.mesh.shape,
    ), "K")
    expected_mean = rad.set_dust_temperatures(temperatures)
    path = model.save_hdf5(tmp_path / "snapshot.h5")

    with h5py.File(path) as handle:
        assert set(handle["dust"]["temperatures"]) == {
            "temperature_bin_0", "temperature_bin_1",
        }
    restored = load_model_hdf5(path)
    restored_rad = RadModel(restored, model_dir=tmp_path)

    np.testing.assert_array_equal(
        restored_rad.dust_temperature_bins.to("K").magnitude,
        temperatures.to("K").magnitude,
    )
    np.testing.assert_allclose(
        restored_rad.ensure_dust_temperature().to("K").magnitude,
        expected_mean.to("K").magnitude,
    )


def test_snapshot_restores_opacity_and_porous_density_without_material_query(tmp_path, monkeypatch):
    """A saved dust state loads without its optical-constants file or executable."""
    optical_constants = tmp_path / 'custom.lnk'
    optical_constants.write_text('0.1 1.6 0.1\n1.0 1.6 0.1\n10.0 1.6 0.1\n')
    opacity = DustOpacity(
        optical_constants, density=Quantity(3.1, 'g/cm^3'), porosity=.4,
        method='dhs', fmax=.65,
    )
    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity([1., 2.], 'au')),
        theta=Axis(edges=Quantity([.2, 2.9], 'rad')),
        phi=Axis(edges=Quantity([0., 2*np.pi], 'rad')),
    )
    model.coord_system = model.mesh.coord_system
    model.gas = SubModel(model)
    model.gas.register('density', Field(
        'density', Quantity(np.full(model.mesh.shape, 1.e-15), 'g/cm^3'),
        model.mesh.axis_names(),
    ))
    model.dust = Dust(model)
    model.dust.set_distribution(
        amin=Quantity(.01, 'um'), amax=Quantity(1, 'um'), nbin=2, opacity=opacity,
    )
    expected_density = model.dust['bin_0']['density'].data.to('g/cm^3').magnitude
    path = model.save_hdf5(tmp_path / 'material.h5')
    optical_constants.unlink()

    def unexpected_resolution(*args, **kwargs):
        raise AssertionError('Loading saved dust must not query materials')

    monkeypatch.setattr(DustOpacity, 'resolve_material', unexpected_resolution)
    restored = load_model_hdf5(path)

    component = restored.dust._components[0]
    assert component.opacity.to_dict() == opacity.to_dict()
    assert np.isclose(component.grain_density.to('g/cm^3').magnitude, 1.86)
    for grain in restored.dust.bins.values():
        assert grain.opacity is component.opacity
        assert grain.density_material == component.grain_density
        assert grain.opacity_species == f'{component.opacity.species_name}{grain.bin_index}'
    np.testing.assert_array_equal(
        restored.dust['bin_0']['density'].data.to('g/cm^3').magnitude,
        expected_density,
    )


def test_snapshot_preserves_explicit_dust_density_fields_and_numeric_component_order(tmp_path):
    """Explicit density_bin_* fields and 11+ components round-trip in exact order."""
    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity([1.0, 2.0, 3.0], "au")),
        theta=Axis(edges=Quantity([0.2, 2.9], "rad")),
        phi=Axis(edges=Quantity([0.0, 2 * np.pi], "rad")),
    )
    model.coord_system = model.mesh.coord_system
    model.gas = SubModel(model)
    shape = model.mesh.shape
    axes = model.mesh.axis_names()
    model.gas.register(
        "density",
        Field("density", Quantity(np.full(shape, 1.0e-15), "g/cm^3"), axes),
    )
    model.gas.register(
        "disk_weight",
        Field("disk_weight", Quantity(np.ones(shape), "dimensionless"), axes),
    )
    model.dust = Dust(model)
    expected_dtg = [0.001 * (i + 1) for i in range(11)]
    for dtg in expected_dtg:
        model.dust.add_component_from_mask(
            "disk_weight",
            amin=Quantity(0.01, "micron"),
            amax=Quantity(1.0, "micron"),
            nbin=1,
            dust_to_gas_ratio=dtg,
            mode="proportional",
        )
    explicit_bin0 = np.array([[[3.5e-18]], [[7.2e-18]]], dtype=np.float64)
    model.dust.register(
        "density_bin_0",
        Field("density", Quantity(explicit_bin0, "g/cm^3"), axes),
    )

    path = model.save_hdf5(tmp_path / "transport_multi.h5")
    restored = load_model_hdf5(path)

    assert len(restored.dust._components) == 11
    np.testing.assert_allclose(
        [comp.dust_to_gas_ratio for comp in restored.dust._components],
        expected_dtg,
        rtol=1.0e-14,
    )
    assert "density_bin_0" in restored.dust
    np.testing.assert_allclose(
        restored.dust["bin_0"]["density"].data.to("g/cm^3").magnitude,
        explicit_bin0,
        rtol=1.0e-14,
    )
