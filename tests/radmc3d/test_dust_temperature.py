"""Protect all-grain dust temperatures with tiny synthetic dust populations.

The analytic cases cover locally absent bins, projected-area weighting, and
the exact reduction of a sum of bin-wise collisional exchange terms. Binary
round trips check species and cell ordering without running RADMC-3D.
"""

from pathlib import Path

import numpy as np
import pytest

from diskbridge._constants import M_H
from diskbridge._units import Quantity
from diskbridge.chemistry.models.gow17.model import _initial_gas_temperature
from diskbridge.model.core import Model, SubModel
from diskbridge.model.dust import Dust
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.data import RadData
from diskbridge.radmc3d.model import RadModel
from diskbridge.radmc3d.writer import RadWriter


def _two_population_model(*, reverse_bins: bool = False, nontrivial_axes: bool = False):
    model = Model()
    model.mesh = Mesh.cartesian(
        x=Axis(edges=Quantity(np.arange(5.0), "cm")),
        y=Axis(edges=Quantity(np.arange(3.0 if nontrivial_axes else 2.0), "cm")),
        z=Axis(edges=Quantity(np.arange(3.0 if nontrivial_axes else 2.0), "cm")),
    )
    model.coord_system = model.mesh.coord_system
    model.gas = SubModel(model)
    model.dust = Dust(model)
    shape = model.mesh.shape
    nH = np.broadcast_to(np.array([1.0e4, 1.0e4, 1.0e4, 0.0])[:, None, None], shape)
    mask = np.broadcast_to(np.array([1.0, 0.0, 0.5, 0.0])[:, None, None], shape)
    for name, values, unit in (
        ("density", nH * 1.4 * M_H, "g/cm^3"),
        ("disk_weight", mask, "dimensionless"),
    ):
        model.gas_register(
            name,
            Field(quantity=name, data=Quantity(values.copy(), unit), axis_order=model.mesh.axis_names()),
        )
    # Equal dust mass and material density give ten times as much area to the
    # ISM grain, whose representative radius is ten times smaller.
    populations = ((False, 0.9, 1.1), (True, 0.09, 0.11))
    for complement, amin, amax in populations[:: -1 if reverse_bins else 1]:
        model.dust.add_component_from_mask(
            "disk_weight",
            complement=complement,
            amin=Quantity(amin, "um"),
            amax=Quantity(amax, "um"),
            nbin=1,
            dust_to_gas_ratio=0.01,
        )
    return model


def _temperatures(model):
    values = np.array([[30.0, np.nan, 30.0, np.nan], [np.nan, 15.0, 15.0, np.nan]])
    return Quantity(np.broadcast_to(values[:, :, None, None], (2, *model.mesh.shape)).copy(), "K")


def test_area_mean_handles_disk_ism_mixture_and_dust_free_cells():
    model = _two_population_model()
    rad = RadModel(model)
    rad.set_dust_temperatures(_temperatures(model))

    sigma, temperature = rad.compute_gas_dust_surface_area_coupling()
    np.testing.assert_allclose(temperature.to("K").magnitude[:, 0, 0], [30.0, 15.0, 180.0 / 11.0, 10.0])
    assert sigma.to("cm^2").magnitude[3, 0, 0] == 0.0
    initial = _initial_gas_temperature(rad, rad.ensure_dust_temperature(), {"initial": "dust"})
    np.testing.assert_allclose(initial.to("K").magnitude, temperature.to("K").magnitude)

    # A common collision/accommodation prefactor cancels. The remaining heat
    # transfer must equal the sum over independent dust temperatures exactly.
    gas_temperature = np.full(model.mesh.shape, 60.0)
    nH = rad.ensure_nH().to("cm^-3").magnitude
    binwise_exchange = np.zeros(model.mesh.shape)
    for index in range(2):
        grain = model.dust[f"bin_{index}"]
        rho = grain["density"].data.to("g/cm^3").magnitude
        area = 3.0 * rho / (4.0 * grain.size.to("cm").magnitude * grain.density_material.to("g/cm^3").magnitude)
        present = area > 0.0
        binwise_exchange[present] += area[present] * (
            gas_temperature[present] - rad.dust_temperature_bins.to("K").magnitude[index][present]
        )
    reduced_exchange = nH * sigma.to("cm^2").magnitude * (gas_temperature - temperature.to("K").magnitude)
    np.testing.assert_allclose(reduced_exchange, binwise_exchange, rtol=1.0e-14)


def test_area_mean_is_independent_of_bin_order():
    model = _two_population_model()
    reference = RadModel(model)
    reference.set_dust_temperatures(_temperatures(model))

    reversed_model = _two_population_model(reverse_bins=True)
    reordered = RadModel(reversed_model)
    reordered.set_dust_temperatures(_temperatures(reversed_model)[::-1])
    for actual, expected in zip(
        reordered.compute_gas_dust_surface_area_coupling(),
        reference.compute_gas_dust_surface_area_coupling(),
    ):
        np.testing.assert_allclose(actual.magnitude, expected.magnitude)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0.0, -1.0])
def test_populated_bins_require_finite_positive_temperature(invalid):
    model = _two_population_model()
    temperatures = _temperatures(model)
    temperatures.magnitude[0, 0, 0, 0] = invalid
    with pytest.raises(ValueError):
        rad = RadModel(model)
        rad.set_dust_temperatures(temperatures)
        rad.compute_gas_dust_surface_area_coupling()


def test_species_temperatures_survive_binary_roundtrip_and_new_wrapper(tmp_path: Path):
    model = _two_population_model(nontrivial_axes=True)
    values = 10.0 + np.arange(2 * np.prod(model.mesh.shape)).reshape((2, *model.mesh.shape))
    temperatures = Quantity(values, "K")
    writer = RadWriter(model)
    writer.write_dust_temperature(temperatures, output_dir=tmp_path, nspec=2)
    path = tmp_path / "dust_temperature.bdat"

    np.testing.assert_array_equal(RadData(model, tmp_path).readDustTemp(path).magnitude, values)
    rad = RadModel(model, tmp_path)
    mean = rad.read_dust_temperature(path)
    np.testing.assert_array_equal(rad.dust_temperature_bins.magnitude, values)
    np.testing.assert_allclose(mean.magnitude, rad.compute_gas_dust_surface_area_coupling()[1].magnitude)

    inherited = RadModel(model, tmp_path)
    np.testing.assert_array_equal(inherited.dust_temperature_bins.magnitude, values)
    np.testing.assert_array_equal(inherited.ensure_dust_temperature().magnitude, mean.magnitude)


def test_mesh_temperature_cannot_replace_species_temperatures(tmp_path: Path):
    model = _two_population_model()
    rad = RadModel(model, tmp_path)
    mesh_temperature = Quantity(np.full(model.mesh.shape, 20.0), "K")
    with pytest.raises(ValueError):
        rad.set_dust_temperatures(mesh_temperature)
    with pytest.raises(ValueError):
        RadWriter(model).write_dust_temperature(mesh_temperature, output_dir=tmp_path, nspec=2)


def test_single_species_file_cannot_replace_a_multibin_solution(tmp_path: Path):
    model = _two_population_model()
    temperatures = Quantity(np.full((1, *model.mesh.shape), 20.0), "K")
    RadWriter(model).write_dust_temperature(temperatures, output_dir=tmp_path, nspec=1)
    with pytest.raises(ValueError):
        RadModel(model, tmp_path).read_dust_temperature(tmp_path / "dust_temperature.bdat")


def test_temperature_registration_owns_inputs_and_preserves_state_on_failure():
    model = _two_population_model()
    rad = RadModel(model)
    temperatures = _temperatures(model)
    expected_bins = temperatures.magnitude.copy()
    expected_mean = rad.set_dust_temperatures(temperatures).magnitude.copy()

    temperatures.magnitude[:] = 99.0
    np.testing.assert_array_equal(rad.dust_temperature_bins.magnitude, expected_bins)
    np.testing.assert_array_equal(rad.ensure_dust_temperature().magnitude, expected_mean)

    invalid = expected_bins.copy()
    invalid[1, 1, 0, 0] = np.nan  # The ISM population is present in this cell.
    with pytest.raises(ValueError):
        rad.set_dust_temperatures(Quantity(invalid, "K"))
    np.testing.assert_array_equal(rad.dust_temperature_bins.magnitude, expected_bins)
    np.testing.assert_array_equal(rad.ensure_dust_temperature().magnitude, expected_mean)


def test_dust_temperature_reader_rejects_ascii(tmp_path: Path):
    model = _two_population_model()
    path = tmp_path / "dust_temperature.dat"
    path.write_text("1\n4\n2\n" + "20\n" * 8)
    with pytest.raises(ValueError, match="binary"):
        RadData(model, tmp_path).readDustTemp(path)
