"""Tests for RADMC-3D dust output binary headers, dustopac, and opacity file tracking."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.model.dust_opacity import DustOpacity
from diskbridge.model.field import Field
from diskbridge.radmc3d.writer import RadWriter


class _DummyDustBin:
    def __init__(self, size_um: float, density: Field, species_name: str):
        self.size = Quantity(size_um, "micron")
        self.opacity = DustOpacity(material="mix_2species_60silicates_40carbons")
        self.opacity_species = species_name
        self.size_min = Quantity(size_um * 0.5, "micron")
        self.density_material = Quantity(2.7, "g/cm^3")
        self.species_grain_density = Quantity(2.7, "g/cm^3")
        self._density = density

    def __getitem__(self, key: str) -> Field:
        if key != "density":
            raise KeyError(key)
        return self._density


def _attach_dummy_dust(model, species_names: list[str]) -> None:
    density = Field(
        quantity="density",
        data=Quantity(np.ones(model.mesh.shape), "g/cm^3"),
        axis_order=model.mesh.axis_names(),
    )
    model.dust = SimpleNamespace(
        nbin=len(species_names),
        bins={
            f"bin_{i}": _DummyDustBin(float(i + 1), density, name)
            for i, name in enumerate(species_names)
        },
    )


@pytest.mark.parametrize(
    ("scat_mode", "prefix", "inputstyle"),
    [(0, "dustkappa", "1"), (5, "dustkapscatmat", "10")],
)
def test_dust_outputs_match_bin_count_species_order_and_scattering_mode(
    tmp_path: Path,
    monkeypatch,
    make_cartesian_model,
    scat_mode: int,
    prefix: str,
    inputstyle: str,
) -> None:
    """dust_density.binp, dustopac.inp, and emitted opacity files stay aligned across modes."""
    model = make_cartesian_model(nx=1, ny=1, nz=1)
    species_names = ["silicate0", "carbon1"]
    _attach_dummy_dust(model, species_names)
    writer = RadWriter(model)
    writer.params = SimpleNamespace(
        species="mix_2species_60silicates_40carbons",
        opacity_dir="data/opac",
        lambda_min=Quantity(0.1, "micron"),
        lambda_max=Quantity(10.0, "micron"),
        n_lambda=3,
        scat_mode=scat_mode,
        nbcores=2,
    )

    calls = []

    def fake_optool(opacity, grain_size, wavelengths, output_dir, **kwargs):
        calls.append((opacity, grain_size, wavelengths, kwargs))
        file_prefix = "dustkapscatmat" if kwargs["scattering_mode"] >= 3 else "dustkappa"
        path = Path(output_dir) / f"{file_prefix}_{kwargs['species_name']}.inp"
        path.write_text("native executable output\n")
        return path

    monkeypatch.setattr("diskbridge.radmc3d.writer.write_dust_opacity", fake_optool)

    writer.write_dust_density(tmp_path)
    writer.write_dustopac(tmp_path, scattering_mode=scat_mode)
    writer.compute_and_write_dust_opacities(tmp_path, executable="/chosen/optool", threads=1)

    inputs = tmp_path / "radmc3d_inputs"
    with (inputs / "dust_density.binp").open("rb") as f:
        header = np.fromfile(f, dtype=np.int64, count=4)
    np.testing.assert_array_equal(header, np.array([1, 8, 1, 2], dtype=np.int64))

    rows = (inputs / "dustopac.inp").read_text().splitlines()
    assert int(rows[1]) == 2
    assert rows[3] == rows[7] == inputstyle
    assert (rows[5], rows[9]) == ("silicate0", "carbon1")

    expected_files = {f"{prefix}_{name}.inp" for name in species_names}
    assert expected_files.issubset(set(writer.written_files))
    assert {path.name for path in inputs.glob(f"{prefix}_*.inp")} == expected_files
    assert len(calls) == 2
    assert calls[0][1] == Quantity(1.0, "micron")
    np.testing.assert_allclose(calls[0][2].to("micron").magnitude, [0.1, 1.0, 10.0])
    assert all(call[3]["executable"] == "/chosen/optool" and call[3]["threads"] == 1 for call in calls)
