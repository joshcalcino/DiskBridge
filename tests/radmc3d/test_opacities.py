"""Tests for Optool opacity specification, material resolution, and native table generation.

Synthetic executables test deterministic orchestration without an installation.
Two small real-optool smoke tests run when ``OPTOOL_EXECUTABLE`` or ``PATH``
supplies the binary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.model.dust_opacity import DustOpacity, resolve_optool_executable
from diskbridge.radmc3d.dustkappa_reader import read_dustkappa
from diskbridge.radmc3d.opacities import write_dust_opacity


@pytest.fixture
def optical_file(tmp_path):
    path = tmp_path / "optical constants.lnk"
    path.write_text("0.1 1.7 0.1\n1 1.7 0.1\n10 1.7 0.1\n")
    return path


@pytest.fixture
def fake_optool(tmp_path):
    """Record argv and staged physical inputs before emitting a synthetic table."""
    capture = tmp_path / "capture.json"
    script = tmp_path / "fake optool"
    script.write_text(f"""#!{sys.executable}
import json, os, pathlib, sys
args = sys.argv[1:]
if '-version' in args:
    print('optool test 1.10')
    raise SystemExit(0)
def arg(key): return args[args.index(key)+1]
size = pathlib.Path(arg('-a')).read_text().splitlines()
wave = pathlib.Path(arg('-l')).read_text().splitlines()
material = pathlib.Path(arg('-c'))
optical_rows = material.read_text().splitlines()
first = 0
while optical_rows[first].lstrip().startswith(('#','!','*')):
    first += 1
header = list(map(float, optical_rows[first].split()))
if len(header) != 2:
    raise ValueError('native optool requires count/density header after leading comments')
samples = [list(map(float, row.split())) for row in optical_rows[first+1:]]
if len(samples) != int(header[0]) or any(len(row) != 3 for row in samples):
    raise ValueError('native optool requires contiguous numeric optical rows')
record = dict(argv=args, sizes=[list(map(float, row.split())) for row in size[1:]],
              wavelengths=[float(row) for row in wave[1:]],
              material=material.read_text(), threads=os.environ['OMP_NUM_THREADS'])
pathlib.Path({str(capture)!r}).write_text(json.dumps(record))
directory = pathlib.Path(arg('-o'))
name = arg('-radmc')
n = int(wave[0])
if '-s' in args:
    angles = int(arg('-s')) + 1
    text = f'1\\n{{n}}\\n{{angles}}\\n' + ''.join(f'{{w}} 2 3 0\\n' for w in wave[1:])
    text += ''.join(f'{{180*i/(angles-1)}}\\n' for i in range(angles)) + '1 0 1 1 0 1\\n' * (n * angles)
    prefix = 'dustkapscatmat'
else:
    text = f'3\\n{{n}}\\n' + ''.join(f'{{w}} 2 3 0\\n' for w in wave[1:])
    prefix = 'dustkappa'
(directory / f'{{prefix}}_{{name}}.inp').write_text(text)
""")
    script.chmod(0o755)
    return script, capture


@pytest.fixture
def real_optool():
    selected = os.environ.get("OPTOOL_EXECUTABLE") or shutil.which("optool")
    if not selected:
        pytest.skip("standalone optool is not configured")
    return resolve_optool_executable(selected)


def _parse_matrix_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [r.strip() for r in path.read_text().splitlines() if r.strip() and not r.lstrip().startswith("#")]
    nlam, nang = int(rows[1]), int(rows[2])
    table = np.array([list(map(float, r.split())) for r in rows[3 : 3 + nlam]])
    angles = np.array(list(map(float, rows[3 + nlam : 3 + nlam + nang])))
    matrix = np.array([list(map(float, r.split())) for r in rows[3 + nlam + nang :]]).reshape(nlam, nang, 6)
    return table, angles, matrix


def _matrix_moments(angles: np.ndarray, z11: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.cos(np.deg2rad(angles))
    dmu = np.abs(np.diff(mu))
    phase_weight = 0.5 * (z11[:, :-1] + z11[:, 1:]) * dmu
    ksca = 2.0 * np.pi * np.sum(phase_weight, axis=1)
    g = np.sum(phase_weight * 0.5 * (mu[:-1] + mu[1:]), axis=1) / np.sum(phase_weight, axis=1)
    return ksca, g


def test_specification_normalization_roundtrip_and_species_names(tmp_path, fake_optool):
    opacity = DustOpacity({"c-z": 4, "pyr-mg70": 6}, method="dhs", porosity=0.2)
    assert opacity.fmax == 0.8
    assert dict(opacity.material) == {"c-z": 0.4, "pyr-mg70": 0.6}
    assert DustOpacity.from_dict(opacity.to_dict()) == opacity
    assert opacity.species_name == DustOpacity({"pyr-mg70": 6, "c-z": 4}, method="dhs", porosity=0.2).species_name

    long_path = tmp_path / ("long_material_" * 12 + ".lnk")
    long_path.write_text("0.1 1.7 .1\n1 1.7 .1\n10 1.7 .1\n")
    long_op = DustOpacity(long_path, density=Quantity(2.7, "g/cm^3"))
    assert len(long_op.species_name) <= 39
    assert long_op.species_name == DustOpacity.from_dict(long_op.to_dict()).species_name
    with pytest.raises(ValueError, match="50-character"):
        write_dust_opacity(
            long_op, Quantity(1, "um"), Quantity([1, 2], "um"), tmp_path,
            species_name="a" * 51, scattering_mode=5, executable=fake_optool[0],
        )


def test_optical_axis_specification_keeps_one_material_density(tmp_path):
    """Optical axes describe one grain, not two masses or an EMT mixture."""
    parallel, perpendicular = tmp_path / "parallel.lnk", tmp_path / "perpendicular.lnk"
    parallel.write_text("3 2.16\n.1 1.7 .1\n1 1.7 .1\n10 1.7 .1\n")
    perpendicular.write_text("3 2.16\n.1 1.9 .2\n1 1.9 .2\n10 1.9 .2\n")
    material = {str(parallel): 1 / 3, str(perpendicular): 2 / 3}
    opacity = DustOpacity(material, orientation_average=True)
    assert opacity.resolve_material()[1].to("g/cm^3").magnitude == pytest.approx(2.16)
    assert opacity.species_name != DustOpacity(material).species_name
    perpendicular.write_text("3 3.1\n.1 1.9 .2\n1 1.9 .2\n10 1.9 .2\n")
    with pytest.raises(ValueError, match="same material density"):
        opacity.resolve_material()


@pytest.mark.parametrize(
    "settings",
    [
        {"material": {"first.lnk": 0.5, "second.lnk": 0.5}, "orientation_average": True},
        {"material": {"first.lnk": 1 / 3, "second.lnk": 2 / 3}, "porosity": 0.2, "orientation_average": True},
        {"material": {"first.lnk": 1 / 3, "second.lnk": 2 / 3}, "method": "dhs", "orientation_average": True},
        {"material": "c-z", "orientation_average": True},
        {"method": "unknown"},
        {"method": "mie", "fmax": 0.8},
        {"porosity": 1},
        {"n_angles": 181},
        {"size_width": -0.1},
        {"size_samples": 1},
        {"material": {"c-z": 0}},
        {"density": 2.7},
    ],
)
def test_invalid_physical_settings_are_rejected(settings):
    arguments = {"material": "c-z", **settings}
    with pytest.raises((ValueError, TypeError)):
        DustOpacity(**arguments)


@pytest.mark.parametrize("mode", [0, 5])
def test_optical_axis_cross_sections_and_dimensional_matrices_are_averaged(tmp_path, mode):
    """Random-axis averaging weights cross sections and Z directly, and g by scattering."""
    parallel, perpendicular = tmp_path / "parallel.lnk", tmp_path / "perpendicular.lnk"
    for path, index in ((parallel, 1.7), (perpendicular, 1.9)):
        path.write_text(f"3 2.16\n.1 {index} .1\n1 {index} .1\n10 {index} .1\n")
    binary = tmp_path / "axis_optool"
    binary.write_text(f"""#!{sys.executable}
import math, pathlib, sys
args = sys.argv[1:]
if '-version' in args:
    print('synthetic optical axes 1.0')
    raise SystemExit(0)
def arg(key): return args[args.index(key)+1]
index = float(pathlib.Path(arg('-c')).read_text().splitlines()[1].split()[1])
kabs, ksca, beta = (2., 3., .2) if index < 1.8 else (8., 12., .8)
waves = pathlib.Path(arg('-l')).read_text().splitlines()[1:]
matrix = '-s' in args
nang = int(arg('-s')) + 1 if matrix else 181
angles = [180 * i / (nang - 1) for i in range(nang)]
mu = [math.cos(math.radians(theta)) for theta in angles]
phase = [1 + beta * m for m in mu]
integral = sum((phase[i] + phase[i+1]) * .5 * (mu[i] - mu[i+1]) for i in range(nang - 1))
g = sum((phase[i] + phase[i+1]) * .5 * (mu[i] + mu[i+1]) * .5 * (mu[i] - mu[i+1]) for i in range(nang - 1)) / integral
prefix = 'dustkapscatmat' if matrix else 'dustkappa'
lines = ['1', str(len(waves)), str(nang)] if matrix else ['3', str(len(waves))]
lines += [f'{{wave}} {{kabs}} {{ksca}} {{g}}' for wave in waves]
if matrix:
    lines += list(map(str, angles))
    for _ in waves:
        for p in phase:
            z = ksca * p / (2 * math.pi * integral)
            lines.append(' '.join(str(z * c) for c in (1., -.2, 1., .8, .1, .8)))
pathlib.Path(arg('-o'), prefix + '_' + arg('-radmc') + '.inp').write_text('\\n'.join(lines) + '\\n')
""")
    binary.chmod(0o755)

    opacity = DustOpacity({str(parallel): 1 / 3, str(perpendicular): 2 / 3}, orientation_average=True, size_width=0, n_angles=36)
    output = write_dust_opacity(
        opacity, Quantity(0.1, "um"), Quantity([0.1, 1.0, 10.0], "um"), tmp_path / "average",
        species_name="graphite", scattering_mode=mode, executable=binary,
    )
    wavelength, absorption, scattering, asymmetry = read_dustkappa(output)
    np.testing.assert_array_equal(wavelength, [0.1, 1.0, 10.0])
    np.testing.assert_allclose(absorption, 6.0)
    np.testing.assert_allclose(scattering, 9.0)

    expected = [
        write_dust_opacity(
            DustOpacity(path, size_width=0, n_angles=36), Quantity(0.1, "um"),
            Quantity([0.1, 1.0, 10.0], "um"), tmp_path / f"ref_{i}",
            species_name="axis", scattering_mode=mode, executable=binary,
        )
        for i, path in enumerate((parallel, perpendicular))
    ]
    axis_tables = [read_dustkappa(path) for path in expected]
    np.testing.assert_allclose(asymmetry, (axis_tables[0][3] + 8 * axis_tables[1][3]) / 9)

    if mode == 5:
        _, angles, matrix = _parse_matrix_table(output)
        np.testing.assert_allclose(matrix, (_parse_matrix_table(expected[0])[2] + 2 * _parse_matrix_table(expected[1])[2]) / 3)
        ksca_int, g_int = _matrix_moments(angles, matrix[:, :, 0])
        np.testing.assert_allclose(ksca_int, scattering, rtol=1e-12)
        np.testing.assert_allclose(g_int, asymmetry, rtol=1e-12)
    assert sorted(p.name for p in output.parent.glob("dust*.inp")) == [output.name]


def test_registered_and_external_density_resolution(optical_file, monkeypatch):
    monkeypatch.setattr("diskbridge.model.dust_opacity.subprocess.run", lambda *a, **k: pytest.fail("must not execute optool"))
    arguments, density = DustOpacity("mix_2species_60silicates_40carbons", porosity=0.25).resolve_material()
    assert density.to("g/cm^3").magnitude == pytest.approx(2.7 * 0.75)
    assert arguments[0] == "-c" and Path(arguments[1]).is_file()
    with pytest.warns(UserWarning, match="fixed intrinsic density"):
        _, fixed = DustOpacity("mix_2species_60silicates_40carbons", density=Quantity(3.5, "g/cm^3")).resolve_material()
    assert fixed.to("g/cm^3").magnitude == pytest.approx(2.7)

    ext = DustOpacity(optical_file, density=Quantity(3100, "kg/m^3"), porosity=0.4)
    assert ext.resolve_material()[1].to("g/cm^3").magnitude == pytest.approx(1.86)
    with pytest.raises(ValueError, match="density metadata"):
        DustOpacity(optical_file).resolve_material()
    header_file = optical_file.parent / "header.lnk"
    header_file.write_text("3 3.1\n" + optical_file.read_text())
    assert DustOpacity(header_file, porosity=0.4).resolve_material()[1].magnitude == pytest.approx(1.86)
    with pytest.raises(ValueError, match="differs"):
        DustOpacity(header_file, density=Quantity(2, "g/cm^3")).resolve_material()


def test_native_execution_preserves_units_weights_and_authoritative_density(tmp_path, optical_file, fake_optool):
    binary, capture = fake_optool
    opacity = DustOpacity(optical_file, density=Quantity(2.7, "g/cm^3"), porosity=0.2, size_samples=5)
    original = optical_file.read_bytes()
    result = write_dust_opacity(
        opacity, Quantity(1e-4, "cm"), Quantity([500, 1000, 2000], "nm"),
        tmp_path / "outputs with spaces", species_name="grain_0", scattering_mode=0,
        threads=2, executable=binary, bulk_density=Quantity(1.6, "g/cm^3"),
    )
    assert result.name == "dustkappa_grain_0.inp"
    record = json.loads(capture.read_text())
    assert record["threads"] == "2" and record["wavelengths"] == [0.5, 1, 2]
    sizes = np.array(record["sizes"])
    mass_weights = sizes[:, 1] * sizes[:, 0] ** 3
    mass_weights /= mass_weights.sum()
    reference = np.exp(-0.5 * (np.log(sizes[:, 0] / 1.0) / 0.05) ** 2)
    reference /= reference.sum()
    np.testing.assert_allclose(mass_weights, reference)
    assert float(record["material"].splitlines()[0].split()[1]) == pytest.approx(1.6 / 0.8)
    assert optical_file.read_bytes() == original
    # Changing scattering mode replaces only this species' old table.
    matrix = write_dust_opacity(
        opacity, Quantity(1, "um"), Quantity([0.5, 1, 2], "um"), result.parent,
        species_name="grain_0", scattering_mode=5, executable=binary,
    )
    assert matrix.is_file() and not result.exists()


@pytest.mark.parametrize("has_header", [False, True])
def test_external_optical_comments_are_normalized_only_in_private_input(tmp_path, fake_optool, has_header):
    """Blank-separated leading comments must not reach optool's numeric reader."""
    binary, capture = fake_optool
    source = tmp_path / "commented.lnk"
    data = ["0.1 1.7 0.1", "1 1.8 0.2", "10 1.9 0.3"]
    source.write_text(
        "# Material\n\n# Additional metadata\n! Description\n"
        + ("3 2.7\n" if has_header else "")
        + data[0] + "\n\n# Interior note\n" + data[1] + "\n* Another note\n" + data[2] + "\n"
    )
    original = source.read_bytes()
    output = write_dust_opacity(
        DustOpacity(source, density=Quantity(2.7, "g/cm^3")),
        Quantity(0.1, "um"), Quantity([0.1, 1.0, 10.0], "um"), tmp_path / "outputs",
        species_name="grain", scattering_mode=0, executable=binary,
    )
    staged = json.loads(capture.read_text())["material"].splitlines()
    assert list(map(float, staged[0].split())) == [3.0, 2.7]
    assert staged[1:] == data
    assert source.read_bytes() == original and output.is_file()


@pytest.mark.parametrize("orientation_average", [False, True])
def test_failed_process_preserves_existing_product(tmp_path, optical_file, orientation_average):
    binary = tmp_path / "failure"
    binary.write_text(f'#!{sys.executable}\nimport sys\nprint("bad material", file=sys.stderr)\nsys.exit(7)\n')
    binary.chmod(0o755)
    output = tmp_path / "outputs"
    output.mkdir()
    retained = output / "dustkappa_grain.inp"
    retained.write_text("retained")
    if orientation_average:
        parallel, perpendicular = tmp_path / "parallel.lnk", tmp_path / "perpendicular.lnk"
        for p in (parallel, perpendicular):
            p.write_text("3 2.7\n" + optical_file.read_text())
        opacity = DustOpacity({str(parallel): 1 / 3, str(perpendicular): 2 / 3}, orientation_average=True)
    else:
        opacity = DustOpacity(optical_file, density=Quantity(2.7, "g/cm^3"))
    with pytest.raises(RuntimeError, match="exit status 7.*bad material"):
        write_dust_opacity(
            opacity, Quantity(1, "um"), Quantity([1, 2], "um"), output,
            species_name="grain", scattering_mode=0, executable=binary,
        )
    assert retained.read_text() == "retained"


@pytest.mark.parametrize("method,mode", [("mie", 0), ("dhs", 5)])
def test_real_optool_native_tables_and_matrix_normalization(tmp_path, optical_file, real_optool, method, mode):
    opacity = DustOpacity(optical_file, density=Quantity(2.7, "g/cm^3"), method=method, size_samples=3, n_angles=36)
    table = write_dust_opacity(
        opacity, Quantity(0.1, "um"), Quantity([0.5, 1, 2], "um"), tmp_path,
        species_name="test", scattering_mode=mode, executable=real_optool,
    )
    if mode == 0:
        wavelength, kabs, ksca, asymmetry = read_dustkappa(table)
        np.testing.assert_allclose(wavelength, [0.5, 1, 2])
        assert np.all(kabs > 0) and np.all(ksca > 0) and np.all(np.abs(asymmetry) <= 1)
    else:
        op_rows, angles, matrix = _parse_matrix_table(table)
        ksca_int, _ = _matrix_moments(angles, matrix[:, :, 0])
        np.testing.assert_allclose(ksca_int, op_rows[:, 2], rtol=2e-6)
        assert np.all(np.isfinite(matrix))


def test_real_high_porosity_and_reproducible_output_bytes(tmp_path, real_optool):
    """Extreme porosity keeps positive density, and temporary paths do not alter output bytes."""
    material = {"pyr-mg70": 0.6, "c-z": 0.4}
    compact = DustOpacity(material).resolve_material(executable=real_optool)[1]
    porous = DustOpacity(material, porosity=0.999, size_width=0, n_angles=36)
    density = porous.resolve_material(executable=real_optool)[1]
    assert density.to("g/cm^3").magnitude > 0 and density == compact * (1 - 0.999)

    first = write_dust_opacity(
        porous, Quantity(0.1, "um"), Quantity([1, 2], "um"), tmp_path / "first",
        species_name="porous", scattering_mode=5, executable=real_optool,
    )
    second = write_dust_opacity(
        porous, Quantity(0.1, "um"), Quantity([1, 2], "um"), tmp_path / "second",
        species_name="porous", scattering_mode=5, executable=real_optool,
    )
    assert first.read_bytes() == second.read_bytes()
    op_rows, _, _ = _parse_matrix_table(first)
    assert np.all(np.isfinite(op_rows)) and np.all(op_rows[:, 1:3] > 0)
