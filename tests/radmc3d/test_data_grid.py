"""Tests for RADMC-3D data/grid consistency checks.

These tests write tiny synthetic RADMC-3D-like files and assert that readers
reject outputs whose cell counts do not match the model mesh.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from diskbridge.radmc3d.data import RadData, read_levelpop_dat
from diskbridge.radmc3d.writer import RadWriter


def test_dust_temperature_cell_count_must_match_model_mesh(
    tmp_path: Path,
    make_cartesian_model,
    radmc_io,
) -> None:
    model = make_cartesian_model(2, 2, 1)
    data = RadData(model, tmp_path)
    radmc_io.write_amr_grid(tmp_path / "radmc3d_inputs" / "amr_grid.inp", 2, 2, 1)
    radmc_io.write_temperature_binary(tmp_path / "dust_temperature.bdat", ncells=2)

    with pytest.raises(ValueError, match="RADMC-3D grid mismatch.*file has 2 cells"):
        data.readDustTemp(fname=tmp_path / "dust_temperature.bdat")


def test_mean_intensity_cell_count_must_match_amr_grid(
    tmp_path: Path,
    make_cartesian_model,
    radmc_io,
) -> None:
    model = make_cartesian_model(2, 1, 1)
    data = RadData(model, tmp_path)
    radmc_io.write_amr_grid(tmp_path / "radmc3d_inputs" / "amr_grid.inp", 2, 2, 1)
    radmc_io.write_mean_intensity(
        tmp_path / "radmc3d_outputs" / "mean_intensity.bout",
        np.ones((2, 2), dtype=np.float64),
    )

    with pytest.raises(ValueError, match="amr_grid\\.inp.*expects 4"):
        data.read_mean_intensity_file(tmp_path / "radmc3d_outputs" / "mean_intensity.bout")


def test_mean_intensity_rejects_ascii_file(
    tmp_path: Path,
    make_cartesian_model,
) -> None:
    model = make_cartesian_model(2, 1, 1)
    data = RadData(model, tmp_path)
    ascii_path = tmp_path / "mean_intensity.out"
    ascii_path.write_text("2\n2\n1\n1.0e15\n1.0\n2.0\n")

    with pytest.raises(ValueError, match="binary \\.bout"):
        data.read_mean_intensity_file(ascii_path)


def test_levelpop_dat_streaming_reader_round_trips_writer(tmp_path: Path) -> None:
    expected = np.array([[1.0, 2.5, 3.25], [4.0, 5.5, 6.75]], dtype=np.float64)
    levels = np.array([1, 2, 3], dtype=np.int64)
    path = RadWriter.write_levelpop_dat(
        tmp_path / "levelpop_co.dat",
        levelpop_cm3_radmc_order=expected,
        level_numbers_1based=levels,
    )

    n_cells, n_levels, read_levels, populations = read_levelpop_dat(path)

    assert (n_cells, n_levels) == (2, 3)
    np.testing.assert_array_equal(read_levels, levels)
    np.testing.assert_allclose(populations, expected, rtol=0.0, atol=1e-15)
