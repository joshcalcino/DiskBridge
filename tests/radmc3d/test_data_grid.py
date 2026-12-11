"""Tests for RADMC-3D data/grid consistency checks.

These tests write tiny synthetic RADMC-3D-like files and assert that readers
reject outputs whose cell counts do not match the model mesh.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from diskbridge.radmc3d.data import RadData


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
