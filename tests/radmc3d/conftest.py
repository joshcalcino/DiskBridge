"""Shared pytest fixtures for writing tiny synthetic RADMC-3D binary files."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _write_amr_grid(
    path: Path,
    nx: int,
    ny: int,
    nz: int,
    *,
    coord_system: int = 1,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x_line = " ".join(str(float(i)) for i in range(nx + 1))
    y_line = " ".join(str(float(i)) for i in range(ny + 1))
    z_line = " ".join(str(float(i)) for i in range(nz + 1))
    path.write_text(
        "\n".join(
            [
                "1",
                "0",
                str(int(coord_system)),
                "0",
                "1 1 1",
                f"{nx} {ny} {nz}",
                x_line,
                y_line,
                z_line,
            ]
        )
        + "\n"
    )
    return path


def _write_scalar_binp(path: Path, values: np.ndarray | list[float]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype=np.float64).ravel()
    with path.open("wb") as handle:
        np.asarray([1, 8, arr.size], dtype=np.int64).tofile(handle)
        arr.tofile(handle)
    return path


def _write_vector_binp(path: Path, values: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected vector array of shape (ncells, 3), got {arr.shape}")
    with path.open("wb") as handle:
        np.asarray([1, 8, arr.shape[0]], dtype=np.int64).tofile(handle)
        arr.reshape(-1).tofile(handle)
    return path


def _write_temperature_binary(
    path: Path,
    ncells: int,
    nspec: int = 1,
    *,
    values: np.ndarray | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (
        np.ones(nspec * ncells, dtype=np.float64)
        if values is None
        else np.asarray(values, dtype=np.float64).ravel()
    )
    with path.open("wb") as handle:
        np.asarray([1, 8, ncells, nspec], dtype=np.int64).tofile(handle)
        arr.tofile(handle)
    return path


def _write_mean_intensity(
    path: Path,
    values: np.ndarray,
    *,
    frequencies: np.ndarray | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (nwav, ncells) array, got {arr.shape}")
    nwav, ncells = arr.shape
    freqs = (
        np.linspace(1.0e15, 2.0e15, nwav, dtype=np.float64)
        if frequencies is None
        else np.asarray(frequencies, dtype=np.float64)
    )
    with path.open("wb") as handle:
        np.asarray([2, 8, ncells, nwav], dtype=np.int64).tofile(handle)
        freqs.tofile(handle)
        arr.tofile(handle)
    return path


@pytest.fixture
def radmc_io() -> SimpleNamespace:
    """Return binary RADMC-3D test file writers."""
    return SimpleNamespace(
        write_amr_grid=_write_amr_grid,
        write_scalar_binp=_write_scalar_binp,
        write_vector_binp=_write_vector_binp,
        write_temperature_binary=_write_temperature_binary,
        write_mean_intensity=_write_mean_intensity,
    )
