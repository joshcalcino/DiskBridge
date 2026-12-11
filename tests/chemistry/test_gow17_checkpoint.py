"""Tests for compact, restart-complete GOW17 checkpoints.

Protects exact HDF5 state round trips, mesh-coordinate validation, scientific
input invalidation (config, bin temperatures, and dust properties), CO-phase
projection on resume, and corrupted-file rejection.
"""

from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from diskbridge._units import Quantity
from diskbridge.chemistry.models.gow17.model import (
    I_CO_ICE,
    N_Y,
    _gow17_checkpoint_config,
    _load_gow17_checkpoint,
    _write_gow17_checkpoint,
)
from diskbridge.model.dust import DustBin
from diskbridge.model.dust_opacity import DustOpacity
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh


def _rad_model(tmp_path, *, offset: float = 0.0):
    mesh = Mesh(
        coord_system="cartesian",
        axes={
            "x": Axis(edges=Quantity(np.linspace(offset, offset + 3.0, 4), "au")),
            "y": Axis(edges=Quantity(np.linspace(-2.0, 2.0, 3), "au")),
            "z": Axis(edges=Quantity(np.linspace(-1.0, 1.0, 2), "au")),
        },
    )
    return SimpleNamespace(model=SimpleNamespace(mesh=mesh), model_dir=tmp_path)


def _checkpoint_config(tmp_path, *, fingerprint: str = "test-scientific-config"):
    return {
        "enabled": True,
        "resume": True,
        "path": tmp_path / "checkpoint",
        "every": 1,
        "config_fingerprint": fingerprint,
    }


def _add_dust(rad):
    class DustFields(dict):
        nbin = 2

        def _compute_bin_density(self, index):
            return self[f"density_bin_{index}"]

    dust = DustFields()
    dust.bins = {}
    for index, temperature in enumerate((20.0, 40.0)):
        dust[f"temperature_bin_{index}"] = Field(
            "dust_temperature", Quantity(np.full(rad.model.mesh.shape, temperature), "K"), rad.model.mesh.axis_names()
        )
        dust[f"density_bin_{index}"] = Field(
            "density", Quantity(np.full(rad.model.mesh.shape, 1.0e-18), "g/cm^3"), rad.model.mesh.axis_names()
        )
        dust.bins[f"bin_{index}"] = DustBin(
            parent_dust=dust, bin_index=index,
            size=Quantity(index + 1.0, "um"),
            size_min=Quantity(index + 0.5, "um"),
            size_max=Quantity(index + 1.5, "um"),
            mass_fraction=0.5,
            density_material=Quantity(2.7, "g/cm^3"),
            opacity=DustOpacity("mix_2species_60silicates_40carbons"),
        )
    rad.model.dust = dust
    return dust


def _write_dummy_checkpoint(rad, config, *, y=None, completed_updates: int = 1, total_updates: int = 3):
    ncells = int(np.prod(rad.model.mesh.shape))
    _write_gow17_checkpoint(
        rad,
        config,
        y=np.zeros((ncells, N_Y)) if y is None else y,
        theta_h2=np.ones(ncells),
        theta_co=np.ones(ncells),
        theta_c=np.ones(ncells),
        status=np.zeros(ncells, dtype=np.int32),
        completed_updates=completed_updates,
        total_updates=total_updates,
        t_target_yr=None,
        histories={},
    )


def test_compact_checkpoint_round_trip_preserves_restart_state(tmp_path):
    """Every array consumed by resume must round-trip without conversion loss."""
    rad = _rad_model(tmp_path)
    _add_dust(rad)
    config = _gow17_checkpoint_config(rad, {"checkpoint": {"enabled": True}})
    shape = rad.model.mesh.shape
    ncells = int(np.prod(shape))
    rng = np.random.default_rng(20260714)
    y = rng.normal(size=(ncells, N_Y))
    theta_h2, theta_co, theta_c = rng.random(ncells), rng.random(ncells), rng.random(ncells)
    status = rng.integers(-3, 5, size=ncells, dtype=np.int32)
    histories = {"d_h2_hist": [0.5, 0.1], "equilibrium_solver_diag_hist": {"calls": [2, 4]}}

    _write_gow17_checkpoint(
        rad, config, y=y, theta_h2=theta_h2, theta_co=theta_co, theta_c=theta_c,
        status=status, completed_updates=2, total_updates=5, t_target_yr=100.0, histories=histories,
    )

    assert sorted(p.name for p in config["path"].iterdir()) == ["gow17_state.h5"]
    with h5py.File(config["path"] / "gow17_state.h5", "r") as handle:
        assert set(handle) == {"histories_json", "status", "theta_c", "theta_co", "theta_h2", "y"}
        assert handle["y"].dtype == np.dtype("float64") and handle["status"].dtype == np.dtype("int32")

    restored = _load_gow17_checkpoint(rad, config, shape=shape, ncells=ncells, total_updates=5, enable_co_phase=True)
    assert restored is not None
    np.testing.assert_array_equal(restored.y, y)
    np.testing.assert_array_equal(restored.theta_h2, theta_h2)
    np.testing.assert_array_equal(restored.theta_co, theta_co)
    np.testing.assert_array_equal(restored.theta_c, theta_c)
    np.testing.assert_array_equal(restored.status, status)
    assert restored.completed_updates == 2 and restored.histories == histories


def test_checkpoint_rejects_same_shape_with_different_coordinates(tmp_path):
    """Shape equality alone must not permit resume on a different mesh."""
    rad = _rad_model(tmp_path)
    config = _checkpoint_config(tmp_path)
    shape = rad.model.mesh.shape
    ncells = int(np.prod(shape))
    _write_dummy_checkpoint(rad, config)

    shifted_rad = _rad_model(tmp_path, offset=0.25)
    with pytest.raises(ValueError, match="mesh coordinates"):
        _load_gow17_checkpoint(shifted_rad, config, shape=shape, ncells=ncells, total_updates=3, enable_co_phase=True)


def test_checkpoint_invalidates_on_changed_config_temperatures_and_dust(tmp_path):
    """Changed scientific config, bin temperatures, or dust properties force a fresh solve."""
    rad = _rad_model(tmp_path)
    dust = _add_dust(rad)
    settings = {"checkpoint": {"enabled": True}}
    base = _gow17_checkpoint_config(rad, settings, nside=4)
    shape = rad.model.mesh.shape
    ncells = int(np.prod(shape))
    _write_dummy_checkpoint(rad, base)

    # Any fingerprint mismatch starts fresh cleanly.
    assert _load_gow17_checkpoint(
        rad, dict(base, config_fingerprint="changed"), shape=shape, ncells=ncells, total_updates=3, enable_co_phase=True
    ) is None

    # Every physical dust/temperature mutation changes the checkpoint fingerprint.
    mutations = [
        lambda r, d: d["temperature_bin_1"].data.magnitude.__setitem__(Ellipsis, 41.0),
        lambda r, d: setattr(d.bins["bin_0"], "opacity", DustOpacity("mix_2species_ice70")),
        lambda r, d: setattr(d.bins["bin_0"], "opacity", DustOpacity(d.bins["bin_0"].opacity.material, porosity=0.25)),
        lambda r, d: d["density_bin_0"].data.magnitude.__imul__(2.0),
        lambda r, d: setattr(d.bins["bin_0"], "size", d.bins["bin_0"].size * 1.1),
        lambda r, d: setattr(d.bins["bin_0"], "mass_fraction", d.bins["bin_0"].mass_fraction * 1.1),
    ]
    for mutate in mutations:
        r_mut = _rad_model(tmp_path)
        d_mut = _add_dust(r_mut)
        mutate(r_mut, d_mut)
        assert _gow17_checkpoint_config(r_mut, settings, nside=4)["config_fingerprint"] != base["config_fingerprint"]


def test_checkpoint_disables_co_ice_when_active_config_does(tmp_path):
    """Resume projects saved state onto the active CO-phase choice."""
    rad = _rad_model(tmp_path)
    config = _checkpoint_config(tmp_path)
    shape = rad.model.mesh.shape
    ncells = int(np.prod(shape))
    y = np.zeros((ncells, N_Y))
    y[:, I_CO_ICE] = 0.25
    _write_dummy_checkpoint(rad, config, y=y)

    restored = _load_gow17_checkpoint(rad, config, shape=shape, ncells=ncells, total_updates=3, enable_co_phase=False)
    assert restored is not None
    np.testing.assert_array_equal(restored.y[:, I_CO_ICE], 0.0)


@pytest.mark.parametrize("corruption", ["missing_dataset", "wrong_shape"])
def test_checkpoint_rejects_corrupted_state_even_when_inputs_change(tmp_path, corruption):
    """Scientific invalidation must not hide an incomplete or malformed file."""
    rad = _rad_model(tmp_path)
    config = _checkpoint_config(tmp_path)
    shape = rad.model.mesh.shape
    ncells = int(np.prod(shape))
    _write_dummy_checkpoint(rad, config)

    with h5py.File(config["path"] / "gow17_state.h5", "a") as handle:
        del handle["theta_co"]
        if corruption == "wrong_shape":
            handle.create_dataset("theta_co", data=np.ones(ncells + 1))

    error = KeyError if corruption == "missing_dataset" else ValueError
    with pytest.raises(error, match="theta_co"):
        _load_gow17_checkpoint(
            rad, dict(config, config_fingerprint="changed"), shape=shape, ncells=ncells, total_updates=3, enable_co_phase=True
        )
