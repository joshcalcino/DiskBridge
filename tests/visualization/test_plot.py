"""Protect composable plonk-style Matplotlib plotting primitives on synthetic models.

Uses tiny synthetic spherical meshes with the non-interactive Agg backend to
verify Axes returns, multi-panel composition, curved-edge pcolormesh, contour
overlays, shared colorbars, symlog/linear zoom scaling, and profile plotting.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diskbridge._units import Quantity
from diskbridge.model.core import Model, SubModel
from diskbridge.model.field import Field
from diskbridge.model.mesh import Axis, Mesh
import diskbridge.visualization as viz


def _tiny_spherical_model() -> Model:
    model = Model()
    model.mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.array([1.0, 100.0, 50_000.0]), "au")),
        theta=Axis(edges=Quantity(np.array([0.4, 1.2, np.pi - 1.2, np.pi - 0.4]), "radian")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "radian")),
    )
    model.coord_system = model.mesh.coord_system
    model.gas = SubModel(model)

    chi_vals = np.zeros(model.mesh.shape, dtype=float)
    chi_vals[:, 1, :] = np.array(
        [0.0, 1.0e-300, 1.0e-20, 1.0e-8, 1.0, 1.0, 1.0, 1.0],
        dtype=float,
    ).reshape(2, 4)
    chi_vals[:, 0, :] = 1.0e-2
    chi_vals[:, 2, :] = 1.0e-2

    tgas_vals = np.full(model.mesh.shape, 50.0, dtype=float)
    tgas_vals[0, :, :] = 300.0
    mask_vals = np.zeros(model.mesh.shape, dtype=float)
    mask_vals[:, 1, :] = 1.0

    axes = model.mesh.axis_names()
    model.gas_register("chi", Field("chi", Quantity(chi_vals, "dimensionless"), axes))
    model.gas_register("gas_temperature", Field("gas_temperature", Quantity(tgas_vals, "K"), axes))
    model.gas_register("disk_weight", Field("disk_weight", Quantity(mask_vals, "dimensionless"), axes))
    return model


def test_plot_rz_composes_multipanel_with_contour_and_shared_colorbar() -> None:
    model = _tiny_spherical_model()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    try:
        ax0 = viz.plot_rz(
            model,
            "gas_temperature",
            coords="R-z",
            ax=axes[0],
            colorbar=False,
        )
        ax1 = viz.plot_rz(
            model,
            "chi",
            coords="R-z/R",
            ax=axes[1],
            colorbar=False,
        )
        viz.plot_contour(model, "disk_weight", coords="R-z", levels=(0.5,), ax=ax0)
        cbar = viz.colorbar(axes, label="shared")

        assert ax0 is axes[0]
        assert ax1 is axes[1]
        assert len(ax0.collections) >= 1
        assert cbar.ax.get_ylabel() == "shared"
    finally:
        plt.close(fig)


def test_plot_xy_caps_log_color_range_and_uses_symlog_axes() -> None:
    model = _tiny_spherical_model()
    ax = viz.plot_xy(
        model,
        "chi",
        log10=True,
        max_decades=8.0,
        symlog_linthresh=500.0,
    )
    try:
        assert ax.get_xscale() == "symlog"
        assert ax.get_yscale() == "symlog"
        vmin, vmax = ax.collections[0].get_clim()
        assert np.isclose(vmax - vmin, 8.0)
        assert vmax > -0.1
    finally:
        plt.close(ax.figure)


def test_plot_xy_zoom_uses_linear_spatial_axes() -> None:
    model = _tiny_spherical_model()
    ax = viz.plot_xy(
        model,
        "chi",
        xlim=(-1000.0, 1000.0),
        ylim=(-1000.0, 1000.0),
    )
    try:
        assert ax.get_xscale() == "linear"
        assert ax.get_yscale() == "linear"
        assert ax.get_xlim() == (-1000.0, 1000.0)
        assert ax.get_ylim() == (-1000.0, 1000.0)
    finally:
        plt.close(ax.figure)


def test_plot_profile_supports_overplotting_radial_and_vertical() -> None:
    model = _tiny_spherical_model()
    ax = viz.plot_profile(model, "gas_temperature", mode="midplane", label="midplane")
    try:
        viz.plot_profile(model, "gas_temperature", mode="volume_mean", ax=ax, label="vol")
        assert len(ax.lines) == 2
        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "log"
    finally:
        plt.close(ax.figure)

    ax_v = viz.plot_profile(model, "gas_temperature", radius=Quantity(50.0, "au"), z_coords="z/R")
    try:
        assert len(ax_v.lines) == 1
    finally:
        plt.close(ax_v.figure)
