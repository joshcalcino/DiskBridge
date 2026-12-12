"""Protect FARGO3D snapshot edge loading, azimuthal ordering, and frame shifts.

These tests use tiny synthetic FARGO3D binary directories without external
simulation outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from diskbridge.model.readers.fargo import read_fargo_snapshot


def _write_fargo_3d_snapshot(
    directory: Path,
    *,
    nrad: int = 2,
    nsec: int = 4,
    ncol: int = 3,
    omegaframe: float = 0.0,
    write_domain_files: bool = True,
    phi_start: float = 0.0,
    density: np.ndarray | None = None,
    vphi: np.ndarray | None = None,
    gasenergy: np.ndarray | None = None,
    theta_edges: np.ndarray | None = None,
) -> None:
    """Write a minimal synthetic 3D FARGO3D snapshot (arrays in (ncol, nrad, nsec))."""
    directory.mkdir(parents=True, exist_ok=True)
    r_active = np.linspace(1.0, 3.0, nrad + 1)
    if theta_edges is None:
        theta_active = np.linspace(0.5, 2.5, ncol + 1)
    else:
        theta_active = np.asarray(theta_edges, dtype=np.float64)
    phi_edges = np.linspace(phi_start, phi_start + 2.0 * np.pi, nsec + 1)

    (directory / "variables.par").write_text(
        "\n".join(
            [
                f"NX {nsec}",
                f"NY {nrad}",
                f"NZ {ncol}",
                f"RMIN {r_active[0]}",
                f"RMAX {r_active[-1]}",
                f"OMEGAFRAME {omegaframe}",
                "WRITEENERGY 1",
                "GAMMA 1.4",
                "MU 2.3",
                "ALPHA 1e-3",
                "NU 0.0",
                "ASPECTRATIO 0.05",
                "FLARINGINDEX 0.25",
                "SIGMA0 1e-3",
                "SIGMASLOPE 1.0",
                "CS 0.05",
            ]
        )
        + "\n"
    )

    if write_domain_files:
        np.savetxt(directory / "domain_x.dat", phi_edges)
        dr = float(r_active[1] - r_active[0])
        r_with_ghosts = np.concatenate(
            [
                r_active[0] - dr * np.arange(3, 0, -1),
                r_active,
                r_active[-1] + dr * np.arange(1, 4),
            ]
        )
        np.savetxt(directory / "domain_y.dat", r_with_ghosts)
        dt = float(theta_active[1] - theta_active[0])
        t_with_ghosts = np.concatenate(
            [
                theta_active[0] - dt * np.arange(3, 0, -1),
                theta_active,
                theta_active[-1] + dt * np.arange(1, 4),
            ]
        )
        np.savetxt(directory / "domain_z.dat", t_with_ghosts)

    shape = (ncol, nrad, nsec)
    rho = np.ones(shape, dtype=np.float64) if density is None else np.asarray(density, dtype=np.float64)
    vx = np.zeros(shape, dtype=np.float64) if vphi is None else np.asarray(vphi, dtype=np.float64)
    vy = np.zeros(shape, dtype=np.float64)
    vz = np.zeros(shape, dtype=np.float64)

    rho.tofile(directory / "gasdens0.dat")
    vx.tofile(directory / "gasvx0.dat")
    vy.tofile(directory / "gasvy0.dat")
    vz.tofile(directory / "gasvz0.dat")
    if gasenergy is not None:
        np.asarray(gasenergy, dtype=np.float64).tofile(directory / "gasenergy0.dat")


def test_fargo_3d_fallback_edges_do_not_strip_ghosts(tmp_path):
    """Missing domain_y.dat/domain_z.dat fallbacks have no ghosts to slice off."""
    _write_fargo_3d_snapshot(
        tmp_path,
        nrad=2,
        nsec=4,
        ncol=3,
        write_domain_files=False,
    )

    snap = read_fargo_snapshot(tmp_path, file_n=0, file_units="code")

    assert snap["mesh"].shape == (2, 3, 4)  # Canonical spherical (r, theta, phi)
    assert snap["gas_fields"]["density"].data.shape == (2, 4, 3)  # FARGO (r, phi, theta)
    np.testing.assert_allclose(
        snap["mesh"].axes["r"].edges.to("code_length").magnitude,
        [1.0, 2.0, 3.0],
    )
    np.testing.assert_allclose(
        snap["mesh"].axes["theta"].edges.to("radian").magnitude,
        np.linspace(0.0, np.pi, 4),
    )


@pytest.mark.parametrize("phi_start", [0.0, -np.pi])
def test_fargo_3d_gasenergy_matches_canonical_phi_order(tmp_path, phi_start):
    """Derived pressure/temperature stay azimuthally aligned with density."""
    nrad, nsec, ncol = 2, 4, 2
    phi_marker = np.arange(1.0, nsec + 1.0, dtype=np.float64)[None, None, :]
    density = np.broadcast_to(phi_marker, (ncol, nrad, nsec)).copy()
    gasenergy = 2.0 * density  # Constant e/rho ratio everywhere -> uniform T, P ~ rho.

    _write_fargo_3d_snapshot(
        tmp_path,
        nrad=nrad,
        nsec=nsec,
        ncol=ncol,
        phi_start=phi_start,
        density=density,
        gasenergy=gasenergy,
    )

    snap = read_fargo_snapshot(tmp_path, file_n=0, file_units="code")
    rho_loaded = snap["gas_fields"]["density"].data.magnitude
    pressure_loaded = snap["gas_fields"]["pressure"].data.magnitude

    # (gamma - 1) * e = 0.4 * 2 * rho = 0.8 * rho at every cell regardless of phi_start.
    np.testing.assert_allclose(pressure_loaded, 0.8 * rho_loaded, rtol=1.0e-13)


def test_fargo_3d_corotating_frame_uses_cylindrical_radius(tmp_path):
    """3D OMEGAFRAME shift adds Omega * r * sin(theta), not Omega * r."""
    theta_edges = np.array([0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi], dtype=np.float64)
    omega = 1.5
    _write_fargo_3d_snapshot(
        tmp_path,
        nrad=2,
        nsec=4,
        ncol=2,
        omegaframe=omega,
        theta_edges=theta_edges,
    )

    snap = read_fargo_snapshot(tmp_path, file_n=0, file_units="code")
    vphi = snap["gas_fields"]["vphi"].data.to("code_velocity").magnitude
    r_edges = snap["mesh"].axes["r"].edges.to("code_length").magnitude
    theta_edges_loaded = snap["mesh"].axes["theta"].edges.to("radian").magnitude
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    theta_mid = 0.5 * (theta_edges_loaded[:-1] + theta_edges_loaded[1:])
    expected = (
        r_mid[:, None, None]
        * np.sin(theta_mid)[None, None, :]
        * omega
    )

    np.testing.assert_allclose(vphi, np.broadcast_to(expected, vphi.shape), rtol=1.0e-13)
