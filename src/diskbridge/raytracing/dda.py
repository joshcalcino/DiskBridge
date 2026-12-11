"""Parallel Numba DDA multi-field ray integrators for spherical and Cartesian meshes."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import (
    get_num_threads,
    njit,
    parallel_chunksize,
    prange,
    threading_layer,
)

from .geometry import _as_f64
from .intersections import (
    _cone_roots_ca,
    _phi_tau_ca,
    _t_to_phi_fast,
    _t_to_radius_fast,
    _t_to_theta_fast,
)


_SPHERICAL_TBB_PACKETS_PER_WORKER = 16
SHIELDING_RAY_GEOMETRY = "outer_sphere_vacuum_reentry"


def _spherical_parallel_chunksize(
    n_cells: int,
    n_workers: int,
    layer: str,
) -> int:
    """Return bounded contiguous TBB packet size, or zero for static scheduling."""
    if layer != "tbb" or n_workers <= 1 or n_cells < n_workers * 32:
        return 0
    target_packets = n_workers * _SPHERICAL_TBB_PACKETS_PER_WORKER
    return max(16, min(256, (n_cells + target_packets - 1) // target_packets))


@njit(cache=True)
def _prepare_spherical_geometry(
    directions: np.ndarray,
    r_edges: np.ndarray,
    theta_edges: np.ndarray,
    phi_edges: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Precompute normalized directions, squared radii, and edge trig tables."""
    n_dirs = directions.shape[0]
    unit_dirs = np.empty((n_dirs, 3), dtype=np.float64)
    valid_dir = np.zeros(n_dirs, dtype=np.uint8)
    for j in range(n_dirs):
        vx = directions[j, 0]
        vy = directions[j, 1]
        vz = directions[j, 2]
        norm = np.sqrt(vx * vx + vy * vy + vz * vz)
        if norm > 0.0:
            inv_n = 1.0 / norm
            unit_dirs[j, 0] = vx * inv_n
            unit_dirs[j, 1] = vy * inv_n
            unit_dirs[j, 2] = vz * inv_n
            valid_dir[j] = 1
        else:
            unit_dirs[j, 0] = 0.0
            unit_dirs[j, 1] = 0.0
            unit_dirs[j, 2] = 0.0

    r_edges_sq = np.empty(r_edges.size, dtype=np.float64)
    for edge_index in range(r_edges.size):
        re = r_edges[edge_index]
        r_edges_sq[edge_index] = re * re

    theta_cos = np.empty(theta_edges.size, dtype=np.float64)
    theta_cos2 = np.empty(theta_edges.size, dtype=np.float64)
    theta_sin2 = np.empty(theta_edges.size, dtype=np.float64)
    for edge_index in range(theta_edges.size):
        c = np.cos(theta_edges[edge_index])
        c2 = c * c
        theta_cos[edge_index] = c
        theta_cos2[edge_index] = c2
        theta_sin2[edge_index] = 1.0 - c2

    phi_cos = np.empty(phi_edges.size, dtype=np.float64)
    phi_sin = np.empty(phi_edges.size, dtype=np.float64)
    for edge_index in range(phi_edges.size):
        phi_cos[edge_index] = np.cos(phi_edges[edge_index])
        phi_sin[edge_index] = np.sin(phi_edges[edge_index])

    return (
        unit_dirs,
        valid_dir,
        r_edges_sq,
        theta_cos,
        theta_cos2,
        theta_sin2,
        phi_cos,
        phi_sin,
    )


@njit(cache=True)
def _refresh_spherical_events_ca(
    tau: float, ir: int, it: int, b2: float, r_edges_sq: np.ndarray,
    x_ca: float, y_ca: float, z_ca: float, dx: float, dy: float, dz: float,
    z_ca2: float, rho_ca2: float, dxy2: float, dz2: float,
    xy_ca_dxy: float, z_ca_dz: float,
    theta_cos: np.ndarray, theta_cos2: np.ndarray, theta_sin2: np.ndarray,
    phi_cos: np.ndarray, phi_sin: np.ndarray, ip: int, phi_step: int,
    skip_phi_interior: bool,
) -> tuple[float, float, float, float, float, float, float]:
    """Recompute forward ``tau`` intersections for all active spherical cell faces."""
    r_est = np.sqrt(b2 + tau * tau)
    eps_tau = tau + 1.0e-10 * (r_est if r_est > 1.0 else 1.0)
    tau_rin = np.inf
    if tau < 0.0 and r_edges_sq[ir] > b2:
        cand = -np.sqrt(r_edges_sq[ir] - b2)
        if cand > eps_tau:
            tau_rin = cand
    d_out = r_edges_sq[ir + 1] - b2
    tau_rout = np.sqrt(d_out) if d_out > 0.0 else np.inf
    if tau_rout <= eps_tau:
        tau_rout = np.inf

    tt_lo1, tt_lo2 = _cone_roots_ca(
        z_ca, dz, z_ca2, b2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
        theta_cos[it], theta_cos2[it], theta_sin2[it], eps_tau,
    )
    tt_hi1, tt_hi2 = _cone_roots_ca(
        z_ca, dz, z_ca2, b2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
        theta_cos[it + 1], theta_cos2[it + 1], theta_sin2[it + 1], eps_tau,
    )
    if skip_phi_interior or phi_step == 0:
        tau_phi = np.inf
    else:
        idx_p = ip + 1 if phi_step == 1 else ip
        tau_phi = _phi_tau_ca(x_ca, y_ca, dx, dy, phi_cos[idx_p], phi_sin[idx_p], eps_tau)
    return tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi


@njit(cache=True)
def _reprobe_spherical_events_ca(
    tau: float, b2: float, rmax: float, nr: int, nt: int, nphi: int,
    r_edges: np.ndarray, theta_edges: np.ndarray, phi_edges: np.ndarray,
    r_edges_sq: np.ndarray, x_ca: float, y_ca: float, z_ca: float,
    dx: float, dy: float, dz: float, z_ca2: float, rho_ca2: float,
    dxy2: float, dz2: float, xy_ca_dxy: float, z_ca_dz: float,
    theta_cos: np.ndarray, theta_cos2: np.ndarray, theta_sin2: np.ndarray,
    phi_cos: np.ndarray, phi_sin: np.ndarray,
    phi_step: int, skip_phi_interior: bool, two_pi: float,
) -> tuple[bool, int, int, int, float, float, float, float, float, float, float]:
    """Probe slightly past ``tau`` and refresh cell indices and cached face events."""
    r_hit = np.sqrt(b2 + tau * tau)
    probe = 1.0e-9 * (r_hit if r_hit > 1.0 else 1.0)
    x_probe = x_ca + dx * (tau + probe)
    y_probe = y_ca + dy * (tau + probe)
    z_probe = z_ca + dz * (tau + probe)
    rho_probe_xy = np.sqrt(x_probe * x_probe + y_probe * y_probe)
    r_probe = np.sqrt(rho_probe_xy * rho_probe_xy + z_probe * z_probe)
    if r_probe >= rmax:
        return False, -1, -1, -1, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf
    ir = np.searchsorted(r_edges, r_probe, side="right") - 1
    it = np.searchsorted(theta_edges, np.arctan2(rho_probe_xy, z_probe), side="right") - 1
    phi_probe = np.arctan2(y_probe, x_probe)
    if phi_probe < 0.0:
        phi_probe += two_pi
    ip = np.searchsorted(phi_edges, phi_probe, side="right") - 1
    if 0 <= ir < nr and 0 <= it < nt and 0 <= ip < nphi:
        tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi = _refresh_spherical_events_ca(
            tau, ir, it, b2, r_edges_sq, x_ca, y_ca, z_ca, dx, dy, dz,
            z_ca2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
            theta_cos, theta_cos2, theta_sin2, phi_cos, phi_sin, ip, phi_step, skip_phi_interior,
        )
        return True, ir, it, ip, tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi
    return True, ir, it, ip, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf


@njit(cache=True)
def _vacuum_step_spherical_ca(
    tau: float, b2: float, rmax: float, rmin_sq: float, rmax_sq: float,
    nr: int, nt: int, nphi: int,
    r_edges: np.ndarray, theta_edges: np.ndarray, phi_edges: np.ndarray, r_edges_sq: np.ndarray,
    x_ca: float, y_ca: float, z_ca: float, dx: float, dy: float, dz: float,
    z_ca2: float, rho_ca2: float, dxy2: float, dz2: float, xy_ca_dxy: float, z_ca_dz: float,
    theta_cos: np.ndarray, theta_cos2: np.ndarray, theta_sin2: np.ndarray,
    phi_cos: np.ndarray, phi_sin: np.ndarray,
    phi_step: int, skip_phi_interior: bool, two_pi: float,
) -> tuple[bool, float, int, int, int, float, float, float, float, float, float, float]:
    """Cross vacuum cavities or angular gaps to the next global domain face."""
    x = x_ca + dx * tau
    y = y_ca + dy * tau
    z = z_ca + dz * tau
    r2 = b2 + tau * tau
    r_curr = np.sqrt(r2)
    mt = 1.0e-10 * (r_curr if r_curr > 1.0 else 1.0)
    rho_xy2 = x * x + y * y
    z2 = z * z
    xy_dxy = x * dx + y * dy
    z_dz = z * dz
    rho_xy = np.sqrt(rho_xy2)
    mt_phi = 1.0e-10 * (rho_xy if rho_xy > 1.0 else 1.0)

    tm = _t_to_radius_fast(r2, tau, rmax_sq, mt)
    ti = _t_to_radius_fast(r2, tau, rmin_sq, mt)
    if ti < tm:
        tm = ti
    for theta_index in (0, nt):
        tt = _t_to_theta_fast(
            z, dz, z2, r2, tau, rho_xy2, dxy2, dz2, xy_dxy, z_dz,
            theta_cos[theta_index], theta_cos2[theta_index], theta_sin2[theta_index], mt,
        )
        if tt < tm:
            tm = tt
    for phi_index in (0, nphi):
        tp = _t_to_phi_fast(x, y, dx, dy, phi_cos[phi_index], phi_sin[phi_index], mt_phi)
        if tp < tm:
            tm = tp

    if not np.isfinite(tm) or tm <= 0.0 or tm > 2.0 * rmax * (1.0 + 1.0e-10):
        return False, tau, -1, -1, -1, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf

    tau_next = tau + tm
    active, ir, it, ip, tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi = (
        _reprobe_spherical_events_ca(
            tau_next, b2, rmax, nr, nt, nphi, r_edges, theta_edges, phi_edges, r_edges_sq,
            x_ca, y_ca, z_ca, dx, dy, dz, z_ca2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
            theta_cos, theta_cos2, theta_sin2, phi_cos, phi_sin, phi_step, skip_phi_interior, two_pi,
        )
    )
    return active, tau_next, ir, it, ip, tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi


@njit(cache=True, parallel=True)
def _integrate_all_rays_spherical_dda_multi(
    cell_centers: np.ndarray,
    directions: np.ndarray,
    fields_last: np.ndarray,
    r_edges: np.ndarray,
    theta_edges: np.ndarray,
    phi_edges: np.ndarray,
    max_steps: int,
    out: np.ndarray,
    stop_acc0: float,
) -> np.ndarray:
    """Integrate fields along spherical rays with closest-approach event DDA."""
    n_cells = cell_centers.shape[0]
    n_dirs = directions.shape[0]
    nr, nt, nphi, n_fields = (
        fields_last.shape[0], fields_last.shape[1], fields_last.shape[2], fields_last.shape[3]
    )

    rmin = r_edges[0]
    rmax = r_edges[-1]
    two_pi = 2.0 * np.pi
    phi_periodic = abs((phi_edges[nphi] - phi_edges[0]) - two_pi) <= 1.0e-10 * two_pi
    skip_phi_interior = nphi == 1 and phi_periodic

    unit_dirs, valid_dir, r_edges_sq, theta_cos, theta_cos2, theta_sin2, phi_cos, phi_sin = (
        _prepare_spherical_geometry(directions, r_edges, theta_edges, phi_edges)
    )
    rmin_sq = r_edges_sq[0]
    rmax_sq = r_edges_sq[-1]
    use_scalar_regs = n_fields == 1 or n_fields == 6

    for i in prange(n_cells):
        x0, y0, z0 = cell_centers[i, 0], cell_centers[i, 1], cell_centers[i, 2]
        rho0_xy2 = x0 * x0 + y0 * y0
        r0 = np.sqrt(rho0_xy2 + z0 * z0)
        if r0 <= rmin or r0 >= rmax:
            for k in range(n_fields):
                for j in range(n_dirs):
                    out[k, i, j] = 0.0
            continue

        theta0 = np.arctan2(np.sqrt(rho0_xy2), z0)
        phi0 = np.arctan2(y0, x0)
        if phi0 < 0.0:
            phi0 += two_pi
        ir0 = np.searchsorted(r_edges, r0, side="right") - 1
        it0 = np.searchsorted(theta_edges, theta0, side="right") - 1
        ip0 = np.searchsorted(phi_edges, phi0, side="right") - 1
        if ir0 < 0 or ir0 >= nr or it0 < 0 or it0 >= nt or ip0 < 0 or ip0 >= nphi:
            for k in range(n_fields):
                for j in range(n_dirs):
                    out[k, i, j] = 0.0
            continue

        acc = np.empty(0 if use_scalar_regs else n_fields, dtype=np.float64)
        for j in range(n_dirs):
            if valid_dir[j] == 0:
                for k in range(n_fields):
                    out[k, i, j] = 0.0
                continue

            dx, dy, dz = unit_dirs[j, 0], unit_dirs[j, 1], unit_dirs[j, 2]
            dxy2 = dx * dx + dy * dy
            dz2 = dz * dz
            rd0 = x0 * dx + y0 * dy + z0 * dz
            cx, cy, cz = y0 * dz - z0 * dy, z0 * dx - x0 * dz, x0 * dy - y0 * dx
            b2 = cx * cx + cy * cy + cz * cz
            b_len = np.sqrt(b2)
            x_ca, y_ca, z_ca = dy * cz - dz * cy, dz * cx - dx * cz, dx * cy - dy * cx
            rho_ca2 = x_ca * x_ca + y_ca * y_ca
            z_ca2 = z_ca * z_ca
            xy_ca_dxy = x_ca * dx + y_ca * dy
            z_ca_dz = z_ca * dz
            phi_step = 1 if cz > 0.0 else (-1 if cz < 0.0 else 0)

            tau = rd0
            ir, it, ip = ir0, it0, ip0
            a0 = a1 = a2 = a3 = a4 = a5 = 0.0
            if not use_scalar_regs:
                for k in range(n_fields):
                    acc[k] = 0.0

            tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi = _refresh_spherical_events_ca(
                tau, ir, it, b2, r_edges_sq, x_ca, y_ca, z_ca, dx, dy, dz,
                z_ca2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
                theta_cos, theta_cos2, theta_sin2, phi_cos, phi_sin, ip, phi_step, skip_phi_interior,
            )

            for _ in range(max_steps):
                if 0 <= ir < nr and 0 <= it < nt and 0 <= ip < nphi:
                    tau_next = tau_rout
                    tau_second = np.inf
                    hit = 1
                    if tau_rin < tau_next:
                        tau_second = tau_next; tau_next = tau_rin; hit = 0
                    elif tau_rin < tau_second:
                        tau_second = tau_rin
                    if tt_lo1 < tau_next:
                        tau_second = tau_next; tau_next = tt_lo1; hit = 2
                    elif tt_lo1 < tau_second:
                        tau_second = tt_lo1
                    if tt_hi1 < tau_next:
                        tau_second = tau_next; tau_next = tt_hi1; hit = 3
                    elif tt_hi1 < tau_second:
                        tau_second = tt_hi1
                    if tau_phi < tau_next:
                        tau_second = tau_next; tau_next = tau_phi; hit = 4
                    elif tau_phi < tau_second:
                        tau_second = tau_phi

                    ds = tau_next - tau
                    if not np.isfinite(tau_next) or ds <= 0.0 or ds > 2.0 * rmax * (1.0 + 1.0e-10):
                        break

                    if n_fields == 1:
                        a0 += fields_last[ir, it, ip, 0] * ds
                        if a0 >= stop_acc0:
                            break
                    elif n_fields == 6:
                        a0 += fields_last[ir, it, ip, 0] * ds
                        a1 += fields_last[ir, it, ip, 1] * ds
                        a2 += fields_last[ir, it, ip, 2] * ds
                        a3 += fields_last[ir, it, ip, 3] * ds
                        a4 += fields_last[ir, it, ip, 4] * ds
                        a5 += fields_last[ir, it, ip, 5] * ds
                    else:
                        for k in range(n_fields):
                            acc[k] += fields_last[ir, it, ip, k] * ds

                    tau = tau_next
                    r_bound = (tau if tau >= 0.0 else -tau) + b_len
                    scale = r_bound if r_bound > 1.0 else 1.0
                    used_fast = False
                    if (tau_second - tau_next) > 1.0e-7 * scale:
                        if hit == 1:
                            if tau > 1.0e-9 * r_edges[ir + 1]:
                                ir += 1
                                if ir >= nr:
                                    break
                                tau_rin = np.inf
                                d_o = r_edges_sq[ir + 1] - b2
                                tau_rout = np.sqrt(d_o) if d_o > 0.0 else np.inf
                                used_fast = True
                        elif hit == 0:
                            if -tau > 1.0e-9 * r_edges[ir]:
                                ir -= 1
                                if ir >= 0:
                                    tau_rout = np.sqrt(max(r_edges_sq[ir + 1] - b2, 0.0))
                                    if tau < 0.0 and r_edges_sq[ir] > b2:
                                        tau_rin = -np.sqrt(r_edges_sq[ir] - b2)
                                    else:
                                        tau_rin = np.inf
                                used_fast = True
                        elif hit == 2:
                            r2_h = b2 + tau * tau
                            z_h = z_ca + dz * tau
                            if dz * r2_h - z_h * tau > 1.0e-9 * r2_h:
                                it -= 1
                                tt_hi1, tt_hi2 = tt_lo2, np.inf
                                if it >= 0:
                                    tt_lo1, tt_lo2 = _cone_roots_ca(
                                        z_ca, dz, z_ca2, b2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
                                        theta_cos[it], theta_cos2[it], theta_sin2[it], tau + 1.0e-10 * scale,
                                    )
                                else:
                                    tt_lo1, tt_lo2 = np.inf, np.inf
                                used_fast = True
                        elif hit == 3:
                            r2_h = b2 + tau * tau
                            z_h = z_ca + dz * tau
                            if dz * r2_h - z_h * tau < -1.0e-9 * r2_h:
                                it += 1
                                tt_lo1, tt_lo2 = tt_hi2, np.inf
                                if it < nt:
                                    tt_hi1, tt_hi2 = _cone_roots_ca(
                                        z_ca, dz, z_ca2, b2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
                                        theta_cos[it + 1], theta_cos2[it + 1], theta_sin2[it + 1], tau + 1.0e-10 * scale,
                                    )
                                else:
                                    tt_hi1, tt_hi2 = np.inf, np.inf
                                used_fast = True
                        else:
                            xh = x_ca + dx * tau
                            yh = y_ca + dy * tau
                            if cz * cz > 1.0e-20 * (xh * xh + yh * yh):
                                ip += phi_step
                                if phi_periodic:
                                    if ip < 0:
                                        ip = nphi - 1
                                    elif ip >= nphi:
                                        ip = 0
                                if 0 <= ip < nphi:
                                    idx_p = ip + 1 if phi_step == 1 else ip
                                    tau_phi = _phi_tau_ca(
                                        x_ca, y_ca, dx, dy, phi_cos[idx_p], phi_sin[idx_p], tau + 1.0e-10 * scale,
                                    )
                                else:
                                    tau_phi = np.inf
                                used_fast = True

                    if not used_fast:
                        active, ir, it, ip, tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi = (
                            _reprobe_spherical_events_ca(
                                tau, b2, rmax, nr, nt, nphi, r_edges, theta_edges, phi_edges, r_edges_sq,
                                x_ca, y_ca, z_ca, dx, dy, dz, z_ca2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
                                theta_cos, theta_cos2, theta_sin2, phi_cos, phi_sin, phi_step, skip_phi_interior, two_pi,
                            )
                        )
                        if not active:
                            break
                else:
                    active, tau, ir, it, ip, tau_rin, tau_rout, tt_lo1, tt_lo2, tt_hi1, tt_hi2, tau_phi = (
                        _vacuum_step_spherical_ca(
                            tau, b2, rmax, rmin_sq, rmax_sq, nr, nt, nphi,
                            r_edges, theta_edges, phi_edges, r_edges_sq,
                            x_ca, y_ca, z_ca, dx, dy, dz, z_ca2, rho_ca2, dxy2, dz2, xy_ca_dxy, z_ca_dz,
                            theta_cos, theta_cos2, theta_sin2, phi_cos, phi_sin, phi_step, skip_phi_interior, two_pi,
                        )
                    )
                    if not active:
                        break

            if n_fields == 1:
                out[0, i, j] = a0
            elif n_fields == 6:
                out[0, i, j] = a0
                out[1, i, j] = a1
                out[2, i, j] = a2
                out[3, i, j] = a3
                out[4, i, j] = a4
                out[5, i, j] = a5
            else:
                for k in range(n_fields):
                    out[k, i, j] = acc[k]

    return out


@njit(cache=True, parallel=True)
def _integrate_all_rays_cartesian_dda_multi(
    cell_centers: np.ndarray,
    directions: np.ndarray,
    fields_last: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    z_edges: np.ndarray,
    max_steps: int,
    out: np.ndarray,
    stop_acc0: float,
) -> np.ndarray:
    """Integrate fields along Cartesian rays into preallocated ``out``."""
    n_cells = cell_centers.shape[0]
    n_dirs = directions.shape[0]

    nx = fields_last.shape[0]
    ny = fields_last.shape[1]
    nz = fields_last.shape[2]
    n_fields = fields_last.shape[3]

    N_all = out

    unit_dirs = np.empty((n_dirs, 3), dtype=np.float64)
    valid_dir = np.zeros(n_dirs, dtype=np.uint8)
    for j in range(n_dirs):
        vx = directions[j, 0]
        vy = directions[j, 1]
        vz = directions[j, 2]
        norm = np.sqrt(vx * vx + vy * vy + vz * vz)
        if norm > 0.0:
            inv_n = 1.0 / norm
            unit_dirs[j, 0] = vx * inv_n
            unit_dirs[j, 1] = vy * inv_n
            unit_dirs[j, 2] = vz * inv_n
            valid_dir[j] = 1
        else:
            unit_dirs[j, 0] = 0.0
            unit_dirs[j, 1] = 0.0
            unit_dirs[j, 2] = 0.0

    xmin = x_edges[0]
    xmax = x_edges[-1]
    ymin = y_edges[0]
    ymax = y_edges[-1]
    zmin = z_edges[0]
    zmax = z_edges[-1]

    eps = 1e-12

    for i in prange(n_cells):
        x0 = cell_centers[i, 0]
        y0 = cell_centers[i, 1]
        z0 = cell_centers[i, 2]

        x_start = x0
        y_start = y0
        z_start = z0
        if x_start <= xmin:
            x_start = xmin + eps
        if x_start >= xmax:
            x_start = xmax - eps
        if y_start <= ymin:
            y_start = ymin + eps
        if y_start >= ymax:
            y_start = ymax - eps
        if z_start <= zmin:
            z_start = zmin + eps
        if z_start >= zmax:
            z_start = zmax - eps

        ix0 = np.searchsorted(x_edges, x_start) - 1
        iy0 = np.searchsorted(y_edges, y_start) - 1
        iz0 = np.searchsorted(z_edges, z_start) - 1

        if ix0 < 0 or ix0 >= nx or iy0 < 0 or iy0 >= ny or iz0 < 0 or iz0 >= nz:
            for k in range(n_fields):
                for j in range(n_dirs):
                    N_all[k, i, j] = 0.0
            continue

        acc = np.empty(n_fields, dtype=np.float64)
        for j in range(n_dirs):
            if valid_dir[j] == 0:
                for k in range(n_fields):
                    N_all[k, i, j] = 0.0
                continue

            for k in range(n_fields):
                acc[k] = 0.0

            ux = unit_dirs[j, 0]
            uy = unit_dirs[j, 1]
            uz = unit_dirs[j, 2]

            ix = ix0
            iy = iy0
            iz = iz0

            if ux > 0.0:
                step_x = 1
                inv_ux = 1.0 / ux
                tMaxX = (x_edges[ix + 1] - x_start) * inv_ux
            elif ux < 0.0:
                step_x = -1
                inv_ux = 1.0 / ux
                tMaxX = (x_edges[ix] - x_start) * inv_ux
            else:
                step_x = 0
                inv_ux = 0.0
                tMaxX = np.inf

            if uy > 0.0:
                step_y = 1
                inv_uy = 1.0 / uy
                tMaxY = (y_edges[iy + 1] - y_start) * inv_uy
            elif uy < 0.0:
                step_y = -1
                inv_uy = 1.0 / uy
                tMaxY = (y_edges[iy] - y_start) * inv_uy
            else:
                step_y = 0
                inv_uy = 0.0
                tMaxY = np.inf

            if uz > 0.0:
                step_z = 1
                inv_uz = 1.0 / uz
                tMaxZ = (z_edges[iz + 1] - z_start) * inv_uz
            elif uz < 0.0:
                step_z = -1
                inv_uz = 1.0 / uz
                tMaxZ = (z_edges[iz] - z_start) * inv_uz
            else:
                step_z = 0
                inv_uz = 0.0
                tMaxZ = np.inf

            t_curr = 0.0
            for _ in range(max_steps):
                if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                    break

                # Use a tie-aware DDA step. If the ray hits an edge/corner (multiple
                # boundaries at the same parametric distance), step all involved
                # axes to avoid systematic grid-aligned bias.
                t_next = tMaxX
                if tMaxY < t_next:
                    t_next = tMaxY
                if tMaxZ < t_next:
                    t_next = tMaxZ

                tol = 1e-12 * (1.0 + np.abs(t_next))
                hit_x = np.abs(tMaxX - t_next) <= tol
                hit_y = np.abs(tMaxY - t_next) <= tol
                hit_z = np.abs(tMaxZ - t_next) <= tol

                ds_loc = t_next - t_curr
                if ds_loc <= 0.0 or not np.isfinite(ds_loc):
                    break

                for k in range(n_fields):
                    acc[k] += fields_last[ix, iy, iz, k] * ds_loc

                if n_fields == 1 and acc[0] >= stop_acc0:
                    break

                t_curr = t_next

                if hit_x:
                    ix += step_x
                    if 0 <= ix < nx:
                        next_x = x_edges[ix + 1] if step_x > 0 else x_edges[ix]
                        tMaxX = (next_x - x_start) * inv_ux
                    else:
                        tMaxX = np.inf
                if hit_y:
                    iy += step_y
                    if 0 <= iy < ny:
                        next_y = y_edges[iy + 1] if step_y > 0 else y_edges[iy]
                        tMaxY = (next_y - y_start) * inv_uy
                    else:
                        tMaxY = np.inf
                if hit_z:
                    iz += step_z
                    if 0 <= iz < nz:
                        next_z = z_edges[iz + 1] if step_z > 0 else z_edges[iz]
                        tMaxZ = (next_z - z_start) * inv_uz
                    else:
                        tMaxZ = np.inf

                if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                    break

            for k in range(n_fields):
                N_all[k, i, j] = acc[k]

    return N_all


def _tracer_kind(tracer) -> str:
    if hasattr(tracer, "x_edges"):
        return "cartesian"
    if hasattr(tracer, "r_edges"):
        return "spherical"
    raise TypeError(
        f"Unknown tracer type: {type(tracer).__name__}. "
        "Expected CartesianHealpixRayTracer or SphericalHealpixRayTracer."
    )


def _tracer_edges_float64(tracer, kind: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if kind == "cartesian":
        return (
            np.asarray(tracer.x_edges, dtype=np.float64),
            np.asarray(tracer.y_edges, dtype=np.float64),
            np.asarray(tracer.z_edges, dtype=np.float64),
        )
    return (
        np.asarray(tracer.r_edges, dtype=np.float64),
        np.asarray(tracer.theta_edges, dtype=np.float64),
        np.asarray(tracer.phi_edges, dtype=np.float64),
    )


def integrate_rays_multi(
    tracer,
    cell_centers: np.ndarray,
    directions: np.ndarray,
    fields_stack: np.ndarray,
    max_steps: int = 10000,
    *,
    out: np.ndarray | None = None,
    stop_acc0: float = np.inf,
) -> np.ndarray:
    """Integrate multiple fields from each source to the outer mesh boundary.

    Spherical rays cross the empty inner cavity and uncovered angular regions
    with zero column, then resume accumulation wherever they re-enter the mesh.
    They terminate at the outer sphere. Cartesian rays stop at the box boundary.

    Parameters
    ----------
    tracer : SphericalHealpixRayTracer or CartesianHealpixRayTracer
        Mesh geometry; positions and edge arrays must use the same length unit.
    cell_centers : ndarray, shape (n_cells, 3)
        Cartesian source positions within the mesh.
    directions : ndarray, shape (n_dirs, 3)
        Ray vectors; nonzero vectors are normalized internally.
    fields_stack : ndarray, shape (*mesh_shape, n_fields)
        Piecewise constant field values stored cell-last-field.
    max_steps : int, optional
        Maximum number of cell or vacuum-boundary crossings per ray.
    out : ndarray or None, optional
        Preallocated C-contiguous ``float64`` output buffer of shape
        ``(n_fields, n_cells, n_dirs)`` for chunk reuse.
    stop_acc0 : float, optional
        Early-exit threshold for single-field runs (stops integrating a ray
        once ``out[0, cell, ray] >= stop_acc0``). Defaults to ``np.inf``.

    Returns
    -------
    ndarray, shape (n_fields, n_cells, n_dirs)
        Field-major columns in field units times the tracer's length unit.
        Vacuum segments contribute zero, including when an all-ones field
        measures path length.
    """
    kind = _tracer_kind(tracer)
    cell_centers = _as_f64("cell_centers", cell_centers)
    directions = _as_f64("directions", directions)
    fields_stack = _as_f64("fields_stack", fields_stack)
    if fields_stack.ndim != 4:
        raise ValueError(
            f"fields_stack must have shape (*mesh_shape, n_fields), got {fields_stack.shape}"
        )
    expected_out_shape = (
        int(fields_stack.shape[3]),
        int(cell_centers.shape[0]),
        int(directions.shape[0]),
    )
    if out is None:
        out_arr = np.empty(expected_out_shape, dtype=np.float64)
    else:
        if (
            not isinstance(out, np.ndarray)
            or out.dtype != np.float64
            or out.shape != expected_out_shape
            or not out.flags.c_contiguous
        ):
            raise ValueError(
                "out must be a C-contiguous float64 ndarray with shape "
                f"{expected_out_shape}"
            )
        out_arr = out
    stop_limit = float(stop_acc0)
    edges = _tracer_edges_float64(tracer, kind)
    n_workers = int(get_num_threads())

    if kind == "cartesian":
        return _integrate_all_rays_cartesian_dda_multi(
            cell_centers,
            directions,
            fields_stack,
            *edges,
            max_steps,
            out_arr,
            stop_limit,
        )
    chunksize = _spherical_parallel_chunksize(
        cell_centers.shape[0],
        n_workers,
        threading_layer(),
    )
    with parallel_chunksize(chunksize):
        return _integrate_all_rays_spherical_dda_multi(
            cell_centers,
            directions,
            fields_stack,
            *edges,
            max_steps,
            out_arr,
            stop_limit,
        )


def integrate_rays_with_pathlength(
    tracer,
    cell_centers: np.ndarray,
    directions: np.ndarray,
    n_field: np.ndarray,
    max_steps: int = 10000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate one scalar field alongside geometric ray path length."""
    cell_centers = _as_f64("cell_centers", cell_centers)
    directions = _as_f64("directions", directions)
    n_field = _as_f64("n_field", n_field)

    ones_field = np.ones_like(n_field, dtype=np.float64)
    fields_stack = np.ascontiguousarray(
        np.stack((n_field, ones_field), axis=-1), dtype=np.float64
    )

    N_all = integrate_rays_multi(
        tracer,
        cell_centers,
        directions,
        fields_stack,
        max_steps=max_steps,
    )
    return N_all[0], N_all[1]


# =============================================================================
# STARWARD RAY INTEGRATION (one inward ray per cell toward origin)
# =============================================================================


@njit(parallel=True, cache=True)
def _integrate_starward_radial_spherical(
    fields_last: np.ndarray,
    r_edges: np.ndarray,
    r_centers: np.ndarray,
    candidate_idx: np.ndarray,
    stop_radius_cm: float,
) -> np.ndarray:
    """Integrate fields radially inward (toward origin) for spherical meshes."""
    n_cand = candidate_idx.shape[0]
    n_fields = fields_last.shape[3]

    cols = np.zeros((n_cand, n_fields), dtype=np.float64)

    for i in prange(n_cand):
        ir_cell = candidate_idx[i, 0]
        it = candidate_idx[i, 1]
        ip = candidate_idx[i, 2]

        r_stop = stop_radius_cm
        if r_stop < r_edges[0]:
            r_stop = r_edges[0]
        if r_centers[ir_cell] <= r_stop:
            continue

        # Self-cell: from cell center inward to the larger of the cell inner
        # edge and the stellar/inner source radius.
        self_inner = r_edges[ir_cell]
        if self_inner < r_stop:
            self_inner = r_stop
        ds_self = r_centers[ir_cell] - self_inner
        if ds_self > 0.0:
            for k in range(n_fields):
                cols[i, k] += fields_last[ir_cell, it, ip, k] * ds_self

        # Inner cells: full or partial radial extents down to r_stop.
        for j in range(ir_cell - 1, -1, -1):
            if r_edges[j + 1] <= r_stop:
                break
            r_lo = r_edges[j]
            if r_lo < r_stop:
                r_lo = r_stop
            ds = r_edges[j + 1] - r_lo
            for k in range(n_fields):
                cols[i, k] += fields_last[j, it, ip, k] * ds

    return cols


@njit(parallel=True, cache=True)
def _integrate_starward_cartesian_dda_multi(
    cell_centers: np.ndarray,
    fields_last: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    z_edges: np.ndarray,
    max_steps: int,
    stop_radius_cm: float,
) -> np.ndarray:
    """Integrate fields along rays toward origin for Cartesian meshes."""
    n_cells = cell_centers.shape[0]
    nx = fields_last.shape[0]
    ny = fields_last.shape[1]
    nz = fields_last.shape[2]
    n_fields = fields_last.shape[3]

    cols = np.zeros((n_cells, n_fields), dtype=np.float64)

    xmin = x_edges[0]
    xmax = x_edges[-1]
    ymin = y_edges[0]
    ymax = y_edges[-1]
    zmin = z_edges[0]
    zmax = z_edges[-1]

    eps = 1e-12

    for i in prange(n_cells):
        x0 = cell_centers[i, 0]
        y0 = cell_centers[i, 1]
        z0 = cell_centers[i, 2]

        r_mag = np.sqrt(x0 * x0 + y0 * y0 + z0 * z0)
        if r_mag < 1e-30:
            continue

        t_stop = r_mag - max(stop_radius_cm, 0.0)
        if t_stop <= 0.0:
            continue

        ux = -x0 / r_mag
        uy = -y0 / r_mag
        uz = -z0 / r_mag

        x = x0
        y = y0
        z = z0

        if x <= xmin:
            x = xmin + eps
        if x >= xmax:
            x = xmax - eps
        if y <= ymin:
            y = ymin + eps
        if y >= ymax:
            y = ymax - eps
        if z <= zmin:
            z = zmin + eps
        if z >= zmax:
            z = zmax - eps

        ix = np.searchsorted(x_edges, x) - 1
        iy = np.searchsorted(y_edges, y) - 1
        iz = np.searchsorted(z_edges, z) - 1

        if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
            continue

        if ux > 0.0:
            step_x = 1
            inv_ux = 1.0 / ux
            tMaxX = (x_edges[ix + 1] - x) * inv_ux
        elif ux < 0.0:
            step_x = -1
            inv_ux = 1.0 / ux
            tMaxX = (x_edges[ix] - x) * inv_ux
        else:
            step_x = 0
            inv_ux = 0.0
            tMaxX = np.inf

        if uy > 0.0:
            step_y = 1
            inv_uy = 1.0 / uy
            tMaxY = (y_edges[iy + 1] - y) * inv_uy
        elif uy < 0.0:
            step_y = -1
            inv_uy = 1.0 / uy
            tMaxY = (y_edges[iy] - y) * inv_uy
        else:
            step_y = 0
            inv_uy = 0.0
            tMaxY = np.inf

        if uz > 0.0:
            step_z = 1
            inv_uz = 1.0 / uz
            tMaxZ = (z_edges[iz + 1] - z) * inv_uz
        elif uz < 0.0:
            step_z = -1
            inv_uz = 1.0 / uz
            tMaxZ = (z_edges[iz] - z) * inv_uz
        else:
            step_z = 0
            inv_uz = 0.0
            tMaxZ = np.inf

        t_curr = 0.0
        for _ in range(max_steps):
            if t_curr >= t_stop:
                break
            if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                break

            t_next = tMaxX
            if tMaxY < t_next:
                t_next = tMaxY
            if tMaxZ < t_next:
                t_next = tMaxZ

            tol = 1e-12 * (1.0 + np.abs(t_next))
            hit_x = np.abs(tMaxX - t_next) <= tol
            hit_y = np.abs(tMaxY - t_next) <= tol
            hit_z = np.abs(tMaxZ - t_next) <= tol

            t_seg = t_next
            if t_seg > t_stop:
                t_seg = t_stop

            ds_loc = t_seg - t_curr
            if ds_loc <= 0.0 or not np.isfinite(ds_loc):
                break

            for k in range(n_fields):
                cols[i, k] += fields_last[ix, iy, iz, k] * ds_loc

            t_curr = t_seg

            if t_curr >= t_stop:
                break

            if hit_x:
                ix += step_x
                if 0 <= ix < nx:
                    next_x = x_edges[ix + 1] if step_x > 0 else x_edges[ix]
                    tMaxX = (next_x - x) * inv_ux
                else:
                    tMaxX = np.inf
            if hit_y:
                iy += step_y
                if 0 <= iy < ny:
                    next_y = y_edges[iy + 1] if step_y > 0 else y_edges[iy]
                    tMaxY = (next_y - y) * inv_uy
                else:
                    tMaxY = np.inf
            if hit_z:
                iz += step_z
                if 0 <= iz < nz:
                    next_z = z_edges[iz + 1] if step_z > 0 else z_edges[iz]
                    tMaxZ = (next_z - z) * inv_uz
                else:
                    tMaxZ = np.inf

            if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                break

    return cols


def integrate_starward_rays_multi(
    tracer,
    cell_centers: np.ndarray,
    fields_stack: np.ndarray,
    candidate_idx: np.ndarray = None,
    stop_radius_cm: float = 0.0,
) -> np.ndarray:
    """Integrate fields along rays from each cell toward the origin (star).

    For spherical meshes, uses an efficient radial sum (exact, no DDA needed).
    For Cartesian meshes, uses the multi-field DDA marcher with a finite stop
    at ``stop_radius_cm`` (or the coordinate origin when zero).

    Parameters
    ----------
    tracer : SphericalHealpixRayTracer or CartesianHealpixRayTracer
        Ray tracer instance with precomputed grid edges.
    cell_centers : ndarray, shape (n_cells, 3)
        Cell center positions in Cartesian (x, y, z) coordinates, cm.
    fields_stack : ndarray, shape (*mesh_shape, n_fields)
        Density fields stored cell-last-field (e.g. dust bin densities in g/cm^3).
    candidate_idx : ndarray, shape (n_cells, 3), optional
        Grid indices per cell. Required for spherical meshes (ir, itheta, iphi).
        If None and spherical, raises ValueError.
    stop_radius_cm : float, optional
        Inner stellar/source radius where starward rays stop. Use 0 to stop at
        the coordinate origin.

    Returns
    -------
    cols : ndarray, shape (n_cells, n_fields)
        Integrated column per field per cell (e.g. g/cm^2 for dust density).
    """
    kind = _tracer_kind(tracer)
    fields_stack = _as_f64("fields_stack", fields_stack)
    cell_centers = _as_f64("cell_centers", cell_centers)

    if kind == "spherical":
        if candidate_idx is None:
            raise ValueError(
                "candidate_idx is required for spherical starward integration"
            )
        candidate_idx = np.asarray(candidate_idx, dtype=np.int64)
        edges = _tracer_edges_float64(tracer, kind)
        r_centers = np.asarray(tracer.r_centers, dtype=np.float64)
        return _integrate_starward_radial_spherical(
            fields_stack,
            edges[0],
            r_centers,
            candidate_idx,
            float(stop_radius_cm),
        )

    edges = _tracer_edges_float64(tracer, kind)
    return _integrate_starward_cartesian_dda_multi(
        cell_centers,
        fields_stack,
        edges[0],
        edges[1],
        edges[2],
        100000,
        float(stop_radius_cm),
    )
