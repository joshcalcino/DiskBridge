"""HEALPix velocity-coherent escape-probability kernel (Numba, parallel).

For each candidate cell, this module integrates the one-sided,
direction-dependent line-center optical depth ``tau_ray`` along each HEALPix
ray out to the simulation boundary, with a Doppler overlap factor that
suppresses contributions from cells whose projected velocity is offset from the
absorbing cell by more than the line width. Escape probabilities are evaluated
as ``_beta_of_tau(2.0 * tau_ray)`` so that constant velocity gradients recover
the exact Sobolev optical depth across the full resonance zone, and per-ray
values are then direction-averaged.

The DDA logic mirrors ``diskbridge.raytracing.dda`` but accumulates tau per line
instead of a scalar molecular column. Integration starts at the cell center
and includes the geometric first segment to the next face once.
"""

from __future__ import annotations

import time

import numpy as np
from numba import njit, prange

from diskbridge._logging import logger
from diskbridge.raytracing.intersections import (
    _t_to_phi_boundary_from_trig,
    _t_to_radius_boundary,
    _t_to_theta_boundary_from_cos,
)


_INNER_BOUNDARY_STOP = 0
_INNER_BOUNDARY_VACUUM_CAVITY = 1
_THETA_BOUNDARY_VACUUM = 0
_THETA_BOUNDARY_CELL_TO_RMAX = 1


def _spherical_boundary_mode_codes(
    inner_boundary: str,
    theta_boundary: str,
) -> tuple[int, int]:
    """Return Numba mode codes for spherical non-LTE ray boundaries."""

    inner_modes = {
        "stop": _INNER_BOUNDARY_STOP,
        "vacuum_cavity": _INNER_BOUNDARY_VACUUM_CAVITY,
    }
    theta_modes = {
        "vacuum": _THETA_BOUNDARY_VACUUM,
        "boundary_cell_to_rmax": _THETA_BOUNDARY_CELL_TO_RMAX,
    }
    try:
        inner_code = inner_modes[str(inner_boundary)]
    except KeyError as exc:
        raise ValueError(
            "spherical_inner_boundary must be 'stop' or 'vacuum_cavity', "
            f"got {inner_boundary!r}"
        ) from exc
    try:
        theta_code = theta_modes[str(theta_boundary)]
    except KeyError as exc:
        raise ValueError(
            "spherical_theta_boundary must be 'vacuum' or "
            f"'boundary_cell_to_rmax', got {theta_boundary!r}"
        ) from exc
    return inner_code, theta_code


@njit(cache=True)
def _spherical_indices_at_point(
    x: float,
    y: float,
    z: float,
    r_edges: np.ndarray,
    theta_edges: np.ndarray,
    phi_edges: np.ndarray,
    theta_boundary_mode: int,
) -> tuple[int, int, int]:
    """Locate a point after transparent-cavity traversal."""

    radius = np.sqrt(x * x + y * y + z * z)
    ir = np.searchsorted(r_edges, radius, side="right") - 1
    if ir < 0 or ir >= r_edges.size - 1:
        return -1, -1, -1

    theta = np.arctan2(np.sqrt(x * x + y * y), z)
    it = np.searchsorted(theta_edges, theta, side="right") - 1
    nt = theta_edges.size - 1
    if it < 0 or it >= nt:
        if theta_boundary_mode == _THETA_BOUNDARY_CELL_TO_RMAX:
            if theta < theta_edges[0]:
                it = 0
            else:
                it = nt - 1
        else:
            return -1, -1, -1

    phi = np.arctan2(y, x)
    two_pi = 2.0 * np.pi
    while phi < phi_edges[0]:
        phi += two_pi
    while phi >= phi_edges[-1]:
        phi -= two_pi
    ip = np.searchsorted(phi_edges, phi, side="right") - 1
    nphi = phi_edges.size - 1
    if ip < 0 or ip >= nphi:
        return -1, -1, -1
    return ir, it, ip


def _unit_directions(dirs: np.ndarray) -> np.ndarray:
    """Normalize ray directions once before entering the per-cell kernels."""

    directions = np.ascontiguousarray(dirs, dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1)
    nonzero = norms > 0.0
    normalized = directions.copy()
    normalized[nonzero] /= norms[nonzero, None]
    return np.ascontiguousarray(normalized)


@njit(cache=True, inline="always")
def _beta_of_tau(tau: float) -> float:
    """Stable (1 - exp(-tau)) / tau with small-tau series."""
    if tau <= 0.0:
        return 1.0
    if tau < 1.0e-4:
        return 1.0 - 0.5 * tau + tau * tau / 6.0
    return (1.0 - np.exp(-tau)) / tau


@njit(cache=True, inline="always")
def _doppler_overlap(dv: float, a_line: float) -> float:
    """Gaussian line-profile overlap for projected velocity offset ``dv``."""
    if a_line <= 0.0:
        return 0.0
    if dv == 0.0:
        return 1.0
    arg = dv / a_line
    arg_sq = arg * arg
    if arg_sq > 745.1332191019412:
        # exp(-arg_sq) rounds to zero in float64 beyond this point, so avoid
        # an expensive libm call without introducing a physical cutoff.
        return 0.0
    return np.exp(-arg_sq)


@njit(cache=True, inline="always")
def _rotate_velocity_xy(
    vx_c: float,
    vy_c: float,
    x: float,
    y: float,
    cos_phi_c: float,
    sin_phi_c: float,
) -> tuple[float, float]:
    """Rotate 2D axisymmetric cell-center ``(vx, vy)`` to ``atan2(y, x)``."""
    rho = np.sqrt(x * x + y * y)
    if rho <= 0.0:
        return vx_c, vy_c
    cos_p = x / rho
    sin_p = y / rho
    cos_d = cos_p * cos_phi_c + sin_p * sin_phi_c
    sin_d = sin_p * cos_phi_c - cos_p * sin_phi_c
    return vx_c * cos_d - vy_c * sin_d, vx_c * sin_d + vy_c * cos_d


@njit(cache=True, inline="always")
def _axisymmetric_segment_weight(
    x: float,
    y: float,
    ux: float,
    uy: float,
    uz: float,
    ds: float,
    vx_c: float,
    vy_c: float,
    vz_c: float,
    v0x: float,
    v0y: float,
    v0z: float,
    a_loc: float,
    cos_phi_c: float,
    sin_phi_c: float,
) -> float:
    """Integrate ``ds * overlap`` along an axisymmetric step with azimuthal velocity rotation."""
    if a_loc <= 0.0:
        return 0.0
    x1 = x + ux * ds
    y1 = y + uy * ds
    if x * x + y * y <= 0.0 or x1 * x1 + y1 * y1 <= 0.0:
        dphi = 0.0
    else:
        dphi = abs(np.arctan2(x * y1 - y * x1, x * x1 + y * y1))
    n_sub = int(np.ceil(dphi / 0.03))
    if n_sub < 1:
        n_sub = 1
    elif n_sub > 32:
        n_sub = 32
    sub_ds = ds / float(n_sub)
    gl_u = (
        0.06943184420297371,
        0.33000947820757187,
        0.6699905217924281,
        0.9305681557970263,
    )
    gl_w = (
        0.17392742256872692,
        0.32607257743127310,
        0.32607257743127310,
        0.17392742256872692,
    )
    weight = 0.0
    for j in range(n_sub):
        t0 = float(j) * sub_ds
        for m in range(4):
            t_q = t0 + gl_u[m] * sub_ds
            vx, vy = _rotate_velocity_xy(
                vx_c,
                vy_c,
                x + ux * t_q,
                y + uy * t_q,
                cos_phi_c,
                sin_phi_c,
            )
            dv = (vx - v0x) * ux + (vy - v0y) * uy + (vz_c - v0z) * uz
            weight += (gl_w[m] * sub_ds) * _doppler_overlap(dv, a_loc)
    return weight


@njit(parallel=True, cache=True, fastmath=False)
def _integrate_velocity_coherent_cartesian(
    candidate_idx: np.ndarray,        # (Ncand, 3) int64 (ix, iy, iz)
    cell_centers: np.ndarray,         # (Ncand, 3) f64
    dirs: np.ndarray,                 # (Npix, 3) f64
    alpha0_stack: np.ndarray,         # (nx, ny, nz, nlin) f64, cm^-1
    velocity_xyz: np.ndarray,         # (nx, ny, nz, 3) f64, cm/s
    a_line: np.ndarray,               # (nx, ny, nz) f64, cm/s
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    z_edges: np.ndarray,
    max_ray_steps: int,
    reduction: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate coherent fields, returning rays or mean escape probability."""

    n_cand = candidate_idx.shape[0]
    n_dirs = dirs.shape[0]
    nx = alpha0_stack.shape[0]
    ny = alpha0_stack.shape[1]
    nz = alpha0_stack.shape[2]
    nlin = alpha0_stack.shape[3]

    n_reduced = n_dirs if reduction == 0 else 1
    out = np.zeros((n_cand, n_reduced, nlin), dtype=np.float64)
    step_limit_hits = np.zeros(n_cand, dtype=np.int64)

    xmin = x_edges[0]
    xmax = x_edges[-1]
    ymin = y_edges[0]
    ymax = y_edges[-1]
    zmin = z_edges[0]
    zmax = z_edges[-1]

    eps = 1.0e-12
    inv_npix = 1.0 / float(n_dirs)

    for c in prange(n_cand):
        ix0 = candidate_idx[c, 0]
        iy0 = candidate_idx[c, 1]
        iz0 = candidate_idx[c, 2]

        v0x = velocity_xyz[ix0, iy0, iz0, 0]
        v0y = velocity_xyz[ix0, iy0, iz0, 1]
        v0z = velocity_xyz[ix0, iy0, iz0, 2]

        # Per-cell scratch (thread-local).
        tau = np.zeros(nlin, dtype=np.float64)
        beta_sum = np.zeros(nlin, dtype=np.float64)

        for k in range(n_dirs):
            ux = dirs[k, 0]
            uy = dirs[k, 1]
            uz = dirs[k, 2]
            if ux == 0.0 and uy == 0.0 and uz == 0.0:
                if reduction == 1:
                    for m in range(nlin):
                        beta_sum[m] += 1.0
                continue

            x = cell_centers[c, 0]
            y = cell_centers[c, 1]
            z = cell_centers[c, 2]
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
                if reduction == 1:
                    for m in range(nlin):
                        beta_sum[m] += 1.0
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

            for m in range(nlin):
                tau[m] = 0.0
            t_curr = 0.0
            ray_terminated = False

            for _step in range(max_ray_steps):
                if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                    ray_terminated = True
                    break
                t_next = tMaxX
                if tMaxY < t_next:
                    t_next = tMaxY
                if tMaxZ < t_next:
                    t_next = tMaxZ
                tol = 1.0e-12 * (1.0 + np.abs(t_next))
                hit_x = np.abs(tMaxX - t_next) <= tol
                hit_y = np.abs(tMaxY - t_next) <= tol
                hit_z = np.abs(tMaxZ - t_next) <= tol
                ds = t_next - t_curr
                if ds <= 0.0 or not np.isfinite(ds):
                    ray_terminated = True
                    break

                dv = (
                    (velocity_xyz[ix, iy, iz, 0] - v0x) * ux
                    + (velocity_xyz[ix, iy, iz, 1] - v0y) * uy
                    + (velocity_xyz[ix, iy, iz, 2] - v0z) * uz
                )
                overlap = _doppler_overlap(dv, a_line[ix, iy, iz])
                if overlap > 0.0:
                    weight = overlap * ds
                    for m in range(nlin):
                        tau[m] += alpha0_stack[ix, iy, iz, m] * weight

                t_curr = t_next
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
                    ray_terminated = True

            if not ray_terminated:
                step_limit_hits[c] += 1

            if reduction == 0:
                for m in range(nlin):
                    out[c, k, m] = tau[m]
            else:
                for m in range(nlin):
                    beta_sum[m] += _beta_of_tau(2.0 * tau[m])

        if reduction == 1:
            for m in range(nlin):
                out[c, 0, m] = beta_sum[m] * inv_npix

    return out, step_limit_hits


@njit(parallel=True, cache=True, fastmath=False)
def _integrate_velocity_coherent_spherical(
    candidate_idx: np.ndarray,        # (Ncand, 3) int64 (ir, it, ip)
    cell_centers: np.ndarray,         # (Ncand, 3) f64
    dirs: np.ndarray,                 # (Npix, 3) f64
    alpha0_stack: np.ndarray,         # (nr, nt, nphi, nlin) f64, cm^-1
    velocity_xyz: np.ndarray,         # (nr, nt, nphi, 3) f64, cm/s
    a_line: np.ndarray,               # (nr, nt, nphi) f64, cm/s
    r_edges: np.ndarray,
    theta_edges: np.ndarray,
    phi_edges: np.ndarray,
    cos_theta_edges: np.ndarray,
    cos_phi_edges: np.ndarray,
    sin_phi_edges: np.ndarray,
    max_ray_steps: int,
    reduction: int,
    inner_boundary_mode: int,
    theta_boundary_mode: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate coherent fields, returning rays or mean escape probability."""

    n_cand = candidate_idx.shape[0]
    n_dirs = dirs.shape[0]
    nr = alpha0_stack.shape[0]
    nt = alpha0_stack.shape[1]
    nphi = alpha0_stack.shape[2]
    nlin = alpha0_stack.shape[3]

    n_reduced = n_dirs if reduction == 0 else 1
    out = np.zeros((n_cand, n_reduced, nlin), dtype=np.float64)
    step_limit_hits = np.zeros(n_cand, dtype=np.int64)

    rmin = r_edges[0]
    rmax = r_edges[-1]
    has_lower_theta_exterior = theta_edges[0] > 0.0
    has_upper_theta_exterior = theta_edges[-1] < np.pi
    axisymmetric_2d = (nphi == 1) and (abs((phi_edges[1] - phi_edges[0]) - 2.0 * np.pi) <= 1.0e-6)
    phi_c = 0.5 * (phi_edges[0] + phi_edges[1])
    cos_phi_c = np.cos(phi_c)
    sin_phi_c = np.sin(phi_c)
    inv_npix = 1.0 / float(n_dirs)

    for c in prange(n_cand):
        ir0 = candidate_idx[c, 0]
        it0 = candidate_idx[c, 1]
        ip0 = candidate_idx[c, 2]

        v0x = velocity_xyz[ir0, it0, ip0, 0]
        v0y = velocity_xyz[ir0, it0, ip0, 1]
        v0z = velocity_xyz[ir0, it0, ip0, 2]
        if axisymmetric_2d:
            v0x, v0y = _rotate_velocity_xy(
                v0x,
                v0y,
                cell_centers[c, 0],
                cell_centers[c, 1],
                cos_phi_c,
                sin_phi_c,
            )

        tau = np.zeros(nlin, dtype=np.float64)
        beta_sum = np.zeros(nlin, dtype=np.float64)

        for k in range(n_dirs):
            ux = dirs[k, 0]
            uy = dirs[k, 1]
            uz = dirs[k, 2]
            if ux == 0.0 and uy == 0.0 and uz == 0.0:
                if reduction == 1:
                    for m in range(nlin):
                        beta_sum[m] += 1.0
                continue

            x = cell_centers[c, 0]
            y = cell_centers[c, 1]
            z = cell_centers[c, 2]

            r = np.sqrt(x * x + y * y + z * z)
            if r <= rmin or r >= rmax:
                if reduction == 1:
                    for m in range(nlin):
                        beta_sum[m] += 1.0
                continue
            # The caller already knows the containing cell. Recomputing it from
            # atan2() can be wrong for meshes whose phi edges are [-pi, pi],
            # which would make negative-phi starting cells escape immediately.
            ir = ir0
            it = it0
            ip = ip0
            if ir < 0 or ir >= nr or it < 0 or it >= nt or ip < 0 or ip >= nphi:
                if reduction == 1:
                    for m in range(nlin):
                        beta_sum[m] += 1.0
                continue

            for m in range(nlin):
                tau[m] = 0.0
            ray_terminated = False

            for _step in range(max_ray_steps):
                if ir < 0 or ir >= nr or it < 0 or it >= nt:
                    ray_terminated = True
                    break
                r = np.sqrt(x * x + y * y + z * z)
                if r <= rmin or r >= rmax:
                    ray_terminated = True
                    break

                t_min = np.inf
                hit_dim = -1
                hit_side = -1

                t_r_lo = _t_to_radius_boundary(x, y, z, ux, uy, uz, r_edges[ir])
                if t_r_lo < t_min:
                    t_min = t_r_lo
                    hit_dim = 0
                    hit_side = 0
                if ir < nr:
                    t_r_hi = _t_to_radius_boundary(x, y, z, ux, uy, uz, r_edges[ir + 1])
                    if t_r_hi < t_min:
                        t_min = t_r_hi
                        hit_dim = 0
                        hit_side = 1
                if it > 0 or (
                    theta_boundary_mode == _THETA_BOUNDARY_VACUUM
                    and has_lower_theta_exterior
                ):
                    t_th_lo = _t_to_theta_boundary_from_cos(
                        x, y, z, ux, uy, uz, cos_theta_edges[it]
                    )
                    if t_th_lo < t_min:
                        t_min = t_th_lo
                        hit_dim = 1
                        hit_side = 0
                if it < nt - 1 or (
                    theta_boundary_mode == _THETA_BOUNDARY_VACUUM
                    and has_upper_theta_exterior
                ):
                    t_th_hi = _t_to_theta_boundary_from_cos(
                        x, y, z, ux, uy, uz, cos_theta_edges[it + 1]
                    )
                    if t_th_hi < t_min:
                        t_min = t_th_hi
                        hit_dim = 1
                        hit_side = 1
                t_phi_lo = _t_to_phi_boundary_from_trig(
                    x, y, ux, uy, cos_phi_edges[ip], sin_phi_edges[ip]
                )
                if t_phi_lo < t_min:
                    t_min = t_phi_lo
                    hit_dim = 2
                    hit_side = 0
                t_phi_hi = _t_to_phi_boundary_from_trig(
                    x, y, ux, uy, cos_phi_edges[ip + 1], sin_phi_edges[ip + 1]
                )
                if t_phi_hi < t_min:
                    t_min = t_phi_hi
                    hit_dim = 2
                    hit_side = 1

                if not np.isfinite(t_min) or t_min <= 0.0:
                    ray_terminated = True
                    break

                ds = t_min
                if axisymmetric_2d:
                    weight = _axisymmetric_segment_weight(
                        x,
                        y,
                        ux,
                        uy,
                        uz,
                        ds,
                        velocity_xyz[ir, it, ip, 0],
                        velocity_xyz[ir, it, ip, 1],
                        velocity_xyz[ir, it, ip, 2],
                        v0x,
                        v0y,
                        v0z,
                        a_line[ir, it, ip],
                        cos_phi_c,
                        sin_phi_c,
                    )
                else:
                    dv = (
                        (velocity_xyz[ir, it, ip, 0] - v0x) * ux
                        + (velocity_xyz[ir, it, ip, 1] - v0y) * uy
                        + (velocity_xyz[ir, it, ip, 2] - v0z) * uz
                    )
                    overlap = _doppler_overlap(dv, a_line[ir, it, ip])
                    weight = overlap * ds
                if weight > 0.0:
                    for m in range(nlin):
                        tau[m] += alpha0_stack[ir, it, ip, m] * weight

                x += ux * t_min
                y += uy * t_min
                z += uz * t_min

                if hit_dim == 0:
                    if hit_side == 0:
                        if ir > 0:
                            ir -= 1
                        elif inner_boundary_mode == _INNER_BOUNDARY_STOP:
                            ir = -1
                        else:
                            t_cavity = _t_to_radius_boundary(
                                x, y, z, ux, uy, uz, rmin
                            )
                            if not np.isfinite(t_cavity) or t_cavity <= 0.0:
                                ir = -1
                            else:
                                probe = 1.0e-9 * max(rmin, 1.0)
                                travel = t_cavity + probe
                                x += ux * travel
                                y += uy * travel
                                z += uz * travel
                                ir, it, ip = _spherical_indices_at_point(
                                    x,
                                    y,
                                    z,
                                    r_edges,
                                    theta_edges,
                                    phi_edges,
                                    theta_boundary_mode,
                                )
                    else:
                        ir += 1
                elif hit_dim == 1:
                    if hit_side == 0:
                        it -= 1
                    else:
                        it += 1
                elif hit_dim == 2:
                    if hit_side == 0:
                        ip -= 1
                        if ip < 0:
                            ip = nphi - 1
                    else:
                        ip += 1
                        if ip >= nphi:
                            ip = 0

                r_after = np.sqrt(x * x + y * y + z * z)
                if (
                    ir < 0
                    or ir >= nr
                    or it < 0
                    or it >= nt
                    or r_after <= rmin
                    or r_after >= rmax
                ):
                    ray_terminated = True

            if not ray_terminated:
                step_limit_hits[c] += 1

            if reduction == 0:
                for m in range(nlin):
                    out[c, k, m] = tau[m]
            else:
                for m in range(nlin):
                    beta_sum[m] += _beta_of_tau(2.0 * tau[m])

        if reduction == 1:
            for m in range(nlin):
                out[c, 0, m] = beta_sum[m] * inv_npix

    return out, step_limit_hits


@njit(parallel=True, cache=True, fastmath=False)
def _integrate_velocity_coherent_spherical_columns(
    candidate_idx: np.ndarray,
    cell_centers: np.ndarray,
    dirs: np.ndarray,
    field: np.ndarray,
    velocity_xyz: np.ndarray,
    a_line: np.ndarray,
    r_edges: np.ndarray,
    theta_edges: np.ndarray,
    phi_edges: np.ndarray,
    cos_theta_edges: np.ndarray,
    cos_phi_edges: np.ndarray,
    sin_phi_edges: np.ndarray,
    max_ray_steps: int,
    inner_boundary_mode: int,
    theta_boundary_mode: int,
) -> np.ndarray:
    """Integrate one coherent field with direction-major parallel work."""

    n_cand = candidate_idx.shape[0]
    n_dirs = dirs.shape[0]
    nr, nt, nphi = field.shape
    out = np.zeros((n_dirs, n_cand), dtype=np.float64)
    rmin = r_edges[0]
    rmax = r_edges[-1]
    has_lower_theta_exterior = theta_edges[0] > 0.0
    has_upper_theta_exterior = theta_edges[-1] < np.pi
    axisymmetric_2d = (nphi == 1) and (abs((phi_edges[1] - phi_edges[0]) - 2.0 * np.pi) <= 1.0e-6)
    phi_c = 0.5 * (phi_edges[0] + phi_edges[1])
    cos_phi_c = np.cos(phi_c)
    sin_phi_c = np.sin(phi_c)

    # Direction-major ordering distributes the complete set of source-cell
    # path lengths across each worker instead of assigning a radial block of
    # cells to one worker. Each (cell, direction) ray remains independent.
    for q in prange(n_cand * n_dirs):
        k = q // n_cand
        c = q - k * n_cand

        ir0 = candidate_idx[c, 0]
        it0 = candidate_idx[c, 1]
        ip0 = candidate_idx[c, 2]
        if ir0 < 0 or ir0 >= nr or it0 < 0 or it0 >= nt or ip0 < 0 or ip0 >= nphi:
            continue

        ux = dirs[k, 0]
        uy = dirs[k, 1]
        uz = dirs[k, 2]
        if ux == 0.0 and uy == 0.0 and uz == 0.0:
            continue

        x = cell_centers[c, 0]
        y = cell_centers[c, 1]
        z = cell_centers[c, 2]
        radius = np.sqrt(x * x + y * y + z * z)
        if radius <= rmin or radius >= rmax:
            continue

        ir = ir0
        it = it0
        ip = ip0
        v0x = velocity_xyz[ir0, it0, ip0, 0]
        v0y = velocity_xyz[ir0, it0, ip0, 1]
        v0z = velocity_xyz[ir0, it0, ip0, 2]
        if axisymmetric_2d:
            v0x, v0y = _rotate_velocity_xy(
                v0x,
                v0y,
                x,
                y,
                cos_phi_c,
                sin_phi_c,
            )
        column = 0.0

        for _step in range(max_ray_steps):
            if ir < 0 or ir >= nr or it < 0 or it >= nt:
                break
            radius = np.sqrt(x * x + y * y + z * z)
            if radius <= rmin or radius >= rmax:
                break

            t_min = np.inf
            hit_dim = -1
            hit_side = -1

            value = _t_to_radius_boundary(
                x, y, z, ux, uy, uz, r_edges[ir]
            )
            if value < t_min:
                t_min = value
                hit_dim = 0
                hit_side = 0
            if ir < nr:
                value = _t_to_radius_boundary(
                    x, y, z, ux, uy, uz, r_edges[ir + 1]
                )
                if value < t_min:
                    t_min = value
                    hit_dim = 0
                    hit_side = 1
            if it > 0 or (
                theta_boundary_mode == _THETA_BOUNDARY_VACUUM
                and has_lower_theta_exterior
            ):
                value = _t_to_theta_boundary_from_cos(
                    x, y, z, ux, uy, uz, cos_theta_edges[it]
                )
                if value < t_min:
                    t_min = value
                    hit_dim = 1
                    hit_side = 0
            if it < nt - 1 or (
                theta_boundary_mode == _THETA_BOUNDARY_VACUUM
                and has_upper_theta_exterior
            ):
                value = _t_to_theta_boundary_from_cos(
                    x, y, z, ux, uy, uz, cos_theta_edges[it + 1]
                )
                if value < t_min:
                    t_min = value
                    hit_dim = 1
                    hit_side = 1

            value = _t_to_phi_boundary_from_trig(
                x, y, ux, uy, cos_phi_edges[ip], sin_phi_edges[ip]
            )
            if value < t_min:
                t_min = value
                hit_dim = 2
                hit_side = 0
            value = _t_to_phi_boundary_from_trig(
                x, y, ux, uy, cos_phi_edges[ip + 1], sin_phi_edges[ip + 1]
            )
            if value < t_min:
                t_min = value
                hit_dim = 2
                hit_side = 1

            if not np.isfinite(t_min) or t_min <= 0.0:
                break

            if axisymmetric_2d:
                weight = _axisymmetric_segment_weight(
                    x,
                    y,
                    ux,
                    uy,
                    uz,
                    t_min,
                    velocity_xyz[ir, it, ip, 0],
                    velocity_xyz[ir, it, ip, 1],
                    velocity_xyz[ir, it, ip, 2],
                    v0x,
                    v0y,
                    v0z,
                    a_line[ir, it, ip],
                    cos_phi_c,
                    sin_phi_c,
                )
            else:
                dv = (
                    (velocity_xyz[ir, it, ip, 0] - v0x) * ux
                    + (velocity_xyz[ir, it, ip, 1] - v0y) * uy
                    + (velocity_xyz[ir, it, ip, 2] - v0z) * uz
                )
                overlap = _doppler_overlap(dv, a_line[ir, it, ip])
                weight = overlap * t_min
            if weight > 0.0:
                column += field[ir, it, ip] * weight

            x += ux * t_min
            y += uy * t_min
            z += uz * t_min

            if hit_dim == 0:
                if hit_side == 0:
                    if ir > 0:
                        ir -= 1
                    elif inner_boundary_mode == _INNER_BOUNDARY_STOP:
                        ir = -1
                    else:
                        t_cavity = _t_to_radius_boundary(
                            x, y, z, ux, uy, uz, rmin
                        )
                        if not np.isfinite(t_cavity) or t_cavity <= 0.0:
                            ir = -1
                        else:
                            probe = 1.0e-9 * max(rmin, 1.0)
                            travel = t_cavity + probe
                            x += ux * travel
                            y += uy * travel
                            z += uz * travel
                            ir, it, ip = _spherical_indices_at_point(
                                x,
                                y,
                                z,
                                r_edges,
                                theta_edges,
                                phi_edges,
                                theta_boundary_mode,
                            )
                else:
                    ir += 1
            elif hit_dim == 1:
                if hit_side == 0:
                    it -= 1
                else:
                    it += 1
            elif hit_dim == 2:
                if hit_side == 0:
                    ip -= 1
                    if ip < 0:
                        ip = nphi - 1
                else:
                    ip += 1
                    if ip >= nphi:
                        ip = 0

            r_after = np.sqrt(x * x + y * y + z * z)
            if (
                ir < 0
                or ir >= nr
                or it < 0
                or it >= nt
                or r_after <= rmin
                or r_after >= rmax
            ):
                break

        out[k, c] = column

    return out


def _spherical_edge_tables(
    tracer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return contiguous spherical edge and precomputed trig arrays."""
    r_edges = np.ascontiguousarray(tracer.r_edges, dtype=np.float64)
    theta_edges = np.ascontiguousarray(tracer.theta_edges, dtype=np.float64)
    phi_edges = np.ascontiguousarray(tracer.phi_edges, dtype=np.float64)
    cos_theta_edges = np.ascontiguousarray(np.cos(theta_edges), dtype=np.float64)
    cos_phi_edges = np.ascontiguousarray(np.cos(phi_edges), dtype=np.float64)
    sin_phi_edges = np.ascontiguousarray(np.sin(phi_edges), dtype=np.float64)
    return (
        r_edges,
        theta_edges,
        phi_edges,
        cos_theta_edges,
        cos_phi_edges,
        sin_phi_edges,
    )


def _warn_ray_step_limit(
    *,
    coordinate_system: str,
    step_limit_hits: int,
    total_rays: int,
    max_ray_steps: int,
) -> None:
    """Warn once when ray integration stops at the configured step limit."""

    if step_limit_hits <= 0:
        return
    logger.warning(
        "HEALPix %s integration reached max_ray_steps=%d for %d/%d rays; "
        "returning optical depths truncated at the step limit",
        coordinate_system,
        max_ray_steps,
        step_limit_hits,
        total_rays,
    )


def compute_velocity_coherent_columns_healpix(
    *,
    mesh,
    tracer,
    candidate_idx: np.ndarray,
    cell_centers: np.ndarray,
    dirs: np.ndarray,
    density_over_width: np.ndarray,
    velocity_xyz: np.ndarray,
    a_line: np.ndarray,
    max_ray_steps: int = 200_000,
    spherical_inner_boundary: str = "vacuum_cavity",
    spherical_theta_boundary: str = "boundary_cell_to_rmax",
) -> np.ndarray:
    """Integrate direction-dependent velocity-coherent columns.

    On 2D axisymmetric spherical meshes (``nphi == 1`` spanning ``2*pi``),
    cell-center velocities are rotated azimuthally into each ray segment's
    local frame.

    Parameters
    ----------
    mesh : diskbridge.model.mesh.Mesh
        Spherical or Cartesian mesh.
    tracer : SphericalHealpixRayTracer or CartesianHealpixRayTracer
        Ray tracer holding cell-edge arrays.
    candidate_idx : ndarray, shape (Ncand, 3)
        Native mesh indices of source cells.
    cell_centers : ndarray, shape (Ncand, 3)
        Cartesian cell-center coordinates in cm.
    dirs : ndarray, shape (Npix, 3)
        Ray direction vectors (normalized internally).
    density_over_width : ndarray, shape (n0, n1, n2)
        Coherent density per unit velocity width, normally ``n_CO / a_CO``.
    velocity_xyz : ndarray, shape (n0, n1, n2, 3)
        Cartesian gas velocities at cell centers in cm/s.
    a_line : ndarray, shape (n0, n1, n2)
        Line Doppler width parameter in cm/s.
    max_ray_steps : int, optional
        Maximum cell crossings per ray.
    spherical_inner_boundary : {"stop", "vacuum_cavity"}, optional
        For spherical meshes, stop rays at ``rmin`` or cross the unmodelled
        central cavity with zero opacity and resume on the far side.
    spherical_theta_boundary : {"vacuum", "boundary_cell_to_rmax"}, optional
        For spherical meshes whose theta range does not cover the full sphere,
        stop rays at the theta edge or extend the boundary-cell fields through
        the uncovered angular region until the ray reaches ``rmax``.

    Returns
    -------
    columns : ndarray, shape (Ncand, Npix)
        Velocity-coherent columns in ``cm^-2 / (cm s^-1)``.
    """

    inner_mode, theta_mode = _spherical_boundary_mode_codes(
        spherical_inner_boundary,
        spherical_theta_boundary,
    )
    candidate_idx = np.ascontiguousarray(candidate_idx, dtype=np.int64)
    cell_centers = np.ascontiguousarray(cell_centers, dtype=np.float64)
    dirs = _unit_directions(dirs)
    field = np.ascontiguousarray(density_over_width, dtype=np.float64)
    velocity_xyz = np.ascontiguousarray(velocity_xyz, dtype=np.float64)
    a_line = np.ascontiguousarray(a_line, dtype=np.float64)
    if mesh.coord_system == "cartesian":
        out, _step_limit_hits = _integrate_velocity_coherent_cartesian(
            candidate_idx,
            cell_centers,
            dirs,
            np.ascontiguousarray(field[..., None], dtype=np.float64),
            velocity_xyz,
            a_line,
            np.ascontiguousarray(tracer.x_edges, dtype=np.float64),
            np.ascontiguousarray(tracer.y_edges, dtype=np.float64),
            np.ascontiguousarray(tracer.z_edges, dtype=np.float64),
            int(max_ray_steps),
            0,
        )
    elif mesh.coord_system == "spherical":
        (
            r_edges,
            theta_edges,
            phi_edges,
            cos_theta_edges,
            cos_phi_edges,
            sin_phi_edges,
        ) = _spherical_edge_tables(tracer)
        direction_major = _integrate_velocity_coherent_spherical_columns(
            candidate_idx,
            cell_centers,
            dirs,
            field,
            velocity_xyz,
            a_line,
            r_edges,
            theta_edges,
            phi_edges,
            cos_theta_edges,
            cos_phi_edges,
            sin_phi_edges,
            int(max_ray_steps),
            inner_mode,
            theta_mode,
        )
        return np.ascontiguousarray(direction_major.T)
    else:
        raise ValueError(
            "Velocity-coherent HEALPix integration requires spherical or "
            f"Cartesian mesh, got {mesh.coord_system!r}"
        )
    return out[:, :, 0]


def compute_escape_probabilities_healpix(
    *,
    mesh,
    tracer,
    candidate_idx: np.ndarray,
    cell_centers: np.ndarray,
    dirs: np.ndarray,
    alpha0_stack: np.ndarray,
    velocity_xyz: np.ndarray,
    a_line: np.ndarray,
    max_ray_steps: int = 200_000,
    chunk_size: int | None = None,
    spherical_inner_boundary: str = "vacuum_cavity",
    spherical_theta_boundary: str = "boundary_cell_to_rmax",
) -> np.ndarray:
    """Compute direction-averaged escape probability per candidate cell, per line.

    Each HEALPix ray integrates the one-sided line-center optical depth
    ``tau_ray`` from the cell center to the boundary, capturing the half-Gaussian
    resonance integral ``0.5 * tau_Sob`` in a uniform velocity gradient, and
    evaluates ``_beta_of_tau(2.0 * tau_ray)`` so that constant velocity
    gradients recover ``(1 - exp(-tau_Sob)) / tau_Sob``. On 2D axisymmetric
    spherical meshes (``nphi == 1`` spanning ``2*pi``), cell-center velocities
    are rotated azimuthally into each ray segment's local frame.

    Parameters
    ----------
    mesh : diskbridge.model.mesh.Mesh
    tracer : SphericalHealpixRayTracer or CartesianHealpixRayTracer
    candidate_idx : ndarray, shape (Ncand, 3)
    cell_centers : ndarray, shape (Ncand, 3)
    dirs : ndarray, shape (Npix, 3)
    alpha0_stack : ndarray, shape (n0, n1, n2, nlin)
        Line-center opacities in cm^-1, in native mesh order with lines along
        the trailing axis.
    velocity_xyz : ndarray, shape (n0, n1, n2, 3)
        Cartesian gas velocities at cell centers, cm/s, native mesh order.
    a_line : ndarray, shape (n0, n1, n2)
        Total line broadening parameter (thermal + microturbulence) in cm/s.
    max_ray_steps : int
    chunk_size : int or None
        If not None, candidates are processed in chunks of this size.
    spherical_inner_boundary : {"stop", "vacuum_cavity"}, optional
        For spherical meshes, stop rays at ``rmin`` or cross the unmodelled
        central cavity with zero opacity and resume on the far side.
    spherical_theta_boundary : {"vacuum", "boundary_cell_to_rmax"}, optional
        For spherical meshes whose theta range does not cover the full sphere,
        stop rays at the theta edge or extend the boundary-cell fields through
        the uncovered angular region until the ray reaches ``rmax``.

    Returns
    -------
    beta : ndarray, shape (Ncand, nlin)
    """

    candidate_idx = np.ascontiguousarray(candidate_idx, dtype=np.int64)
    cell_centers = np.ascontiguousarray(cell_centers, dtype=np.float64)
    dirs = _unit_directions(dirs)
    alpha0_stack = np.ascontiguousarray(alpha0_stack, dtype=np.float64)
    velocity_xyz = np.ascontiguousarray(velocity_xyz, dtype=np.float64)
    a_line = np.ascontiguousarray(a_line, dtype=np.float64)
    if alpha0_stack.ndim != 4 or alpha0_stack.shape[:3] != a_line.shape:
        raise ValueError(
            "alpha0_stack must have shape (n0, n1, n2, nlin) matching a_line "
            f"shape {a_line.shape}; got {alpha0_stack.shape}"
        )
    n_cand = candidate_idx.shape[0]
    nlin = alpha0_stack.shape[3]
    if n_cand == 0:
        return np.zeros((0, nlin), dtype=np.float64)

    inner_mode, theta_mode = _spherical_boundary_mode_codes(
        spherical_inner_boundary,
        spherical_theta_boundary,
    )
    if mesh.coord_system == "cartesian":
        geometry_tables = (
            np.ascontiguousarray(tracer.x_edges, dtype=np.float64),
            np.ascontiguousarray(tracer.y_edges, dtype=np.float64),
            np.ascontiguousarray(tracer.z_edges, dtype=np.float64),
        )
    elif mesh.coord_system == "spherical":
        geometry_tables = _spherical_edge_tables(tracer)
    else:
        raise ValueError(
            "HEALPix escape kernel requires spherical or cartesian mesh, "
            f"got {mesh.coord_system!r}"
        )

    if chunk_size is None or chunk_size >= n_cand:
        beta, step_limit_hits = _dispatch_compute_beta(
            coord_system=mesh.coord_system,
            geometry_tables=geometry_tables,
            candidate_idx=candidate_idx,
            cell_centers=cell_centers,
            dirs=dirs,
            alpha0_stack=alpha0_stack,
            velocity_xyz=velocity_xyz,
            a_line=a_line,
            max_ray_steps=int(max_ray_steps),
            inner_boundary_mode=inner_mode,
            theta_boundary_mode=theta_mode,
        )
        _warn_ray_step_limit(
            coordinate_system=mesh.coord_system,
            step_limit_hits=step_limit_hits,
            total_rays=int(n_cand * dirs.shape[0]),
            max_ray_steps=int(max_ray_steps),
        )
        return beta

    out = np.empty((n_cand, nlin), dtype=np.float64)
    step_limit_hits = 0
    for start in range(0, n_cand, int(chunk_size)):
        end = min(start + int(chunk_size), n_cand)
        t0 = time.perf_counter()
        logger.info(
            "HEALPix escape beta chunk: cells %d:%d / %d",
            start,
            end,
            n_cand,
        )
        beta_chunk, chunk_step_limit_hits = _dispatch_compute_beta(
            coord_system=mesh.coord_system,
            geometry_tables=geometry_tables,
            candidate_idx=candidate_idx[start:end],
            cell_centers=cell_centers[start:end],
            dirs=dirs,
            alpha0_stack=alpha0_stack,
            velocity_xyz=velocity_xyz,
            a_line=a_line,
            max_ray_steps=int(max_ray_steps),
            inner_boundary_mode=inner_mode,
            theta_boundary_mode=theta_mode,
        )
        out[start:end] = beta_chunk
        step_limit_hits += chunk_step_limit_hits
        logger.info(
            "HEALPix escape beta chunk done: cells %d:%d / %d (%.2f s)",
            start,
            end,
            n_cand,
            time.perf_counter() - t0,
        )
    _warn_ray_step_limit(
        coordinate_system=mesh.coord_system,
        step_limit_hits=step_limit_hits,
        total_rays=int(n_cand * dirs.shape[0]),
        max_ray_steps=int(max_ray_steps),
    )
    return out


def _dispatch_compute_beta(
    *,
    coord_system: str,
    geometry_tables: tuple[np.ndarray, ...],
    candidate_idx: np.ndarray,
    cell_centers: np.ndarray,
    dirs: np.ndarray,
    alpha0_stack: np.ndarray,
    velocity_xyz: np.ndarray,
    a_line: np.ndarray,
    max_ray_steps: int,
    inner_boundary_mode: int,
    theta_boundary_mode: int,
) -> tuple[np.ndarray, int]:
    if coord_system == "cartesian":
        x_edges, y_edges, z_edges = geometry_tables
        out, hits = _integrate_velocity_coherent_cartesian(
            candidate_idx,
            cell_centers,
            dirs,
            alpha0_stack,
            velocity_xyz,
            a_line,
            x_edges,
            y_edges,
            z_edges,
            max_ray_steps,
            1,
        )
        return out[:, 0, :], int(np.sum(hits))
    (
        r_edges,
        theta_edges,
        phi_edges,
        cos_theta_edges,
        cos_phi_edges,
        sin_phi_edges,
    ) = geometry_tables
    out, hits = _integrate_velocity_coherent_spherical(
        candidate_idx,
        cell_centers,
        dirs,
        alpha0_stack,
        velocity_xyz,
        a_line,
        r_edges,
        theta_edges,
        phi_edges,
        cos_theta_edges,
        cos_phi_edges,
        sin_phi_edges,
        max_ray_steps,
        1,
        inner_boundary_mode,
        theta_boundary_mode,
    )
    return out[:, 0, :], int(np.sum(hits))


__all__ = [
    "compute_escape_probabilities_healpix",
    "compute_velocity_coherent_columns_healpix",
    "_beta_of_tau",
]
