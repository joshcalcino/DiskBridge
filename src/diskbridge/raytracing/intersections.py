"""Numba spherical surface-intersection primitives for ray marching."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _positive_quadratic_roots(
    a: float,
    b: float,
    c: float,
    minimum_t: float,
) -> tuple[float, float]:
    """Return the positive real roots in ascending order."""
    if a == 0.0:
        if b == 0.0:
            return np.inf, np.inf
        t = -c / b
        if t > minimum_t:
            return t, np.inf
        return np.inf, np.inf

    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return np.inf, np.inf

    sqrt_disc = np.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)
    if t1 > t2:
        temporary = t1
        t1 = t2
        t2 = temporary
    if t1 <= minimum_t:
        t1 = np.inf
    if t2 <= minimum_t:
        t2 = np.inf
    if t2 < t1:
        temporary = t1
        t1 = t2
        t2 = temporary
    return t1, t2


@njit(cache=True)
def _t_to_radius_boundary(
    x: float,
    y: float,
    z: float,
    dx: float,
    dy: float,
    dz: float,
    r_edge: float,
) -> float:
    """Return distance to the nearest forward intersection with sphere ``r_edge``."""
    a = dx * dx + dy * dy + dz * dz
    b = 2.0 * (x * dx + y * dy + z * dz)
    c = x * x + y * y + z * z - r_edge * r_edge
    radius = np.sqrt(x * x + y * y + z * z)
    minimum_t = 1.0e-10 * max(radius, 1.0)
    t1, _ = _positive_quadratic_roots(a, b, c, minimum_t)
    return t1


@njit(cache=True)
def _t_to_theta_boundary_from_cos(
    x: float,
    y: float,
    z: float,
    dx: float,
    dy: float,
    dz: float,
    c: float,
) -> float:
    """Return distance to the nearest forward hit on cone ``cos(theta) = c``."""
    c2 = c * c
    s2 = 1.0 - c2

    if s2 < 1e-12:
        return np.inf

    radius = np.sqrt(x * x + y * y + z * z)
    minimum_t = 1.0e-10 * max(radius, 1.0)
    if abs(c) < 1.0e-12:
        if dz == 0.0:
            return np.inf
        t = -z / dz
        return t if t > minimum_t else np.inf

    A = s2 * dz * dz - c2 * dx * dx - c2 * dy * dy
    B = 2.0 * (s2 * z * dz - c2 * x * dx - c2 * y * dy)
    C = s2 * z * z - c2 * x * x - c2 * y * y

    t1, t2 = _positive_quadratic_roots(A, B, C, minimum_t)

    # The quadratic describes both halves of a cone. A theta boundary is
    # only the half with the same sign of z as cos(theta_edge).
    for t in (t1, t2):
        if not np.isfinite(t):
            continue
        x_hit = x + dx * t
        y_hit = y + dy * t
        z_hit = z + dz * t
        r_hit = np.sqrt(x_hit * x_hit + y_hit * y_hit + z_hit * z_hit)
        if r_hit == 0.0:
            continue
        branch_tolerance = 1.0e-10 * r_hit
        if z_hit * c >= -branch_tolerance:
            return t
    return np.inf


@njit(cache=True)
def _t_to_phi_boundary_from_trig(
    x: float,
    y: float,
    dx: float,
    dy: float,
    c: float,
    s: float,
) -> float:
    """Return distance to the nearest forward hit on half-plane ``(cos phi, sin phi)``."""
    denom = dy * c - dx * s
    if np.abs(denom) < 1e-14:
        return np.inf

    num = -(y * c - x * s)
    t = num / denom
    radius = np.sqrt(x * x + y * y)
    minimum_t = 1.0e-10 * max(radius, 1.0)
    if t > minimum_t:
        x_hit = x + dx * t
        y_hit = y + dy * t
        # A constant-phi boundary is a half-plane. Reject the opposite
        # azimuth, which lies on the same infinite Cartesian plane.
        radial_projection = x_hit * c + y_hit * s
        hit_radius = np.sqrt(x_hit * x_hit + y_hit * y_hit)
        if radial_projection >= -1.0e-10 * max(hit_radius, 1.0):
            return t
    return np.inf


@njit(cache=True)
def _t_to_radius_fast(
    r2: float,
    rd: float,
    r_edge_sq: float,
    minimum_t: float,
) -> float:
    """Fast unit-direction sphere intersection avoiding redundant ``a`` and ``r^2``."""
    disc_4 = rd * rd - (r2 - r_edge_sq)
    if disc_4 < 0.0:
        return np.inf
    sqrt_disc = np.sqrt(disc_4)
    t1 = -rd - sqrt_disc
    if t1 > minimum_t:
        return t1
    t2 = -rd + sqrt_disc
    if t2 > minimum_t:
        return t2
    return np.inf


@njit(cache=True)
def _t_to_theta_fast(
    z: float,
    dz: float,
    z2: float,
    r2: float,
    rd: float,
    rho_xy2: float,
    dxy2: float,
    dz2: float,
    xy_dxy: float,
    z_dz: float,
    c: float,
    c2: float,
    s2: float,
    minimum_t: float,
) -> float:
    """Fast forward hit on cone ``cos(theta) = c`` from precomputed state."""
    if s2 < 1.0e-12:
        return np.inf
    if abs(c) < 1.0e-12:
        if dz == 0.0:
            return np.inf
        t = -z / dz
        return t if t > minimum_t else np.inf

    A = s2 * dz2 - c2 * dxy2
    B_half = s2 * z_dz - c2 * xy_dxy
    C = s2 * z2 - c2 * rho_xy2

    if abs(A) <= 1.0e-15 * (s2 * dz2 + c2 * dxy2 + 1.0e-30):
        if B_half == 0.0:
            return np.inf
        t1 = -C / (2.0 * B_half)
        t2 = np.inf
    else:
        disc_4 = B_half * B_half - A * C
        if disc_4 < 0.0:
            return np.inf
        sqrt_disc = np.sqrt(disc_4)
        inv_A = 1.0 / A
        r1 = (-B_half - sqrt_disc) * inv_A
        r2_root = (-B_half + sqrt_disc) * inv_A
        if r1 <= r2_root:
            t1 = r1
            t2 = r2_root
        else:
            t1 = r2_root
            t2 = r1

    if t1 > minimum_t and np.isfinite(t1):
        z_hit = z + dz * t1
        zc = z_hit * c
        if zc >= 0.0:
            return t1
        r2_hit = r2 + 2.0 * rd * t1 + t1 * t1
        if r2_hit > 0.0 and zc >= -1.0e-10 * np.sqrt(r2_hit):
            return t1

    if t2 > minimum_t and np.isfinite(t2):
        z_hit = z + dz * t2
        zc = z_hit * c
        if zc >= 0.0:
            return t2
        r2_hit = r2 + 2.0 * rd * t2 + t2 * t2
        if r2_hit > 0.0 and zc >= -1.0e-10 * np.sqrt(r2_hit):
            return t2

    return np.inf


@njit(cache=True)
def _t_to_phi_fast(
    x: float,
    y: float,
    dx: float,
    dy: float,
    c: float,
    s: float,
    minimum_t_phi: float,
) -> float:
    """Fast forward hit on half-plane ``(cos phi, sin phi)``."""
    denom = dy * c - dx * s
    if np.abs(denom) < 1.0e-14:
        return np.inf
    t = -(y * c - x * s) / denom
    if t > minimum_t_phi:
        x_hit = x + dx * t
        y_hit = y + dy * t
        radial_projection = x_hit * c + y_hit * s
        if radial_projection >= 0.0:
            return t
        hit_r2 = x_hit * x_hit + y_hit * y_hit
        limit = 1.0e-10 * (np.sqrt(hit_r2) if hit_r2 > 1.0 else 1.0)
        if radial_projection >= -limit:
            return t
    return np.inf


@njit(cache=True, inline="always")
def _cone_roots_ca(
    z_ca: float,
    dz: float,
    z_ca2: float,
    b2: float,
    rho_ca2: float,
    dxy2: float,
    dz2: float,
    xy_ca_dxy: float,
    z_ca_dz: float,
    c: float,
    c2: float,
    s2: float,
    tau_min: float,
) -> tuple[float, float]:
    """Return up to two sorted forward ``tau`` hits on cone ``cos(theta) = c``."""
    if s2 < 1.0e-12:
        return np.inf, np.inf
    if abs(c) < 1.0e-12:
        if dz == 0.0:
            return np.inf, np.inf
        tau = -z_ca / dz
        return (tau, np.inf) if tau > tau_min else (np.inf, np.inf)

    A = s2 * dz2 - c2 * dxy2
    B_half = s2 * z_ca_dz - c2 * xy_ca_dxy
    C = s2 * z_ca2 - c2 * rho_ca2

    if abs(A) <= 1.0e-15 * (s2 * dz2 + c2 * dxy2 + 1.0e-30):
        if B_half == 0.0:
            return np.inf, np.inf
        t1 = -C / (2.0 * B_half)
        t2 = np.inf
    else:
        disc_4 = B_half * B_half - A * C
        if disc_4 < 0.0:
            return np.inf, np.inf
        sqrt_disc = np.sqrt(disc_4)
        inv_A = 1.0 / A
        r1 = (-B_half - sqrt_disc) * inv_A
        r2 = (-B_half + sqrt_disc) * inv_A
        if r1 <= r2:
            t1, t2 = r1, r2
        else:
            t1, t2 = r2, r1

    out1 = np.inf
    out2 = np.inf
    if t1 > tau_min and np.isfinite(t1):
        zc = (z_ca + dz * t1) * c
        if zc >= 0.0 or zc >= -1.0e-10 * np.sqrt(b2 + t1 * t1):
            out1 = t1
    if t2 > tau_min and np.isfinite(t2):
        zc = (z_ca + dz * t2) * c
        if zc >= 0.0 or zc >= -1.0e-10 * np.sqrt(b2 + t2 * t2):
            if out1 == np.inf:
                out1 = t2
            else:
                out2 = t2
    return out1, out2


@njit(cache=True, inline="always")
def _phi_tau_ca(
    x_ca: float,
    y_ca: float,
    dx: float,
    dy: float,
    c: float,
    s_sin: float,
    tau_min: float,
) -> float:
    """Return forward ``tau`` hit on half-plane ``(cos phi, sin phi)``."""
    denom = dy * c - dx * s_sin
    if np.abs(denom) < 1.0e-14:
        return np.inf
    tau = -(y_ca * c - x_ca * s_sin) / denom
    if tau > tau_min:
        xh = x_ca + dx * tau
        yh = y_ca + dy * tau
        radial_projection = xh * c + yh * s_sin
        if radial_projection >= 0.0:
            return tau
        hr2 = xh * xh + yh * yh
        limit = 1.0e-10 * (np.sqrt(hr2) if hr2 > 1.0 else 1.0)
        if radial_projection >= -limit:
            return tau
    return np.inf
