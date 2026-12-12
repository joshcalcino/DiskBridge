from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from diskbridge.raytracing import _as_f64
from diskbridge.chemistry.shielding.visser_shielding import N_SHIELD_MIN, VisserShielding


def effective_1d_axis(mesh, shape: tuple[int, ...]) -> Tuple[str, int]:
    active_axes = [a for a in mesh.axis_names() if mesh.ncell(a) is not None]
    if len(active_axes) != len(shape):
        raise ValueError(
            f"mesh active axes do not match array shape: axes={active_axes}, shape={shape}"
        )

    non_singleton = [i for i, n in enumerate(shape) if int(n) > 1]
    if len(non_singleton) != 1:
        raise ValueError(
            f"mesh is not effectively 1D: shape={shape} (non-singleton axes={non_singleton})"
        )

    axis_index = int(non_singleton[0])
    axis_name = str(active_axes[axis_index])
    return axis_name, axis_index


def is_effectively_1d(mesh, shape: tuple[int, ...]) -> bool:
    active_axes = [a for a in mesh.axis_names() if mesh.ncell(a) is not None]
    if len(active_axes) != len(shape):
        return False
    n_non_singleton = sum(int(n) > 1 for n in shape)
    return n_non_singleton == 1


def column_to_outer_boundary_1d(
    mesh,
    n_field: np.ndarray,
    *,
    axis_name: str,
    axis_index: int,
    outer: str = "max",
) -> np.ndarray:
    n_field = _as_f64("n_field", n_field)
    if np.shape(n_field) != tuple(mesh.shape):
        raise ValueError(
            f"n_field must match mesh.shape, got {np.shape(n_field)} vs {tuple(mesh.shape)}"
        )

    e_cm = mesh.edges_f64(axis_name, "cm")
    dx = np.diff(e_cm)

    if n_field.ndim == 1:
        line = n_field
    else:
        idx = [0] * n_field.ndim
        idx[axis_index] = slice(None)
        line = n_field[tuple(idx)]

    if line.size != dx.size:
        raise ValueError(
            f"axis length mismatch: line.size={line.size}, dx.size={dx.size}"
        )

    contrib = line * dx

    if outer == "max":
        cum = np.cumsum(contrib[::-1])[::-1]
        N_line = cum - 0.5 * contrib
    elif outer == "min":
        cum = np.cumsum(contrib)
        N_line = cum - 0.5 * contrib
    elif outer == "both":
        cum_max = np.cumsum(contrib[::-1])[::-1]
        N_max = cum_max - 0.5 * contrib

        cum_min = np.cumsum(contrib)
        N_min = cum_min - 0.5 * contrib

        N_line = np.minimum(N_min, N_max)
    else:
        raise ValueError(f"outer must be 'max', 'min', or 'both', got {outer!r}")

    if n_field.ndim == 1:
        return np.ascontiguousarray(N_line, dtype=np.float64)

    reshape = [1] * n_field.ndim
    reshape[axis_index] = int(N_line.size)
    N = np.broadcast_to(N_line.reshape(reshape), n_field.shape)
    return np.ascontiguousarray(N, dtype=np.float64)


def _effective_b_kms(
    column: np.ndarray,
    column_b2: np.ndarray,
    fallback_b_kms: float,
) -> np.ndarray:
    """Return column-weighted effective Doppler parameter [km/s]."""
    return np.sqrt(
        np.divide(
            column_b2,
            column,
            out=np.full_like(column, float(fallback_b_kms) ** 2),
            where=column > N_SHIELD_MIN,
        )
    )


def _pdr_shielding_one_side(
    mesh,
    *,
    axis_name: str,
    axis_index: int,
    nH2_cgs: np.ndarray,
    nC_cgs: np.ndarray,
    nCO_cgs: Optional[np.ndarray],
    visser: Optional[VisserShielding],
    b_H2_kms: float,
    b_CO_kms: Optional[float],
    b_H2_grid: Optional[np.ndarray],
    b_CO_grid: Optional[np.ndarray],
    side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (theta_h2, theta_co, theta_c) along one 1-D boundary side."""
    from diskbridge.chemistry.shielding.h2_db96 import h2_self_shielding_db96

    N_H2 = column_to_outer_boundary_1d(
        mesh, nH2_cgs, axis_name=axis_name, axis_index=axis_index, outer=side
    )
    N_C = column_to_outer_boundary_1d(
        mesh, nC_cgs, axis_name=axis_name, axis_index=axis_index, outer=side
    )

    if b_H2_grid is not None:
        N_H2_b2 = column_to_outer_boundary_1d(
            mesh,
            nH2_cgs * b_H2_grid * b_H2_grid,
            axis_name=axis_name,
            axis_index=axis_index,
            outer=side,
        )
        b_H2_eff = _effective_b_kms(N_H2, N_H2_b2, b_H2_kms)
    else:
        b_H2_eff = float(b_H2_kms)

    theta_h2 = h2_self_shielding_db96(N_H2, b5=b_H2_eff)

    theta_co = np.ones_like(nH2_cgs, dtype=np.float64)
    if visser is not None:
        assert nCO_cgs is not None
        N_CO = column_to_outer_boundary_1d(
            mesh, nCO_cgs, axis_name=axis_name, axis_index=axis_index, outer=side
        )
        if b_CO_grid is not None:
            N_CO_b2 = column_to_outer_boundary_1d(
                mesh,
                nCO_cgs * b_CO_grid * b_CO_grid,
                axis_name=axis_name,
                axis_index=axis_index,
                outer=side,
            )
            b_eff = _effective_b_kms(N_CO, N_CO_b2, float(b_CO_kms))
            theta_co = visser.theta_interpolated_b("co", N_CO, N_H2, b_eff)
        else:
            theta_co = visser.theta("co", N_CO, N_H2, b_kms=float(b_CO_kms))

    AH2 = 1.17e-8
    tau_H2 = 1.2e-14 * 2.0 * N_H2
    y = AH2 * tau_H2
    ry = np.exp(-y) / (1.0 + y)
    rc = np.exp(-1.6e-17 * N_C)
    theta_c = rc * ry
    return theta_h2, theta_co, theta_c


def _co_shielding_one_side(
    mesh,
    *,
    axis_name: str,
    axis_index: int,
    visser: VisserShielding,
    nCO_cgs: np.ndarray,
    nH2_cgs: np.ndarray,
    b_CO_kms: float,
    b_CO_grid: Optional[np.ndarray],
    side: str,
) -> np.ndarray:
    """Evaluate Visser CO shielding along one 1-D boundary side."""
    N_H2 = column_to_outer_boundary_1d(
        mesh, nH2_cgs, axis_name=axis_name, axis_index=axis_index, outer=side
    )
    N_CO = column_to_outer_boundary_1d(
        mesh, nCO_cgs, axis_name=axis_name, axis_index=axis_index, outer=side
    )

    if b_CO_grid is not None:
        N_CO_b2 = column_to_outer_boundary_1d(
            mesh,
            nCO_cgs * b_CO_grid * b_CO_grid,
            axis_name=axis_name,
            axis_index=axis_index,
            outer=side,
        )
        b_eff = _effective_b_kms(N_CO, N_CO_b2, b_CO_kms)
        return visser.theta_interpolated_b("co", N_CO, N_H2, b_eff)
    return visser.theta("co", N_CO, N_H2, b_kms=float(b_CO_kms))


def compute_pdr_shielding_1d(
    mesh,
    nH: np.ndarray,
    chi: np.ndarray,
    *,
    visser: Optional[VisserShielding] = None,
    nCO: Optional[np.ndarray] = None,
    nC: np.ndarray,
    nH2: np.ndarray,
    b_H2_kms: Optional[float] = None,
    b_CO_kms: Optional[float] = None,
    b_H2_kms_grid: Optional[np.ndarray] = None,
    b_CO_kms_grid: Optional[np.ndarray] = None,
    outer: str = "max",
):
    """Compute 1-D PDR shielding factors (H2, CO, C) and the effective UV field.

    Reduced-geometry counterpart of
    :func:`~diskbridge.chemistry.shielding.healpix_columns.compute_pdr_shielding_healpix`
    for effectively 1-D meshes. Columns are integrated along the effective
    radial axis to the outer boundary, then per-species self-shielding factors
    are evaluated: H2 from Draine & Bertoldi, CO from the Visser tables (when
    ``visser`` is supplied), and C from atomic-carbon continuum plus H2 line
    overlap.

    Parameters
    ----------
    mesh : Mesh
        DiskBridge mesh that is effectively 1-D.
    nH : ndarray
        Total hydrogen number density [cm^-3].
    chi : ndarray
        Dust-attenuated UV field (Draine units).
    visser : VisserShielding, optional
        Preloaded Visser CO shielding table. When omitted, CO shielding is unity
        and ``nCO`` is not required.
    nCO : ndarray, optional
        CO number density [cm^-3]; required when ``visser`` is given.
    nC : ndarray
        Atomic carbon number density [cm^-3].
    nH2 : ndarray
        H2 number density [cm^-3].
    b_H2_kms, b_CO_kms : float, optional
        Representative Doppler parameters [km/s] for H2 and CO shielding.
    b_H2_kms_grid, b_CO_kms_grid : ndarray, optional
        Per-cell Doppler parameters [km/s]; when given, a column-weighted
        effective ``b`` is used in place of the scalar value.
    outer : str, optional
        Direction of the outward column integration along the effective axis.

    Returns
    -------
    theta_h2, theta_co, theta_c : ndarray
        Per-cell H2, CO, and C shielding factors in [0, 1].
    theta_pdr : ndarray
        Combined factor ``theta_h2 * theta_co``.
    chi_eff_pdr : ndarray
        Effective UV field ``chi * theta_pdr``.

    References
    ----------
    Draine & Bertoldi 1996, ApJ 468, 269; Visser et al. 2009, A&A 503, 323;
    see the shielding guide.
    """
    nH_cgs = _as_f64("nH", nH)
    chi_arr = _as_f64("chi", chi)

    nH2_cgs = _as_f64("nH2", nH2)
    nC_cgs = _as_f64("nC", nC)

    if visser is not None and nCO is None:
        raise ValueError("compute_pdr_shielding_1d requires nCO when visser is provided")
    nCO_cgs = None if nCO is None else _as_f64("nCO", nCO)
    b_H2_grid = None if b_H2_kms_grid is None else _as_f64("b_H2_kms_grid", b_H2_kms_grid)
    b_CO_grid = None if b_CO_kms_grid is None else _as_f64("b_CO_kms_grid", b_CO_kms_grid)

    if nH2_cgs.shape != nH_cgs.shape or nC_cgs.shape != nH_cgs.shape:
        raise ValueError("nC and nH2 must match nH shape")
    if nCO_cgs is not None and nCO_cgs.shape != nH_cgs.shape:
        raise ValueError("nCO must match nH shape")
    if b_H2_grid is not None and b_H2_grid.shape != nH_cgs.shape:
        raise ValueError("b_H2_kms_grid must match nH shape")
    if b_CO_grid is not None and b_CO_grid.shape != nH_cgs.shape:
        raise ValueError("b_CO_kms_grid must match nH shape")

    shape = tuple(nH_cgs.shape)
    axis_name, axis_index = effective_1d_axis(mesh, shape)

    if b_H2_kms is None:
        raise ValueError("b_H2_kms is required for H2 self-shielding")
    if visser is not None and b_CO_kms is None:
        raise ValueError("b_CO_kms is required for scalar CO shielding" if b_CO_grid is None else "b_CO_kms is required when b_CO_kms_grid is supplied")

    sides = ("min", "max") if outer == "both" else (outer,)
    acc_h2 = np.zeros_like(nH_cgs, dtype=np.float64)
    acc_co = np.zeros_like(nH_cgs, dtype=np.float64)
    acc_c = np.zeros_like(nH_cgs, dtype=np.float64)
    for side in sides:
        th2_s, tco_s, tc_s = _pdr_shielding_one_side(
            mesh,
            axis_name=axis_name,
            axis_index=axis_index,
            nH2_cgs=nH2_cgs,
            nC_cgs=nC_cgs,
            nCO_cgs=nCO_cgs,
            visser=visser,
            b_H2_kms=float(b_H2_kms),
            b_CO_kms=(None if b_CO_kms is None else float(b_CO_kms)),
            b_H2_grid=b_H2_grid,
            b_CO_grid=b_CO_grid,
            side=side,
        )
        acc_h2 += th2_s
        acc_co += tco_s
        acc_c += tc_s

    inv_n = 1.0 / len(sides)
    theta_h2 = acc_h2 * inv_n
    theta_co = acc_co * inv_n
    theta_c = acc_c * inv_n
    theta_pdr = theta_h2 * theta_co
    chi_eff_pdr = chi_arr * theta_pdr
    return theta_h2, theta_co, theta_c, theta_pdr, chi_eff_pdr


def compute_co_shielding_1d(
    mesh,
    nH: np.ndarray,
    chi: np.ndarray,
    *,
    visser: VisserShielding,
    nCO: np.ndarray,
    nH2: np.ndarray,
    b_CO_kms: float,
    b_CO_kms_grid: Optional[np.ndarray] = None,
    outer: str = "max",
):
    """Compute 1-D CO self-shielding factors and the effective UV field.

    Reduced-geometry counterpart of
    :func:`~diskbridge.chemistry.shielding.healpix_columns.compute_co_shielding_healpix`
    for effectively 1-D meshes. N(CO) and N(H2) are integrated along the
    effective radial axis to the outer boundary, and the Visser table is
    evaluated for the CO shielding factor.

    Parameters
    ----------
    mesh : Mesh
        DiskBridge mesh that is effectively 1-D.
    nH : ndarray
        Total hydrogen number density [cm^-3].
    chi : ndarray
        Dust-attenuated UV field (Draine units).
    visser : VisserShielding
        Preloaded Visser CO shielding table.
    nCO : ndarray
        CO number density [cm^-3].
    nH2 : ndarray
        H2 number density [cm^-3].
    b_CO_kms : float
        Representative Doppler parameter [km/s] for CO shielding.
    b_CO_kms_grid : ndarray, optional
        Per-cell Doppler parameter [km/s]; when given, a column-weighted
        effective ``b`` is used in place of the scalar value.
    outer : str, optional
        Direction of the outward column integration along the effective axis.

    Returns
    -------
    theta_co : ndarray
        Per-cell CO shielding factor in [0, 1] (1.0 = unshielded).
    chi_eff : ndarray
        Effective UV field ``chi * theta_co``.

    References
    ----------
    Visser et al. 2009, A&A 503, 323; see the shielding guide.
    """
    nH_cgs = _as_f64("nH", nH)
    chi_arr = _as_f64("chi", chi)
    nH2_cgs = _as_f64("nH2", nH2)
    nCO_cgs = _as_f64("nCO", nCO)
    b_CO_grid = None if b_CO_kms_grid is None else _as_f64("b_CO_kms_grid", b_CO_kms_grid)

    if nH2_cgs.shape != nH_cgs.shape or nCO_cgs.shape != nH_cgs.shape or chi_arr.shape != nH_cgs.shape:
        raise ValueError("nH, chi, nH2, and nCO must have the same shape")
    if b_CO_grid is not None and b_CO_grid.shape != nH_cgs.shape:
        raise ValueError("b_CO_kms_grid must match nH shape")

    shape = tuple(nH_cgs.shape)
    axis_name, axis_index = effective_1d_axis(mesh, shape)

    sides = ("min", "max") if outer == "both" else (outer,)
    acc_co = np.zeros_like(nH_cgs, dtype=np.float64)
    for side in sides:
        acc_co += _co_shielding_one_side(
            mesh,
            axis_name=axis_name,
            axis_index=axis_index,
            visser=visser,
            nCO_cgs=nCO_cgs,
            nH2_cgs=nH2_cgs,
            b_CO_kms=float(b_CO_kms),
            b_CO_grid=b_CO_grid,
            side=side,
        )
    theta_co = acc_co / len(sides)
    chi_eff = chi_arr * theta_co
    return theta_co, chi_eff
