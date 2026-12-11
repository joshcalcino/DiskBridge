"""Mesh-based HEALPix ray-tracing geometry helpers."""

from __future__ import annotations

from typing import Tuple

import healpy as hp
import numpy as np

from diskbridge._logging import logger


def _as_f64(name: str, x) -> np.ndarray:
    """Coerce ``x`` to a contiguous float64 array, rejecting unit-carrying inputs.

    This is the canonical strict coercion used by ray-tracing and shielding
    code that feeds Numba kernels. It refuses Pint quantities
    (``magnitude``/``units`` attributes) and object-dtype arrays so unitless,
    contiguous float64 inputs are guaranteed at kernel boundaries.
    """
    if hasattr(x, "magnitude") and hasattr(x, "units"):
        raise TypeError(f"{name} must be a float64 numpy array (no unit-carrying objects).")
    a = np.asarray(x, dtype=np.float64)
    if a.dtype == object:
        raise TypeError(f"{name} must be float64; got dtype=object")
    return np.ascontiguousarray(a, dtype=np.float64)


class SphericalHealpixRayTracer:
    """Ray-tracing geometry helper on a spherical ``(r, theta, phi)`` mesh.

    Parameters
    ----------
    mesh : diskbridge.model.mesh.Mesh
        Mesh from a DiskBridge Model instance (``coord_system == 'spherical'``).
    nside : int
        HEALPix Nside (``npix = 12 * nside**2``).
    """

    def __init__(self, mesh, nside: int) -> None:
        self.mesh = mesh
        self.nside = int(nside)

        self.r_edges = mesh.edges_f64("r", "cm")
        self.theta_edges = mesh.edges_f64("theta", "rad")
        self.phi_edges = mesh.edges_f64("phi", "rad")

        self.r_centers = mesh.centers_f64("r", "cm")
        self.theta_centers = mesh.centers_f64("theta", "rad")
        self.phi_centers = mesh.centers_f64("phi", "rad")

        npix = hp.nside2npix(self.nside)
        dirs = hp.pix2vec(self.nside, np.arange(npix))
        self.dirs = np.vstack(dirs).T  # shape (npix, 3)

        self.nr = self.r_centers.size
        self.nt = self.theta_centers.size
        self.np = self.phi_centers.size

        logger.info(
            "Initialized SphericalHealpixRayTracer: "
            "nr=%d, ntheta=%d, nphi=%d, nside=%d, npix=%d",
            self.nr,
            self.nt,
            self.np,
            self.nside,
            npix,
        )

    def cell_center_xyz(self, ir: int, it: int, ip: int) -> Tuple[float, float, float]:
        """Return Cartesian ``(x, y, z)`` position of one cell center in cm."""
        r = self.r_centers[ir]
        th = self.theta_centers[it]
        ph = self.phi_centers[ip]

        st = np.sin(th)
        x = r * st * np.cos(ph)
        y = r * st * np.sin(ph)
        z = r * np.cos(th)
        return float(x), float(y), float(z)

    def cell_centers_xyz(self, candidate_idx: np.ndarray) -> np.ndarray:
        """Return Cartesian ``(N, 3)`` cell centers in cm for an ``(N, 3)`` index array.

        Parameters
        ----------
        candidate_idx : ndarray of int, shape (N, 3)
            Spherical cell indices ``(ir, it, ip)``.

        Returns
        -------
        centers : ndarray of float64, shape (N, 3)
            Cartesian coordinates ``(x, y, z)`` in cm.
        """
        idx = np.asarray(candidate_idx, dtype=np.intp)
        if idx.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        r = self.r_centers[idx[:, 0]]
        th = self.theta_centers[idx[:, 1]]
        ph = self.phi_centers[idx[:, 2]]
        st = np.sin(th)
        out = np.empty((idx.shape[0], 3), dtype=np.float64)
        out[:, 0] = r * st * np.cos(ph)
        out[:, 1] = r * st * np.sin(ph)
        out[:, 2] = r * np.cos(th)
        return out


class CartesianHealpixRayTracer:
    """Ray-tracing geometry helper on a Cartesian ``(x, y, z)`` mesh.

    Parameters
    ----------
    mesh : diskbridge.model.mesh.Mesh
        DiskBridge Mesh instance with ``coord_system == 'cartesian'`` and axes
        ``'x'``, ``'y'``, ``'z'``.
    nside : int, optional
        HEALPix Nside (``npix = 12 * nside**2``). Default 4.
    """

    def __init__(self, mesh, nside: int = 4) -> None:
        if mesh.coord_system != "cartesian":
            raise ValueError(
                f"CartesianHealpixRayTracer requires cartesian mesh, "
                f"got {mesh.coord_system!r}"
            )

        self.mesh = mesh
        self.nside = int(nside)

        self.x_edges = mesh.edges_f64("x", "cm")
        self.y_edges = mesh.edges_f64("y", "cm")
        self.z_edges = mesh.edges_f64("z", "cm")

        self.x_centers = mesh.centers_f64("x", "cm")
        self.y_centers = mesh.centers_f64("y", "cm")
        self.z_centers = mesh.centers_f64("z", "cm")

        npix = hp.nside2npix(self.nside)
        dirs = hp.pix2vec(self.nside, np.arange(npix))
        self.dirs = np.vstack(dirs).T  # shape (npix, 3)

        self.nx = self.x_centers.size
        self.ny = self.y_centers.size
        self.nz = self.z_centers.size

        logger.info(
            "Initialized CartesianHealpixRayTracer: "
            "nx=%d, ny=%d, nz=%d, nside=%d, npix=%d",
            self.nx,
            self.ny,
            self.nz,
            self.nside,
            npix,
        )

    def cell_center_xyz(self, ix: int, iy: int, iz: int) -> Tuple[float, float, float]:
        """Return Cartesian ``(x, y, z)`` position of one cell center in cm."""
        x = self.x_centers[ix]
        y = self.y_centers[iy]
        z = self.z_centers[iz]
        return float(x), float(y), float(z)

    def cell_centers_xyz(self, candidate_idx: np.ndarray) -> np.ndarray:
        """Return Cartesian ``(N, 3)`` cell centers in cm for an ``(N, 3)`` index array.

        Parameters
        ----------
        candidate_idx : ndarray of int, shape (N, 3)
            Cartesian cell indices ``(ix, iy, iz)``.

        Returns
        -------
        centers : ndarray of float64, shape (N, 3)
            Cartesian coordinates ``(x, y, z)`` in cm.
        """
        idx = np.asarray(candidate_idx, dtype=np.intp)
        if idx.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        out = np.empty((idx.shape[0], 3), dtype=np.float64)
        out[:, 0] = self.x_centers[idx[:, 0]]
        out[:, 1] = self.y_centers[idx[:, 1]]
        out[:, 2] = self.z_centers[idx[:, 2]]
        return out


def build_healpix_geometry(
    mesh,
    *,
    nside: int,
    candidate_mask: np.ndarray,
) -> tuple[
    SphericalHealpixRayTracer | CartesianHealpixRayTracer,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build ray tracer, unit HEALPix directions, candidate indices, and centers.

    Parameters
    ----------
    mesh : diskbridge.model.mesh.Mesh
        Spherical or Cartesian mesh.
    nside : int
        HEALPix Nside (``npix = 12 * nside**2``).
    candidate_mask : ndarray of bool
        Mesh-shaped mask selecting cells to trace from.

    Returns
    -------
    tracer : SphericalHealpixRayTracer or CartesianHealpixRayTracer
        Mesh ray tracer.
    dirs : ndarray of float64, shape (npix, 3)
        Contiguous unit HEALPix direction vectors.
    candidate_idx : ndarray of int64, shape (n_candidates, 3)
        Native mesh indices of selected cells.
    cell_centers : ndarray of float64, shape (n_candidates, 3)
        Cartesian cell-center coordinates in cm.
    """
    mask = np.asarray(candidate_mask, dtype=bool)
    if mesh.coord_system == "spherical":
        tracer: SphericalHealpixRayTracer | CartesianHealpixRayTracer = (
            SphericalHealpixRayTracer(mesh, nside=int(nside))
        )
    elif mesh.coord_system == "cartesian":
        tracer = CartesianHealpixRayTracer(mesh, nside=int(nside))
    else:
        raise ValueError(
            "HEALPix geometry requires spherical or cartesian mesh, "
            f"got {mesh.coord_system!r}"
        )

    dirs = _as_f64("dirs", tracer.dirs)
    candidate_idx = np.argwhere(mask).astype(np.int64, copy=False)
    cell_centers = tracer.cell_centers_xyz(candidate_idx)
    return tracer, dirs, candidate_idx, cell_centers
