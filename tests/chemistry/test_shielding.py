"""Tests for angular UV direction weights, W_rays assembly, and PDR shielding.

Protects isotropic and origin-cell UV weight limits, end-to-end `maybe_ensure_W_rays`
assembly, exact starward stellar shielding replacement, Keplerian `gradv` shear
projection, and coherent two-sided 1-D slab shielding.
"""

from __future__ import annotations

from types import SimpleNamespace

import healpy as hp
import numpy as np
import pytest

import diskbridge.chemistry.shielding.w_rays_cache as w_rays_cache_module
from diskbridge._constants import C_LIGHT
from diskbridge._units import Quantity
from diskbridge.chemistry.shielding.angular_uv_weights import (
    compute_uv_direction_weights_healpix,
)
from diskbridge.chemistry.shielding.columns_1d import (
    compute_co_shielding_1d,
    compute_pdr_shielding_1d,
)
from diskbridge.chemistry.shielding.healpix_columns import (
    compute_column_rays_healpix,
    compute_gradv_nh_weighted,
    compute_pdr_shielding_healpix,
)
from diskbridge.chemistry.shielding.visser_shielding import VisserShielding
from diskbridge.model.mesh import Axis, Mesh


def _make_uniform_cartesian_mesh(ncells: int = 3, L_cm: float = 3.0) -> Mesh:
    edges_q = Quantity(np.linspace(-L_cm, L_cm, ncells + 1), "cm")
    return Mesh.cartesian(x=Axis(edges=edges_q), y=Axis(edges=edges_q), z=Axis(edges=edges_q))


def _star_shielding_case(*, nside: int, w_star: float):
    """Build a grid where the boundary ray behind the star is opaque but starward LoS is clear."""
    shape = (3, 3, 3)
    target = (1, 0, 1)
    target_flat = np.ravel_multi_index(target, shape)
    npix = 12 * int(nside) ** 2
    k_star_pix = hp.vec2pix(int(nside), 0.0, 1.0, 0.0)

    mesh = _make_uniform_cartesian_mesh(ncells=3, L_cm=3.0)
    nH = np.ones(shape, dtype=np.float64)
    chi = np.ones(shape, dtype=np.float64)
    nH2 = np.zeros(shape, dtype=np.float64)
    nH2[:, 2, :] = 1.0e30
    nC = np.zeros(shape, dtype=np.float64)

    W = np.full((int(np.prod(shape)), npix), 1.0 / npix, dtype=np.float64)
    W[target_flat, :] = 0.0
    W[target_flat, k_star_pix] = 1.0

    k_star = np.zeros(int(np.prod(shape)), dtype=np.intp)
    w = np.zeros(int(np.prod(shape)), dtype=np.float64)
    valid = np.zeros(int(np.prod(shape)), dtype=bool)
    k_star[target_flat] = k_star_pix
    w[target_flat] = float(w_star)
    valid[target_flat] = float(w_star) > 0.0
    meta = {
        "k_star": k_star,
        "w_star": w,
        "valid_star": valid,
        "shape": shape,
        "nside": int(nside),
        "npix": npix,
        "star_inner_radius_cm": 0.0,
    }
    return mesh, target, nH, chi, nH2, nC, W, meta


def test_uv_weights_uniform_and_origin_cell_limits():
    """Isotropic/zero-source weights equal 1/npix and the origin cell has no singular star weight."""
    mesh = _make_uniform_cartesian_mesh(ncells=3, L_cm=3.0)
    shape = mesh.shape

    for chi_val in (10.0, 0.0):
        W, _, _, _, debug = compute_uv_direction_weights_healpix(
            mesh,
            chi_radmc=np.full(shape, chi_val, dtype=np.float64),
            nside=1,
            dust_rho_bins=[np.full(shape, 1e-25, dtype=np.float64)],
            kext_uv=np.array([100.0]),
            chi_ext0=0.0,
            star_uv_luminosity_erg_s=0.0,
            chunk_size=4,
        )
        np.testing.assert_allclose(W, 1.0 / 12.0, atol=1e-12)
        assert "closure_diagnostics" not in debug

    W_star, _, _, _, debug_star = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=np.ones(shape, dtype=np.float64),
        nside=1,
        dust_rho_bins=[np.full(shape, 1.0e-30, dtype=np.float64)],
        kext_uv=np.array([1.0]),
        chi_ext0=0.0,
        star_uv_luminosity_erg_s=1.0,
    )
    origin_flat = np.ravel_multi_index((1, 1, 1), shape)
    np.testing.assert_allclose(W_star.sum(axis=1), 1.0, atol=1.0e-12)
    assert not bool(debug_star["stellar"]["valid_star"][origin_flat])
    assert debug_star["stellar"]["w_star"][origin_flat] == 0.0


def test_maybe_ensure_w_rays_combines_external_stellar_and_residual_uv(monkeypatch, tmp_path):
    """End-to-end W_rays builder combines external, stellar, and residual UV and caches result."""
    mesh = Mesh.spherical(
        r=Axis(edges=Quantity(np.linspace(1.0, 5.0, 5), "cm")),
        theta=Axis(edges=Quantity(np.linspace(0.3, np.pi - 0.3, 5), "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "rad")),
    )
    shape = mesh.shape
    chi = np.full(shape, 2.0, dtype=np.float64)
    dust = 0.05 * (1.0 + np.arange(np.prod(shape), dtype=np.float64).reshape(shape) / chi.size)
    kext_uv = np.array([1.0])
    params = SimpleNamespace(
        species="dust",
        external_uv=True,
        external_uv_chi=0.7,
        rstar=Quantity(0.1, "cm"),
        uv_min=Quantity(0.0912, "um"),
        uv_max=Quantity(0.24, "um"),
        w_rays_chunk_size=7,
        w_rays_keep_closure_diagnostics=True,
    )
    monkeypatch.setattr(w_rays_cache_module.diskbridge, "params", params)
    monkeypatch.setattr(
        w_rays_cache_module, "resolve_uv_tau_mode", lambda *args, **kwargs: ("dustkappa", kext_uv)
    )
    monkeypatch.setattr(w_rays_cache_module, "prepare_dust_density_fields", lambda model: [dust])
    _, _, reference = w_rays_cache_module._resolve_uv_product_metadata("chi")
    source_strength = 4.0 * np.pi * C_LIGHT * reference
    monkeypatch.setattr(
        w_rays_cache_module, "compute_star_uv_source_strength", lambda *args, **kwargs: source_strength
    )

    rad = SimpleNamespace(
        model=SimpleNamespace(mesh=mesh),
        inputs_dir=tmp_path,
        ensure_chi=lambda: Quantity(chi, "dimensionless"),
    )
    weights = w_rays_cache_module.maybe_ensure_W_rays(rad, nside=1, uv_product="chi")
    assert w_rays_cache_module.maybe_ensure_W_rays(rad, nside=1, uv_product="chi") is weights

    stellar = rad.W_rays_stellar_metadata
    closure = rad.W_rays_closure_diagnostics["fields"]
    assert np.all(stellar["valid_star"]) and np.all(stellar["w_star"] > 0.0)
    assert np.all(closure["chi_iso"] > 0.0)
    np.testing.assert_allclose(stellar["w_star"], closure["chi_star_dir_att"] / chi.ravel())

    _, _, columns = compute_column_rays_healpix(
        mesh, {"dust": dust}, nside=1, candidate_mask=np.ones(shape, dtype=bool)
    )
    ext_contrib = params.external_uv_chi * np.exp(-columns["dust"])
    expected = ext_contrib + closure["chi_iso"][:, None]
    expected[np.arange(chi.size), stellar["k_star"]] += 12.0 * closure["chi_star_dir_att"]
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weights, expected, rtol=0.0, atol=1.0e-14)
    assert np.max(np.abs(weights - ext_contrib / ext_contrib.sum(axis=1, keepdims=True))) > 1.0e-3


def test_starward_stellar_shielding_and_partial_fraction():
    """Starward replacement clears behind-star shielding and preserves diffuse pixel fraction."""
    for nside in (1, 2):
        mesh, target, nH, chi, nH2, nC, W, meta = _star_shielding_case(nside=nside, w_star=1.0)
        if nside == 1:
            uncorrected = compute_pdr_shielding_healpix(
                mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=nside, W_rays=W
            )[0]
            assert uncorrected[target] < 1.0e-6
        corrected = compute_pdr_shielding_healpix(
            mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=nside, W_rays=W, stellar_metadata=meta
        )[0]
        assert corrected[target] > 0.99

    mesh, target, nH, chi, nH2, nC, W, meta = _star_shielding_case(nside=1, w_star=0.25)
    uncorrected = compute_pdr_shielding_healpix(
        mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=1, W_rays=W
    )[0]
    partial = compute_pdr_shielding_healpix(
        mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=1, W_rays=W, stellar_metadata=meta
    )[0]
    assert partial[target] > uncorrected[target]
    assert 0.20 < partial[target] < 0.50


def test_compute_gradv_nh_weighted_includes_azimuthal_projection():
    """Keplerian line-of-sight shear vanishes on radial/azimuthal axes and peaks at 45 deg."""
    dirs = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0]],
        dtype=np.float64,
    )
    NH_rays = np.zeros((1, 3), dtype=np.float64)
    Omega = np.array([1.0e-10])
    eR = np.array([[1.0, 0.0, 0.0]])
    L_cell = np.array([1.0e13])

    g_rad = compute_gradv_nh_weighted(NH_rays[:, :1], dirs[:1], Omega, eR, L_cell, b_kms=0.0, q=1.5, gmin=1.0e-30)
    g_azi = compute_gradv_nh_weighted(NH_rays[:, 1:2], dirs[1:2], Omega, eR, L_cell, b_kms=0.0, q=1.5, gmin=1.0e-30)
    g_45 = compute_gradv_nh_weighted(NH_rays[:, 2:3], dirs[2:3], Omega, eR, L_cell, b_kms=0.0, q=1.5, gmin=1.0e-30)

    assert g_rad[0] == pytest.approx(1.0e-30)
    assert g_azi[0] == pytest.approx(1.0e-30)
    assert g_45[0] == pytest.approx(0.5 * 1.5 * 1.0e-10, rel=1.0e-12)


def test_1d_shielding_both_evaluates_each_side_coherently():
    """outer='both' averages coherent min/max-side shielding rather than mixing columns."""
    mesh = Mesh.cartesian(
        x=Axis(edges=Quantity(np.linspace(0.0, 4.0e19, 5), "cm")),
        y=Axis(edges=Quantity([0.0, 1.0], "cm")),
        z=Axis(edges=Quantity([0.0, 1.0], "cm")),
    )
    shape = mesh.shape
    nH = np.array([1.0e2, 1.0e2, 1.0e5, 1.0e5]).reshape(shape)
    nH2 = 0.5 * nH
    nCO = np.array([1.0e-2, 1.0e-2, 1.0e1, 1.0e1]).reshape(shape)
    nC = np.array([1.0e-1, 1.0e-1, 1.0e-3, 1.0e-3]).reshape(shape)
    chi = np.ones(shape)
    b_H2 = np.array([3.0, 3.0, 0.5, 0.5]).reshape(shape)
    b_CO = np.array([1.0, 1.0, 0.2, 0.2]).reshape(shape)
    visser = VisserShielding(auto_download=False)

    kw = dict(visser=visser, nCO=nCO, nC=nC, nH2=nH2, b_H2_kms=1.0, b_CO_kms=0.3,
              b_H2_kms_grid=b_H2, b_CO_kms_grid=b_CO)
    pdr_min = compute_pdr_shielding_1d(mesh, nH, chi, outer="min", **kw)
    pdr_max = compute_pdr_shielding_1d(mesh, nH, chi, outer="max", **kw)
    pdr_both = compute_pdr_shielding_1d(mesh, nH, chi, outer="both", **kw)
    for k in range(3):
        np.testing.assert_allclose(pdr_both[k], 0.5 * (pdr_min[k] + pdr_max[k]), rtol=1.0e-14)
    np.testing.assert_allclose(pdr_both[3], pdr_both[0] * pdr_both[1], rtol=1.0e-14)

    co_kw = dict(visser=visser, nCO=nCO, nH2=nH2, b_CO_kms=0.3, b_CO_kms_grid=b_CO)
    tco_min, _ = compute_co_shielding_1d(mesh, nH, chi, outer="min", **co_kw)
    tco_max, _ = compute_co_shielding_1d(mesh, nH, chi, outer="max", **co_kw)
    tco_both, _ = compute_co_shielding_1d(mesh, nH, chi, outer="both", **co_kw)
    np.testing.assert_allclose(tco_both, 0.5 * (tco_min + tco_max), rtol=1.0e-14)
