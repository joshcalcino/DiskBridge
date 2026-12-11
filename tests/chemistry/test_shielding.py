"""Tests for angular UV direction weights, W_rays caching, and PDR shielding.

Protects:
- Planck UV band luminosity limits
- scalar extinction matching per-bin UV optical depth columns
- isotropic and zero-source UV weight limits, chunking, and candidate-mask selection
- opt-in scalar closure diagnostics and end-to-end maybe_ensure_W_rays assembly
- exact starward stellar shielding correction and extra-ray-field chunk reducers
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
from diskbridge.chemistry.shielding.healpix_columns import (
    compute_column_rays_healpix,
    compute_pdr_shielding_healpix,
)
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.model.stellar import planck_band_luminosity
from diskbridge.raytracing import (
    CartesianHealpixRayTracer,
    SphericalHealpixRayTracer,
    integrate_starward_rays_multi,
)


def _make_uniform_cartesian_mesh(ncells: int = 4, L_cm: float = 1e17) -> Mesh:
    edges_q = Quantity(np.linspace(-L_cm, L_cm, ncells + 1), "cm")
    return Mesh.cartesian(x=Axis(edges=edges_q), y=Axis(edges=edges_q), z=Axis(edges=edges_q))


def _make_small_spherical_mesh() -> Mesh:
    return Mesh.spherical(
        r=Axis(edges=Quantity(np.linspace(1.0, 5.0, 5), "cm")),
        theta=Axis(edges=Quantity(np.linspace(0.3, np.pi - 0.3, 5), "rad")),
        phi=Axis(edges=Quantity(np.linspace(0.0, 2.0 * np.pi, 5), "rad")),
    )


def _star_weight_metadata_for_target(shape, target_idx, *, nside, w_star):
    """Build compact origin-star metadata in candidate C-order for one cell."""
    npix = 12 * int(nside) ** 2
    target_flat = np.ravel_multi_index(target_idx, shape)
    k_star = np.zeros(int(np.prod(shape)), dtype=np.intp)
    w = np.zeros(int(np.prod(shape)), dtype=np.float64)
    valid = np.zeros(int(np.prod(shape)), dtype=bool)
    k = hp.vec2pix(int(nside), 0.0, 1.0, 0.0)
    k_star[target_flat] = k
    w[target_flat] = float(w_star)
    valid[target_flat] = float(w_star) > 0.0
    return {
        "k_star": k_star,
        "w_star": w,
        "valid_star": valid,
        "shape": shape,
        "nside": int(nside),
        "npix": npix,
        "star_inner_radius_cm": 0.0,
    }


def _one_pixel_weight_for_target(shape, target_idx, *, nside):
    """Return W_rays with the target cell fully weighted toward the origin."""
    npix = 12 * int(nside) ** 2
    target_flat = np.ravel_multi_index(target_idx, shape)
    W = np.full((int(np.prod(shape)), npix), 1.0 / npix, dtype=np.float64)
    W[target_flat, :] = 0.0
    W[target_flat, hp.vec2pix(int(nside), 0.0, 1.0, 0.0)] = 1.0
    return W


def _star_shielding_test_fields(*, nside):
    """Create a case where the boundary pixel is shielded but starward LoS is clear."""
    shape = (3, 3, 3)
    target = (1, 0, 1)
    mesh = _make_uniform_cartesian_mesh(ncells=3, L_cm=3.0)
    nH = np.ones(shape, dtype=np.float64)
    chi = np.ones(shape, dtype=np.float64)
    nH2 = np.zeros(shape, dtype=np.float64)
    nH2[:, 2, :] = 1.0e30
    nC = np.zeros(shape, dtype=np.float64)
    W = _one_pixel_weight_for_target(shape, target, nside=nside)
    metadata = _star_weight_metadata_for_target(shape, target, nside=nside, w_star=1.0)
    return mesh, shape, target, nH, chi, nH2, nC, W, metadata


# ---- planck_band_luminosity ------------------------------------------------


@pytest.mark.parametrize(
    ("radius_cm", "temp_K", "check"),
    [
        (7e10, 6000.0, lambda L: L > 0.0),
        (7e10, 10.0, lambda L: L < 1e-10),
        (0.0, 6000.0, lambda L: L == 0.0),
        (7e10, 0.0, lambda L: L == 0.0),
    ],
    ids=("hot-star", "cold-star", "zero-radius", "zero-temp"),
)
def test_planck_band_luminosity_limits(radius_cm, temp_K, check):
    L = planck_band_luminosity(radius_cm, temp_K, 91.2e-7, 111.8e-7)
    assert check(L)


# ---- compute_uv_direction_weights_healpix ----------------------------------


@pytest.mark.parametrize(
    "mesh",
    [_make_uniform_cartesian_mesh(ncells=3, L_cm=3.0), _make_small_spherical_mesh()],
    ids=("cartesian", "spherical"),
)
def test_scalar_extinction_matches_per_bin_columns(mesh):
    """The lower-memory scalar integral must preserve the per-bin tau formula."""
    shape = mesh.shape
    index = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    dust_rho_bins = [1.0e-3 * (1.0 + index), 5.0e-4 * (2.0 + index[::-1])]
    kext_uv = np.array([0.7, 1.3], dtype=np.float64)

    W, candidate_idx, directions, centers, debug = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=np.full(shape, 2.0, dtype=np.float64),
        nside=1,
        dust_rho_bins=dust_rho_bins,
        kext_uv=kext_uv,
        chi_ext0=0.8,
        star_uv_luminosity_erg_s=1.0,
        star_uv_reference_energy_density=1.0,
        keep_debug_arrays=True,
        chunk_size=max(1, np.prod(shape) // 3),
    )

    ref_idx, ref_dirs, columns = compute_column_rays_healpix(
        mesh,
        {"dust_0": dust_rho_bins[0], "dust_1": dust_rho_bins[1]},
        nside=1,
        candidate_mask=np.ones(shape, dtype=bool),
    )
    tau_reference = kext_uv[0] * columns["dust_0"] + kext_uv[1] * columns["dust_1"]
    np.testing.assert_array_equal(candidate_idx, ref_idx)
    np.testing.assert_allclose(directions, ref_dirs, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(debug["tau_ext_rays"], tau_reference, rtol=2.0e-14, atol=2.0e-14)

    tracer = (
        CartesianHealpixRayTracer(mesh, nside=1)
        if mesh.coord_system == "cartesian"
        else SphericalHealpixRayTracer(mesh, nside=1)
    )
    star_columns = integrate_starward_rays_multi(
        tracer,
        centers,
        np.stack(dust_rho_bins, axis=0),
        candidate_idx=(candidate_idx if mesh.coord_system == "spherical" else None),
    )
    np.testing.assert_allclose(
        debug["tau_star"], star_columns @ kext_uv, rtol=2.0e-14, atol=2.0e-14
    )

    contribution_sum = debug["uv_total_contrib"].sum(axis=1, keepdims=True)
    expected = np.divide(
        debug["uv_total_contrib"],
        contribution_sum,
        out=np.full_like(W, 1.0 / W.shape[1]),
        where=contribution_sum > 0.0,
    )
    np.testing.assert_allclose(W, expected, rtol=0.0, atol=2.0e-14)


def test_weights_uniform_when_isotropic_dominates():
    """With zero external and stellar UV, weights equal 1/npix with no closure diagnostics."""
    mesh = _make_uniform_cartesian_mesh(ncells=4)
    shape = mesh.shape

    W, _, _, _, debug = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=np.full(shape, 10.0, dtype=np.float64),
        nside=1,
        dust_rho_bins=[np.full(shape, 1e-25, dtype=np.float64)],
        kext_uv=np.array([100.0]),
        chi_ext0=0.0,
        star_uv_luminosity_erg_s=0.0,
    )

    np.testing.assert_allclose(W, 1.0 / 12.0, atol=1e-10)
    assert "closure_diagnostics" not in debug


def test_closure_diagnostics_are_opt_in_scalar_fields():
    """Closure diagnostics are scalar per-cell fields when explicitly requested."""
    mesh = _make_uniform_cartesian_mesh(ncells=3)
    shape = mesh.shape

    _, _, _, _, debug = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=np.full(shape, 2.0, dtype=np.float64),
        nside=1,
        dust_rho_bins=[np.full(shape, 1e-25, dtype=np.float64)],
        kext_uv=np.array([100.0]),
        chi_ext0=0.5,
        star_uv_luminosity_erg_s=0.0,
        keep_closure_diagnostics=True,
        chunk_size=4,
    )

    closure = debug["closure_diagnostics"]
    assert closure["shape"] == shape
    assert closure["npix"] == 12
    assert "uv_ext_contrib" not in closure["fields"]
    assert closure["fields"]["chi_radmc"].shape == (int(np.prod(shape)),)
    assert closure["fields"]["direct_excess"].shape == (int(np.prod(shape)),)
    assert closure["summary"]["max_direct_excess"] >= 0.0


def test_zero_source_weight_rows_are_uniform():
    """Every candidate row must be initialized when all UV sources vanish."""
    mesh = _make_uniform_cartesian_mesh(ncells=3, L_cm=3.0)
    shape = mesh.shape
    dust = 1.0e-2 * (1.0 + np.arange(np.prod(shape), dtype=np.float64).reshape(shape))

    W_zero, *_ = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=np.zeros(shape, dtype=np.float64),
        nside=1,
        dust_rho_bins=[dust],
        kext_uv=np.array([1.0]),
        chi_ext0=0.0,
        star_uv_luminosity_erg_s=0.0,
        chunk_size=4,
    )
    np.testing.assert_allclose(W_zero, 1.0 / 12.0, rtol=0.0, atol=0.0)


def test_maybe_ensure_w_rays_combines_external_stellar_and_residual_uv(monkeypatch, tmp_path):
    """End-to-end W_rays builder combines external, stellar, and residual UV."""
    mesh = _make_small_spherical_mesh()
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
    monkeypatch.setattr(
        w_rays_cache_module, "prepare_dust_density_fields", lambda model: [dust]
    )
    _, _, reference = w_rays_cache_module._resolve_uv_product_metadata("chi")
    source_strength = 4.0 * np.pi * C_LIGHT * reference
    monkeypatch.setattr(
        w_rays_cache_module,
        "compute_star_uv_source_strength",
        lambda *args, **kwargs: source_strength,
    )

    rad = SimpleNamespace(
        model=SimpleNamespace(mesh=mesh),
        inputs_dir=tmp_path,
        ensure_chi=lambda: Quantity(chi, "dimensionless"),
    )
    weights = w_rays_cache_module.maybe_ensure_W_rays(rad, nside=1, uv_product="chi")
    cached = w_rays_cache_module.maybe_ensure_W_rays(rad, nside=1, uv_product="chi")
    assert cached is weights

    stellar = rad.W_rays_stellar_metadata
    assert np.all(stellar["valid_star"])
    assert np.all(stellar["w_star"] > 0.0)

    closure = rad.W_rays_closure_diagnostics["fields"]
    assert np.all(closure["chi_iso"] > 0.0)
    np.testing.assert_allclose(stellar["w_star"], closure["chi_star_dir_att"] / chi.ravel())

    _, _, columns = compute_column_rays_healpix(
        mesh, {"dust": dust}, nside=1, candidate_mask=np.ones(shape, dtype=bool)
    )
    external_contribution = params.external_uv_chi * np.exp(-columns["dust"])
    expected = external_contribution + closure["chi_iso"][:, None]
    expected[np.arange(chi.size), stellar["k_star"]] += 12.0 * closure["chi_star_dir_att"]
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weights, expected, rtol=0.0, atol=1.0e-14)
    external_only = external_contribution / external_contribution.sum(axis=1, keepdims=True)
    assert np.max(np.abs(weights - external_only)) > 1.0e-3


def test_chunked_weights_match_single_chunk():
    """Chunking should preserve the UV-weight calculation."""
    mesh = _make_uniform_cartesian_mesh(ncells=4)
    shape = mesh.shape

    rng = np.random.default_rng(1234)
    chi_radmc = 1.0 + rng.random(shape)
    dust_rho_bins = [
        np.full(shape, 1e-23, dtype=np.float64),
        np.full(shape, 3e-24, dtype=np.float64),
    ]
    kext_uv = np.array([100.0, 300.0])

    W_full, _, _, _, debug_full = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=chi_radmc,
        nside=1,
        dust_rho_bins=dust_rho_bins,
        kext_uv=kext_uv,
        chi_ext0=0.7,
        star_uv_luminosity_erg_s=0.0,
        chunk_size=int(np.prod(shape)),
    )
    W_chunked, _, _, _, debug_chunked = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=chi_radmc,
        nside=1,
        dust_rho_bins=dust_rho_bins,
        kext_uv=kext_uv,
        chi_ext0=0.7,
        star_uv_luminosity_erg_s=0.0,
        chunk_size=5,
    )

    np.testing.assert_allclose(W_chunked, W_full, rtol=0.0, atol=1e-12)
    assert debug_full["keep_debug_arrays"] is False
    assert debug_chunked["keep_debug_arrays"] is False
    assert "tau_ext_rays" not in debug_chunked


def test_selected_weight_cells_match_all_cell_build():
    """A candidate mask must select unchanged rows in argwhere order."""
    mesh = _make_uniform_cartesian_mesh(ncells=3)
    shape = mesh.shape
    rng = np.random.default_rng(8732)
    chi_radmc = 1.0 + rng.random(shape)
    dust_rho_bins = [
        np.full(shape, 2.0e-23, dtype=np.float64),
        np.full(shape, 7.0e-24, dtype=np.float64),
    ]
    kext_uv = np.array([120.0, 280.0], dtype=np.float64)

    W_all, idx_all, dirs_all, centers_all, _ = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=chi_radmc,
        nside=1,
        dust_rho_bins=dust_rho_bins,
        kext_uv=kext_uv,
        chi_ext0=0.8,
        star_uv_luminosity_erg_s=0.0,
        chunk_size=5,
    )
    selected_cells = np.array([[0, 1, 2], [2, 0, 1]], dtype=np.int64)
    candidate_mask = np.zeros(shape, dtype=bool)
    candidate_mask[tuple(selected_cells.T)] = True
    W_selected, idx_selected, dirs_selected, centers_selected, _ = (
        compute_uv_direction_weights_healpix(
            mesh,
            chi_radmc=chi_radmc,
            nside=1,
            candidate_mask=candidate_mask,
            dust_rho_bins=dust_rho_bins,
            kext_uv=kext_uv,
            chi_ext0=0.8,
            star_uv_luminosity_erg_s=0.0,
            chunk_size=1,
        )
    )

    expected_rows = np.array(
        [np.flatnonzero(np.all(idx_all == cell, axis=1))[0] for cell in selected_cells]
    )
    np.testing.assert_array_equal(idx_selected, selected_cells)
    np.testing.assert_allclose(dirs_selected, dirs_all, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(W_selected, W_all[expected_rows], rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(centers_selected, centers_all[expected_rows], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(W_selected.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-12)


@pytest.mark.parametrize(
    ("extra_kwargs", "match"),
    [
        (
            {
                "candidate_mask": np.ones((2, 2), dtype=bool),
                "dust_rho_bins": [np.ones((2, 2, 2), dtype=np.float64)],
                "kext_uv": np.array([100.0]),
            },
            "candidate_mask must match chi_radmc shape",
        ),
        (
            {"dust_rho_bins": [], "kext_uv": np.array([100.0])},
            "dust_rho_bins",
        ),
        (
            {"dust_rho_bins": [np.ones((2, 2, 2), dtype=np.float64)], "kext_uv": np.array([])},
            "kext_uv",
        ),
        (
            {
                "dust_rho_bins": [np.ones((2, 2, 2)), np.ones((2, 2, 2))],
                "kext_uv": np.array([100.0]),
            },
            "one opacity per dust density bin",
        ),
    ],
    ids=("bad-mask-shape", "empty-dust-bins", "empty-kext", "bin-opacity-mismatch"),
)
def test_weights_reject_invalid_inputs(extra_kwargs, match):
    mesh = _make_uniform_cartesian_mesh(ncells=2)
    with pytest.raises(ValueError, match=match):
        compute_uv_direction_weights_healpix(
            mesh,
            chi_radmc=np.ones((2, 2, 2), dtype=np.float64),
            nside=1,
            chi_ext0=1.0,
            star_uv_luminosity_erg_s=0.0,
            **extra_kwargs,
        )


def test_chunked_pdr_shielding_matches_single_chunk():
    """Chunking PDR shielding should preserve the shielding result."""
    mesh = _make_uniform_cartesian_mesh(ncells=4)
    shape = mesh.shape
    n_candidates = int(np.prod(shape))

    rng = np.random.default_rng(5678)
    nH = np.full(shape, 1e2, dtype=np.float64)
    chi = 0.1 + rng.random(shape)
    nH2 = np.full(shape, 25.0, dtype=np.float64)
    nC = np.full(shape, 1e-2, dtype=np.float64)
    W = rng.random((n_candidates, 12))
    W /= W.sum(axis=1, keepdims=True)

    full = compute_pdr_shielding_healpix(
        mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=1, W_rays=W, chunk_size=n_candidates
    )
    chunked = compute_pdr_shielding_healpix(
        mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=1, W_rays=W, chunk_size=5
    )

    for chunked_arr, full_arr in zip(chunked, full):
        np.testing.assert_allclose(chunked_arr, full_arr, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("nside", [1, 2, 4])
def test_starward_stellar_shielding_uses_exact_column_across_nside(nside):
    """Star-only weights must use the clear starward column rather than behind-star gas."""
    mesh, _shape, target, nH, chi, nH2, nC, W, metadata = _star_shielding_test_fields(
        nside=nside
    )
    if nside == 1:
        uncorrected = compute_pdr_shielding_healpix(
            mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=nside, W_rays=W
        )[0]
        assert uncorrected[target] < 1.0e-6

    corrected = compute_pdr_shielding_healpix(
        mesh,
        nH,
        chi,
        visser=None,
        nC=nC,
        nH2=nH2,
        nside=nside,
        W_rays=W,
        stellar_metadata=metadata,
    )[0]
    assert corrected[target] > 0.99


def test_stellar_shielding_correction_only_replaces_stellar_fraction():
    """Diffuse light in the star HEALPix pixel must keep its boundary shielding."""
    mesh, shape, target, nH, chi, nH2, nC, W, _ = _star_shielding_test_fields(nside=1)
    metadata = _star_weight_metadata_for_target(shape, target, nside=1, w_star=0.25)

    uncorrected = compute_pdr_shielding_healpix(
        mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=1, W_rays=W
    )[0]
    corrected = compute_pdr_shielding_healpix(
        mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=1, W_rays=W, stellar_metadata=metadata
    )[0]

    assert corrected[target] > uncorrected[target]
    assert 0.20 < corrected[target] < 0.50


def test_source_cell_has_no_undefined_stellar_weight():
    """The origin cell should not receive a point-source direction or singular weight."""
    mesh = _make_uniform_cartesian_mesh(ncells=3, L_cm=3.0)
    shape = (3, 3, 3)

    W, _candidate_idx, _dirs, _centers, debug = compute_uv_direction_weights_healpix(
        mesh,
        chi_radmc=np.ones(shape, dtype=np.float64),
        nside=1,
        dust_rho_bins=[np.full(shape, 1.0e-30, dtype=np.float64)],
        kext_uv=np.array([1.0]),
        chi_ext0=0.0,
        star_uv_luminosity_erg_s=1.0,
    )

    origin_flat = np.ravel_multi_index((1, 1, 1), shape)
    stellar = debug["stellar"]
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1.0e-12)
    assert not bool(stellar["valid_star"][origin_flat])
    assert stellar["w_star"][origin_flat] == 0.0


def test_pdr_extra_ray_field_reducer_reuses_shielding_traversal():
    """Extra directional fields are consumed by chunk without changing shielding."""
    mesh = _make_uniform_cartesian_mesh(ncells=2, L_cm=2.0)
    shape = (2, 2, 2)
    nH = np.full(shape, 100.0)
    chi = np.ones(shape)
    nH2 = np.full(shape, 30.0)
    nC = np.full(shape, 1.0e-2)
    extra = np.full(shape, 3.0)
    baseline = compute_pdr_shielding_healpix(
        mesh, nH, chi, visser=None, nC=nC, nH2=nH2, nside=1, chunk_size=3
    )
    seen = []

    def reduce_chunk(candidate_idx, directions, columns):
        assert candidate_idx.shape[1] == 3
        assert directions.shape == (12, 3)
        seen.append(np.asarray(columns["test_extra"]).copy())

    fused = compute_pdr_shielding_healpix(
        mesh,
        nH,
        chi,
        visser=None,
        nC=nC,
        nH2=nH2,
        nside=1,
        chunk_size=3,
        extra_ray_fields={"test_extra": extra},
        ray_chunk_reducer=reduce_chunk,
    )

    assert len(seen) == 3
    assert sum(chunk.shape[0] for chunk in seen) == np.prod(shape)
    assert all(chunk.shape[1] == 12 for chunk in seen)
    assert all(np.all(chunk >= 0.0) for chunk in seen)
    for expected, actual in zip(baseline, fused):
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
