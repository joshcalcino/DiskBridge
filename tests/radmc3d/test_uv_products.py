"""Tests for RADMC-3D UV product normalization and partition contracts.

These tests use analytic spectra, Draine reference integrals, and small
synthetic RADMC workflows to protect deterministic UV-band product behavior.
"""

import numpy as np
import pytest

from diskbridge._units import Quantity, units
from diskbridge.model.core import Model, SubModel
from diskbridge.model.mesh import Axis, Mesh
from diskbridge.radmc3d.model import RadModel
from diskbridge.radmc3d.uv_products import (
    C_CGS,
    H_CGS,
    UV_PRODUCT_EDGES_NM,
    compute_chi_broad,
    compute_uv_products,
    default_isrf_path,
    draine_references_for_product_partitions,
    draine_reference_for_product,
    load_draine_reference,
    _loglinear_interp_strict,
)
from diskbridge.radmc3d.wavelengths import build_mcmono_wavelengths


def _draine_jnu_on_grid(lam_nm: np.ndarray, chi: float = 1.0) -> tuple[Quantity, Quantity]:
    lam_ref_nm, photon_ref = load_draine_reference(default_isrf_path())
    photon_nm = np.interp(lam_nm, lam_ref_nm, photon_ref)
    lam_cm = lam_nm * 1.0e-7
    j_lambda = photon_nm * (H_CGS * C_CGS / lam_cm) / 1.0e-7 / (4.0 * np.pi)
    j_nu = chi * j_lambda * lam_cm**2 / C_CGS
    freq_hz = C_CGS / lam_cm
    return Quantity(freq_hz, "Hz"), Quantity(j_nu[None, :], "erg/(s*cm^2*Hz*sr)")


def test_loglinear_interp_strict_reconstructs_power_law_and_handles_zero_values():
    lam_sample = np.array([90.0, 120.0, 180.0, 240.0])
    lam_quad = np.array([100.0, 150.0, 210.0])
    J_sample = np.vstack([lam_sample**2, 3.0 * lam_sample**2])

    J_quad = _loglinear_interp_strict(lam_sample, J_sample, lam_quad)

    np.testing.assert_allclose(J_quad[0], lam_quad**2, rtol=1.0e-14)
    np.testing.assert_allclose(J_quad[1], 3.0 * lam_quad**2, rtol=1.0e-14)

    J_zero = _loglinear_interp_strict(
        lam_sample,
        np.array([[1.0, 0.0, 2.0, 3.0]]),
        lam_quad,
    )
    assert np.all(np.isfinite(J_zero))
    assert np.all(J_zero >= 0.0)

    with pytest.raises(ValueError, match="negative or non-finite"):
        _loglinear_interp_strict(lam_sample, np.array([[1.0, -1.0, 2.0, 3.0]]), lam_quad)


def test_uv_products_normalize_to_scaled_draine_field():
    lam_ref_nm, _ = load_draine_reference(default_isrf_path())
    lam_nm = np.unique(
        np.concatenate(
            [
                lam_ref_nm[(lam_ref_nm >= 91.2) & (lam_ref_nm <= 206.7)],
                UV_PRODUCT_EDGES_NM,
            ]
        )
    )
    chi0 = 3.7
    freq_hz, jnu = _draine_jnu_on_grid(lam_nm, chi=chi0)

    products = compute_uv_products(freq_hz, jnu, (1, 1, 1), isrf_path=default_isrf_path())

    for name in ["chi_broad", "G_CO_diss", "G_H2_diss", "G_C_ion", "G_CO_pdes"]:
        assert products[name].to("dimensionless").magnitude.item() == pytest.approx(
            chi0,
            rel=2e-3,
        )


def test_pure_draine_uv_products_do_not_alias_band_normalizations():
    lam_ref_nm, photon_ref = load_draine_reference(default_isrf_path())
    lam_nm = np.unique(
        np.concatenate(
            [
                lam_ref_nm[(lam_ref_nm >= 91.2) & (lam_ref_nm <= 206.7)],
                UV_PRODUCT_EDGES_NM,
            ]
        )
    )
    freq_hz, jnu = _draine_jnu_on_grid(lam_nm, chi=1.0)

    products = compute_uv_products(freq_hz, jnu, (1, 1, 1), isrf_path=default_isrf_path())

    normalized_names = ["chi_broad", "G_CO_diss", "G_H2_diss", "G_C_ion", "G_CO_pdes"]
    values = np.array(
        [products[name].to("dimensionless").magnitude.item() for name in normalized_names],
        dtype=np.float64,
    )
    assert np.allclose(values, np.ones_like(values), rtol=2e-3, atol=0.0)

    mask = (lam_ref_nm > 91.2) & (lam_ref_nm < 205.0)
    lam = np.concatenate(([91.2], lam_ref_nm[mask], [205.0])).astype(np.float64)
    photon = np.interp(lam, lam_ref_nm, photon_ref).astype(np.float64)
    pdes_flux_ref = float(np.trapezoid(photon, lam))
    assert products["F_CO_pdes_photon"].to("1/(cm^2 s)").magnitude.item() == pytest.approx(
        pdes_flux_ref,
        rel=2e-3,
    )
    band_flux = products["F_CO_pdes_photon_bands"].to("1/(cm^2 s)").magnitude
    assert band_flux.shape[1:] == (1, 1, 1)
    assert float(np.sum(band_flux[:, 0, 0, 0])) == pytest.approx(pdes_flux_ref, rel=2e-3)


def test_non_product_chi_uses_canonical_broad_band():
    lam_ref_nm, _ = load_draine_reference(default_isrf_path())
    lam_nm = np.unique(
        np.concatenate(
            [
                lam_ref_nm[(lam_ref_nm >= 91.2) & (lam_ref_nm <= 206.7)],
                UV_PRODUCT_EDGES_NM,
            ]
        )
    )
    freq_hz, jnu = _draine_jnu_on_grid(lam_nm, chi=2.25)

    chi_broad = compute_chi_broad(freq_hz, jnu, (1, 1, 1), isrf_path=default_isrf_path())

    assert chi_broad.to("dimensionless").magnitude.item() == pytest.approx(2.25, rel=2e-3)


def test_co_pdes_reference_uses_pdes_band_not_legacy_broad_flux():
    ref = draine_reference_for_product("F_CO_pdes_photon").to("1/(cm^2 s)").magnitude
    lam_ref_nm, photon_ref = load_draine_reference(default_isrf_path())
    mask = (lam_ref_nm > 91.2) & (lam_ref_nm < 205.0)
    lam = np.concatenate(([91.2], lam_ref_nm[mask], [205.0])).astype(np.float64)
    photon = np.interp(lam, lam_ref_nm, photon_ref).astype(np.float64)

    assert ref == pytest.approx(float(np.trapezoid(photon, lam)), rel=2e-3)
    assert ref != pytest.approx(2.0e8, rel=1e-3)


def test_co_pdes_partition_references_sum_to_product_reference():
    ref = draine_reference_for_product("F_CO_pdes_photon").to("1/(cm^2 s)").magnitude
    band_refs = draine_references_for_product_partitions("F_CO_pdes_photon").to(
        "1/(cm^2 s)"
    ).magnitude

    assert band_refs.ndim == 1
    assert np.all(band_refs > 0.0)
    assert float(np.sum(band_refs)) == pytest.approx(float(ref), rel=2e-3)


def test_blackbody_spectrum_has_hard_broad_contrast():
    lam_nm = np.unique(np.concatenate([np.linspace(91.2, 206.7, 240), UV_PRODUCT_EDGES_NM]))
    lam_cm = lam_nm * 1.0e-7
    freq_hz = C_CGS / lam_cm
    temp = 10000.0
    x = H_CGS * freq_hz / (units("k_B").to("erg/K").magnitude * temp)
    jnu = (2.0 * H_CGS * freq_hz**3 / C_CGS**2) / np.expm1(x)

    products = compute_uv_products(
        Quantity(freq_hz, "Hz"),
        Quantity(jnu[None, :], "erg/(s*cm^2*Hz*sr)"),
        (1, 1, 1),
        isrf_path=default_isrf_path(),
    )

    broad = products["chi_broad"].magnitude.item()
    assert products["G_CO_diss"].magnitude.item() / broad != pytest.approx(1.0, rel=1e-2)
    assert products["G_C_ion"].magnitude.item() / broad != pytest.approx(1.0, rel=1e-2)


def test_c_ion_product_uses_shorter_edge_than_hard_band():
    lam_nm = np.array([91.2, 110.1, 111.8, 205.0, 206.7])
    freq_hz = C_CGS / (lam_nm * 1.0e-7)
    jnu = np.ones((1, lam_nm.size))

    products = compute_uv_products(
        Quantity(freq_hz, "Hz"),
        Quantity(jnu, "erg/(s*cm^2*Hz*sr)"),
        (1, 1, 1),
        isrf_path=default_isrf_path(),
    )

    assert products["G_C_ion"].magnitude.item() != pytest.approx(
        products["G_CO_diss"].magnitude.item()
    )


def test_mcmono_wavelengths_include_extra_uv_product_edges():
    wavelengths = build_mcmono_wavelengths(
        uv_min_um=0.0912,
        uv_max_um=0.2067,
        n_wavelengths=5,
        extra_enforced_wavelengths_um=UV_PRODUCT_EDGES_NM * 1.0e-3,
    )

    for edge_um in UV_PRODUCT_EDGES_NM * 1.0e-3:
        assert np.any(np.isclose(wavelengths, edge_um))


def test_radmodel_uv_product_fallback_to_chi():
    rad = RadModel.__new__(RadModel)
    rad.uv_products = {}
    rad.chi = Quantity(np.ones((2, 1, 1)), "dimensionless")
    rad.model = type("DummyModel", (), {"gas": {}})()

    product = RadModel.ensure_uv_product(rad, "G_CO_diss", fallback_to_chi=True)

    assert product is rad.chi
    with pytest.raises(KeyError):
        RadModel.ensure_uv_product(rad, "F_CO_pdes_photon", fallback_to_chi=False)


def test_radmodel_postprocess_registers_uv_product_axis_orders():
    lam_ref_nm, _ = load_draine_reference(default_isrf_path())
    lam_nm = np.unique(
        np.concatenate(
            [
                lam_ref_nm[(lam_ref_nm >= 91.2) & (lam_ref_nm <= 206.7)],
                UV_PRODUCT_EDGES_NM,
            ]
        )
    )
    freq_hz, jnu = _draine_jnu_on_grid(lam_nm, chi=1.0)

    class FakeData:
        def read_mean_intensity_file(self, path):
            return freq_hz, jnu

        def _getMeshShape(self):
            return (1, 1, 1)

    model = Model()
    model.mesh = Mesh.cartesian(
        x=Axis(edges=Quantity(np.array([0.0, 1.0]), "cm")),
        y=Axis(edges=Quantity(np.array([0.0, 1.0]), "cm")),
        z=Axis(edges=Quantity(np.array([0.0, 1.0]), "cm")),
    )
    model.gas = SubModel(model)

    rad = RadModel.__new__(RadModel)
    rad.data = FakeData()
    rad.model = model
    rad.uv_products = {}
    rad.chi = None

    chi = RadModel._postprocess_chi(
        rad,
        mean_intensity_file="unused.bout",
        uv_min=Quantity(91.2, "nm"),
        uv_max=Quantity(206.7, "nm"),
        compute_products=True,
    )

    assert chi.shape == (1, 1, 1)
    assert model.gas["G_CO_diss"].axis_order == ("x", "y", "z")
    assert model.gas["F_CO_pdes_photon"].axis_order == ("x", "y", "z")
    assert "F_CO_pdes_photon_bands" not in model.gas
    assert rad.uv_products["F_CO_pdes_photon_bands"].magnitude.shape[1:] == (1, 1, 1)


def test_single_pass_compute_uv_products_matches_separate_partition_integrals():
    """Single-pass compute_uv_products and compute_chi_broad match separate passes bitwise."""
    from diskbridge.radmc3d.uv_products import (
        DEFAULT_UV_PRODUCT_SPECS,
        compute_chi_broad,
        integrate_draine_partitions,
        integrate_partitions_loglinear,
        make_uv_partitions,
    )

    lam_nm = np.unique(np.concatenate([np.linspace(91.2, 206.7, 35), UV_PRODUCT_EDGES_NM]))
    freq_hz = C_CGS / (lam_nm * 1.0e-7)
    rng = np.random.default_rng(1234)
    jnu = 10.0 ** rng.uniform(-22.0, -16.0, size=(6, lam_nm.size))
    jnu[0, 2:5] = 0.0  # Include exact-zero interval path.
    mesh_shape = (2, 3, 1)

    products = compute_uv_products(
        Quantity(freq_hz, "Hz"),
        Quantity(jnu, "erg/(s*cm^2*Hz*sr)"),
        mesh_shape,
        isrf_path=default_isrf_path(),
        chunk_ncells=2,
    )
    chi_only = compute_chi_broad(
        Quantity(freq_hz, "Hz"),
        Quantity(jnu, "erg/(s*cm^2*Hz*sr)"),
        mesh_shape,
        isrf_path=default_isrf_path(),
        chunk_ncells=2,
    )

    partitions = make_uv_partitions(DEFAULT_UV_PRODUCT_SPECS)
    lam_from_freq = C_CGS / freq_hz * 1.0e7
    e_ref = integrate_partitions_loglinear(
        freq_hz, lam_from_freq, jnu, partitions, weighting="energy", chunk_ncells=2
    )
    p_ref = integrate_partitions_loglinear(
        freq_hz, lam_from_freq, jnu, partitions, weighting="photon", chunk_ncells=2
    )
    draine = load_draine_reference(default_isrf_path())
    de_ref = integrate_draine_partitions(draine, partitions, weighting="energy")
    dp_ref = integrate_draine_partitions(draine, partitions, weighting="photon")

    expected_chi = (np.sum(e_ref, axis=0) / float(np.sum(de_ref))).reshape(mesh_shape, order="F")
    np.testing.assert_array_equal(products["chi_broad"].magnitude, expected_chi)

    broad_partitions = make_uv_partitions((DEFAULT_UV_PRODUCT_SPECS[0],))
    e_broad_ref = integrate_partitions_loglinear(
        freq_hz, lam_from_freq, jnu, broad_partitions, weighting="energy", chunk_ncells=2
    )
    de_broad_ref = integrate_draine_partitions(draine, broad_partitions, weighting="energy")
    expected_chi_only = (np.sum(e_broad_ref, axis=0) / float(np.sum(de_broad_ref))).reshape(
        mesh_shape, order="F"
    )
    np.testing.assert_array_equal(chi_only.magnitude, expected_chi_only)

    # Check photon-weighted product matches separate photon pass identically.
    hard_idx = [i for i, p in enumerate(partitions) if p.lam_min_nm >= 91.2 - 1e-9 and p.lam_max_nm <= 111.8 + 1e-9]
    expected_co = (np.sum(p_ref[hard_idx, :], axis=0) / float(np.sum(dp_ref[hard_idx]))).reshape(
        mesh_shape, order="F"
    )
    np.testing.assert_array_equal(products["G_CO_diss"].magnitude, expected_co)
