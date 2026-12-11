"""Tests for RADMC-3D UV product normalization and partition contracts.

These tests use analytic spectra and Draine reference integrals to protect
log-linear interpolation, UV-band normalization, photon-flux partition sums,
spectral contrast between bands, and mcmono wavelength grid edge enforcement.
"""

from __future__ import annotations

import numpy as np
import pytest

from diskbridge._units import Quantity, units
from diskbridge.radmc3d.uv_products import (
    C_CGS,
    H_CGS,
    UV_PRODUCT_EDGES_NM,
    _loglinear_interp_strict,
    compute_chi_broad,
    compute_uv_products,
    default_isrf_path,
    draine_reference_for_product,
    draine_references_for_product_partitions,
    load_draine_reference,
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

    J_zero = _loglinear_interp_strict(lam_sample, np.array([[1.0, 0.0, 2.0, 3.0]]), lam_quad)
    assert np.all(np.isfinite(J_zero)) and np.all(J_zero >= 0.0)

    with pytest.raises(ValueError, match="negative or non-finite"):
        _loglinear_interp_strict(lam_sample, np.array([[1.0, -1.0, 2.0, 3.0]]), lam_quad)


def test_draine_field_normalization_and_pdes_partition_sums():
    """A chi-scaled Draine spectrum normalizes every dimensionless product to chi and conserves pdes flux."""
    lam_ref_nm, photon_ref = load_draine_reference(default_isrf_path())
    lam_nm = np.unique(
        np.concatenate([lam_ref_nm[(lam_ref_nm >= 91.2) & (lam_ref_nm <= 206.7)], UV_PRODUCT_EDGES_NM])
    )
    chi0 = 3.7
    freq_hz, jnu = _draine_jnu_on_grid(lam_nm, chi=chi0)

    products = compute_uv_products(freq_hz, jnu, (1, 1, 1), isrf_path=default_isrf_path())
    for name in ("chi_broad", "G_CO_diss", "G_H2_diss", "G_C_ion", "G_CO_pdes"):
        assert products[name].to("dimensionless").magnitude.item() == pytest.approx(chi0, rel=2e-3)

    chi_broad = compute_chi_broad(freq_hz, jnu, (1, 1, 1), isrf_path=default_isrf_path())
    assert chi_broad.to("dimensionless").magnitude.item() == pytest.approx(chi0, rel=2e-3)

    # Photodesorption photon flux matches direct Draine band integral and partition sum.
    mask = (lam_ref_nm > 91.2) & (lam_ref_nm < 205.0)
    lam = np.concatenate(([91.2], lam_ref_nm[mask], [205.0])).astype(np.float64)
    pdes_ref = float(np.trapezoid(np.interp(lam, lam_ref_nm, photon_ref), lam))
    assert draine_reference_for_product("F_CO_pdes_photon").to("1/(cm^2 s)").magnitude == pytest.approx(
        pdes_ref, rel=2e-3
    )
    band_refs = draine_references_for_product_partitions("F_CO_pdes_photon").to("1/(cm^2 s)").magnitude
    assert band_refs.ndim == 1 and np.all(band_refs > 0.0)
    assert float(np.sum(band_refs)) == pytest.approx(pdes_ref, rel=2e-3)

    assert products["F_CO_pdes_photon"].to("1/(cm^2 s)").magnitude.item() == pytest.approx(
        chi0 * pdes_ref, rel=2e-3
    )
    band_flux = products["F_CO_pdes_photon_bands"].to("1/(cm^2 s)").magnitude
    assert band_flux.shape[1:] == (1, 1, 1)
    assert float(np.sum(band_flux[:, 0, 0, 0])) == pytest.approx(chi0 * pdes_ref, rel=2e-3)


def test_non_draine_spectra_separate_hard_broad_and_c_ion_bands():
    """Blackbody and flat spectra produce distinct hard, C-ion, and broad-band products."""
    lam_nm = np.unique(np.concatenate([np.linspace(91.2, 206.7, 240), UV_PRODUCT_EDGES_NM]))
    freq_hz = C_CGS / (lam_nm * 1.0e-7)
    x = H_CGS * freq_hz / (units("k_B").to("erg/K").magnitude * 10000.0)
    jnu_bb = (2.0 * H_CGS * freq_hz**3 / C_CGS**2) / np.expm1(x)

    bb_products = compute_uv_products(
        Quantity(freq_hz, "Hz"),
        Quantity(jnu_bb[None, :], "erg/(s*cm^2*Hz*sr)"),
        (1, 1, 1),
        isrf_path=default_isrf_path(),
    )
    broad = bb_products["chi_broad"].magnitude.item()
    assert bb_products["G_CO_diss"].magnitude.item() / broad != pytest.approx(1.0, rel=1e-2)
    assert bb_products["G_C_ion"].magnitude.item() / broad != pytest.approx(1.0, rel=1e-2)

    lam_edges = np.array([91.2, 110.1, 111.8, 205.0, 206.7])
    flat_products = compute_uv_products(
        Quantity(C_CGS / (lam_edges * 1.0e-7), "Hz"),
        Quantity(np.ones((1, lam_edges.size)), "erg/(s*cm^2*Hz*sr)"),
        (1, 1, 1),
        isrf_path=default_isrf_path(),
    )
    assert flat_products["G_C_ion"].magnitude.item() != pytest.approx(
        flat_products["G_CO_diss"].magnitude.item()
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
