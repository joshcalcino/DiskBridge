"""Tests for Visser+2009 CO shielding tables and analytic H2/C shielding kernels.

Protects offline loading of bundled Visser reference tables, H2-major grid
transposition, default table-family tie-breaking, parallel linewidth
interpolation, effective linewidth reduction, and DB96 H2 / C shielding formulas.
"""

from __future__ import annotations

from importlib.resources import files

import numpy as np
import pytest

import diskbridge.chemistry.shielding.visser_shielding as visser_module
from diskbridge.chemistry.shielding.h2_db96 import h2_self_shielding_db96
from diskbridge.chemistry.shielding.healpix_columns import _c_shielding
from diskbridge.chemistry.shielding.visser_shielding import VisserShielding


def _write_minimal_visser_table(path, *, tex: float, carbon_ratio: int) -> None:
    path.write_text(
        "\n".join(
            [
                "b(CO,H2,H) (km/s)    =   0.30  3.00  5.00",
                f"Tex(CO,H2) (K)       =   {tex:.2f} 11.18",
                f"[12C]/[13C]          =  {carbon_ratio}",
                "[16O]/[18O]          = 557",
                "[18O]/[17O]          =   3.6",
                "n[N(12CO)]           =  2",
                "n[N(H2)]             =  2",
                "N(12CO)",
                " 1.000E+10",
                " 1.000E+11",
                "N(H2)",
                " 1.000E+15",
                " 1.000E+16",
                "12C16O",
                " 9.000E-01 8.000E-01",
                " 7.000E-01 6.000E-01",
            ]
        )
        + "\n"
    )


def _write_visser_b_table(path, *, b_kms: float, scale: float) -> None:
    """Write one small, non-separable table for linewidth interpolation tests."""
    theta = (
        np.array(
            [
                [0.99, 0.91, 0.73],
                [0.83, 0.52, 0.21],
                [0.62, 0.24, 0.015],
            ],
            dtype=np.float64,
        )
        ** scale
    )
    rows = [" ".join(f"{value:.16e}" for value in theta[:, j]) for j in range(3)]
    path.write_text(
        "\n".join(
            [
                f"b(CO,H2,H) (km/s)    =   {b_kms:.2f}  3.00  5.00",
                "Tex(CO,H2) (K)       =   5.00 11.18",
                "[12C]/[13C]          =  69",
                "[16O]/[18O]          = 557",
                "[18O]/[17O]          =   3.6",
                "n[N(12CO)]           =  3",
                "n[N(H2)]             =  3",
                "N(12CO)",
                " 1.000E+10",
                " 1.000E+12",
                " 1.000E+15",
                "N(H2)",
                " 1.000E+10",
                " 1.000E+14",
                " 1.000E+18",
                "12C16O",
                *rows,
            ]
        )
        + "\n"
    )


def _scipy_theta_from_grid(grid, Nco, Nh2):
    """Independent SciPy RegularGridInterpolator reference for one 2-D table."""
    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator(
        (grid.logNco_grid, grid.logNh2_grid),
        grid._log_theta,
        bounds_error=False,
        fill_value=None,
    )
    Nco_b, Nh2_b = np.broadcast_arrays(np.asarray(Nco, float), np.asarray(Nh2, float))
    out = np.ones_like(Nco_b, dtype=float)
    need_interp = ~((Nco_b < 1.0e10) & (Nh2_b < 1.0e10))
    if np.any(need_interp):
        logNco = np.log10(np.maximum(Nco_b[need_interp], 1.0e10))
        logNh2 = np.log10(np.maximum(Nh2_b[need_interp], 1.0e10))
        pts = np.stack([logNco.ravel(), logNh2.ravel()], axis=-1)
        out[need_interp] = np.clip(np.exp(interp(pts)).reshape(logNco.shape), 0.0, 1.0)
    return np.clip(out, 0.0, 1.0)


def _reference_theta_interpolated_b(visser, isotop, Nco, Nh2, b_kms):
    """Evaluate the SciPy/list-grouping reference implementation."""
    bvals, filenames = visser._available_b_family()
    Nco_b, Nh2_b, b_b = np.broadcast_arrays(
        np.asarray(Nco, float),
        np.asarray(Nh2, float),
        np.asarray(b_kms, float),
    )
    out = np.ones_like(Nco_b, dtype=float)
    need_interp = ~((Nco_b < 1.0e10) & (Nh2_b < 1.0e10))
    if not np.any(need_interp):
        return out

    Nco_work = Nco_b[need_interp]
    Nh2_work = Nh2_b[need_interp]
    b_work = np.nan_to_num(b_b[need_interp], nan=float(visser.b_kms))
    b_work = np.clip(b_work, float(bvals[0]), float(bvals[-1]))
    hi_idx = np.searchsorted(bvals, b_work, side="right")
    lo_idx = np.maximum(hi_idx - 1, 0)
    hi_idx = np.minimum(hi_idx, bvals.size - 1)
    theta_work = np.empty_like(b_work, dtype=float)
    for lo, hi in sorted(set(zip(lo_idx.tolist(), hi_idx.tolist()))):
        selected = (lo_idx == lo) & (hi_idx == hi)
        theta_lo = _scipy_theta_from_grid(
            visser._grids_for_file(filenames[lo])[isotop],
            Nco_work[selected],
            Nh2_work[selected],
        )
        if lo == hi:
            theta_work[selected] = theta_lo
            continue
        theta_hi = _scipy_theta_from_grid(
            visser._grids_for_file(filenames[hi])[isotop],
            Nco_work[selected],
            Nh2_work[selected],
        )
        frac = (b_work[selected] - bvals[lo]) / (bvals[hi] - bvals[lo])
        theta_work[selected] = np.exp(
            (1.0 - frac) * np.log(np.clip(theta_lo, 1.0e-300, 1.0))
            + frac * np.log(np.clip(theta_hi, 1.0e-300, 1.0))
        )
    out[need_interp] = np.clip(theta_work, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0)


def test_visser_bundled_tables_load_offline(monkeypatch):
    """Shipped reference data supply both CO linewidths without bootstrap I/O."""
    def unavailable(*args, **kwargs):
        pytest.fail("Bundled Visser tables must not download or populate a directory")

    monkeypatch.setattr(visser_module.urllib.request, "urlopen", unavailable)
    monkeypatch.setattr(visser_module, "ensure_visser_tables", unavailable)
    visser = VisserShielding()
    assert str(visser.data_dir) == str(files("diskbridge") / "data" / "visser")
    assert visser.filepath.name == "shield.03.5.69-557-36.dat"
    assert set(visser.available_files()) == {
        f"shield.{width}.{temperature}.{ratio}-557-36.dat"
        for width in ("03", "30")
        for temperature in (5, 20, 50, 100)
        for ratio in (35, 69)
    }

    for width, b_kms, expected in (("03", 0.3, 0.8983), ("30", 3.0, 0.8524)):
        table = VisserShielding(filename=f"shield.{width}.5.69-557-36.dat")
        assert table.b_kms == b_kms
        assert float(table.theta("co", 1.0e10, 1.0e15)) == pytest.approx(expected)


def test_visser_parser_transposes_h2_major_theta_blocks(tmp_path):
    """Visser files store shielding blocks with N(CO) varying fastest."""
    table = tmp_path / "shield.03.5.35-557-36.dat"
    table.write_text(
        "\n".join(
            [
                "b(CO,H2,H) (km/s)    =   0.30  3.00  5.00",
                "Tex(CO,H2) (K)       =   5.00 11.18",
                "[12C]/[13C]          =  35",
                "[16O]/[18O]          = 557",
                "[18O]/[17O]          =   3.6",
                "n[N(12CO)]           =  3",
                "n[N(H2)]             =  2",
                "N(12CO)",
                " 1.000E+10",
                " 1.000E+11",
                " 1.000E+12",
                "N(H2)",
                " 1.000E+15",
                " 1.000E+16",
                "12C16O",
                " 9.000E-01 8.000E-01 7.000E-01",
                " 6.000E-01 5.000E-01 4.000E-01",
            ]
        )
        + "\n"
    )

    visser = VisserShielding(
        data_dir=tmp_path, filename=table.name, b_kms=0.3, auto_download=False
    )

    np.testing.assert_allclose(
        visser.theta(
            "co",
            np.array([[1.0e10, 1.0e11, 1.0e12], [1.0e10, 1.0e11, 1.0e12]]),
            np.array([[1.0e15, 1.0e15, 1.0e15], [1.0e16, 1.0e16, 1.0e16]]),
            b_kms=0.3,
        ),
        np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]]),
        rtol=0.0,
        atol=1.0e-14,
    )


def test_visser_default_prefers_original_gow17_table_family(tmp_path):
    """Same-b ties should choose Visser Table 5, matching original GOW17."""
    _write_minimal_visser_table(tmp_path / "shield.03.100.35-557-36.dat", tex=100.0, carbon_ratio=35)
    _write_minimal_visser_table(tmp_path / "shield.03.5.35-557-36.dat", tex=5.0, carbon_ratio=35)
    _write_minimal_visser_table(tmp_path / "shield.03.5.69-557-36.dat", tex=5.0, carbon_ratio=69)

    visser = VisserShielding(data_dir=tmp_path, b_kms=0.3, auto_download=False)
    assert visser.filepath.name == "shield.03.5.69-557-36.dat"


def test_visser_parallel_linewidth_interpolation_matches_scipy_reference(tmp_path):
    """The Numba linewidth-interpolation kernel matches the SciPy reference."""
    for b_kms, label, scale in ((0.3, "03", 1.0), (1.0, "10", 0.8), (3.0, "30", 0.6)):
        _write_visser_b_table(
            tmp_path / f"shield.{label}.5.69-557-36.dat", b_kms=b_kms, scale=scale
        )
    visser = VisserShielding(
        data_dir=tmp_path, filename="shield.03.5.69-557-36.dat", auto_download=False
    )

    rng = np.random.default_rng(20260714)
    nco = 10.0 ** rng.uniform(8.0, 17.0, 500)
    nh2 = 10.0 ** rng.uniform(8.0, 20.0, 500)
    b_kms = rng.uniform(-0.5, 4.0, 500)
    nco[:10] = [1.0e9, 1.0e10, 1.0e12, 1.0e15, 1.0e18] * 2
    nh2[:10] = [1.0e9, 1.0e10, 1.0e14, 1.0e18, 1.0e21] * 2
    b_kms[:10] = [np.nan, -np.inf, 0.3, 1.0, np.inf] * 2

    expected = _reference_theta_interpolated_b(visser, "co", nco, nh2, b_kms)
    actual = visser.theta_interpolated_b("co", nco, nh2, b_kms)

    np.testing.assert_allclose(actual, expected, rtol=5.0e-14, atol=1.0e-15)
    assert np.all((actual >= 0.0) & (actual <= 1.0))
    np.testing.assert_allclose(
        visser.theta_interpolated_b(
            "co",
            nco[:24].reshape(2, 3, 4),
            nh2[:24].reshape(2, 3, 4),
            b_kms[:24].reshape(2, 3, 4),
        ),
        expected[:24].reshape(2, 3, 4),
        rtol=5.0e-14,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(
        visser.theta_interpolated_b("co", 1.0e12, 1.0e14, 0.65),
        _reference_theta_interpolated_b(visser, "co", 1.0e12, 1.0e14, 0.65),
        rtol=5.0e-14,
        atol=1.0e-15,
    )
    # Fixed-b Numba theta() also matches the SciPy RegularGridInterpolator reference.
    np.testing.assert_allclose(
        visser.theta("co", nco, nh2, b_kms=0.3),
        _scipy_theta_from_grid(visser._grids["co"], nco, nh2),
        rtol=5.0e-14,
        atol=1.0e-15,
    )


def test_parallel_h2_and_c_shielding_match_numpy_formulas():
    """Parallel analytic shielding kernels retain scalar and array linewidths."""
    h2_column = np.logspace(8.0, 24.0, 24).reshape(3, 8)
    carbon_column = np.logspace(7.0, 20.0, 24).reshape(3, 8)
    b5 = np.linspace(0.03, 3.0, 24).reshape(3, 8)

    x = np.maximum(h2_column / 5.0e14, 0.0)
    root = np.sqrt(1.0 + x)
    expected_h2 = np.clip(
        0.965 / (1.0 + x / b5) ** 2 + 0.035 / root * np.exp(-8.5e-4 * root),
        0.0,
        1.0,
    )
    y = 1.17e-8 * (1.2e-14 * 2.0 * h2_column)
    expected_c = np.exp(-1.6e-17 * carbon_column) * np.exp(-y) / (1.0 + y)

    np.testing.assert_allclose(
        h2_self_shielding_db96(h2_column, b5=b5), expected_h2, rtol=5.0e-15, atol=5.0e-16
    )
    np.testing.assert_allclose(
        h2_self_shielding_db96(h2_column, b5=0.7),
        0.965 / (1.0 + x / 0.7) ** 2 + 0.035 / root * np.exp(-8.5e-4 * root),
        rtol=5.0e-15,
        atol=5.0e-16,
    )
    np.testing.assert_allclose(
        _c_shielding(carbon_column, h2_column), expected_c, rtol=5.0e-15, atol=5.0e-16
    )
    with pytest.raises(ValueError, match="finite positive"):
        h2_self_shielding_db96(h2_column, b5=np.nan)
