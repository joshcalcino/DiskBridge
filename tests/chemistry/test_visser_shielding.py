"""Tests for Visser+2009 CO shielding tables and analytic H2/C shielding kernels.

Protects offline loading of bundled Visser reference tables, default Table 5
selection, H2-major grid transposition, linewidth interpolation and clamping,
and analytic DB96 H2 / neutral-carbon shielding formulas.
"""

from __future__ import annotations

from importlib.resources import files

import numpy as np
import pytest

import diskbridge.chemistry.shielding.visser_shielding as visser_module
from diskbridge.chemistry.shielding.h2_db96 import h2_self_shielding_db96
from diskbridge.chemistry.shielding.healpix_columns import _c_shielding
from diskbridge.chemistry.shielding.visser_shielding import VisserShielding


def test_visser_bundled_tables_load_offline_and_interpolate_b(monkeypatch):
    """Bundled Visser tables load offline, pick Table 5 by default, and interpolate b."""
    def unavailable(*args, **kwargs):
        pytest.fail("Bundled Visser tables must not download or populate a directory")

    monkeypatch.setattr(visser_module.urllib.request, "urlopen", unavailable)
    monkeypatch.setattr(visser_module, "ensure_visser_tables", unavailable)

    visser = VisserShielding()
    assert str(visser.data_dir) == str(files("diskbridge") / "data" / "visser")
    assert visser.filepath.name == "shield.03.5.69-557-36.dat"
    assert len(visser.available_files()) == 16

    # Known bundled Visser+2009 Table 5 entries at (N_CO=1e10, N_H2=1e15).
    tables = {}
    for width, b_kms, expected in (("03", 0.3, 0.8983), ("30", 3.0, 0.8524)):
        table = VisserShielding(filename=f"shield.{width}.5.69-557-36.dat")
        assert table.b_kms == b_kms
        assert float(table.theta("co", 1.0e10, 1.0e15)) == pytest.approx(expected)
        tables[b_kms] = table

    # Shielding decreases monotonically with column density.
    nco_scan = np.logspace(12.0, 18.0, 7)
    nh2_scan = np.logspace(16.0, 22.0, 7)
    assert np.all(np.diff(visser.theta("co", nco_scan, 1.0e18)) <= 0.0)
    assert np.all(np.diff(visser.theta("co", 1.0e15, nh2_scan)) <= 0.0)

    # Log-linear linewidth interpolation matches endpoints, clamps out-of-range/NaN b,
    # and preserves input array shape.
    nco = np.full((2, 3), 1.0e15)
    nh2 = np.full((2, 3), 1.0e19)
    t_lo = tables[0.3].theta("co", nco, nh2)
    t_hi = tables[3.0].theta("co", nco, nh2)
    b_mid = 1.0
    frac = (b_mid - 0.3) / (3.0 - 0.3)
    expected_mid = np.exp((1.0 - frac) * np.log(t_lo) + frac * np.log(t_hi))

    b_grid = np.array([[0.3, b_mid, 3.0], [-0.5, 10.0, np.nan]])
    actual = visser.theta_interpolated_b("co", nco, nh2, b_grid)
    assert actual.shape == (2, 3)
    np.testing.assert_allclose(actual[0, 0], t_lo[0, 0], rtol=1.0e-13)
    np.testing.assert_allclose(actual[0, 1], expected_mid[0, 1], rtol=1.0e-13)
    np.testing.assert_allclose(actual[0, 2], t_hi[0, 2], rtol=1.0e-13)
    np.testing.assert_allclose(actual[1, 0], t_lo[1, 0], rtol=1.0e-13)
    np.testing.assert_allclose(actual[1, 1], t_hi[1, 1], rtol=1.0e-13)
    np.testing.assert_allclose(actual[1, 2], t_lo[1, 2], rtol=1.0e-13)
    assert float(visser.theta_interpolated_b("co", 1.0e8, 1.0e8, 1.0)) == 1.0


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
    visser = VisserShielding(data_dir=tmp_path, filename=table.name, b_kms=0.3, auto_download=False)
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


def test_h2_and_c_shielding_formulas():
    """Analytic DB96 H2 and neutral-carbon shielding kernels support scalar/array b5."""
    h2_column = np.logspace(8.0, 24.0, 24).reshape(3, 8)
    carbon_column = np.logspace(7.0, 20.0, 24).reshape(3, 8)
    b5 = np.linspace(0.03, 3.0, 24).reshape(3, 8)

    x = np.maximum(h2_column / 5.0e14, 0.0)
    root = np.sqrt(1.0 + x)
    expected_h2 = np.clip(
        0.965 / (1.0 + x / b5) ** 2 + 0.035 / root * np.exp(-8.5e-4 * root), 0.0, 1.0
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
