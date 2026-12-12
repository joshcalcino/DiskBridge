"""Protect plotting scale, floor, and colorbar-tick helpers on synthetic inputs."""

from __future__ import annotations

import numpy as np

from diskbridge.visualization.scales import (
    DEFAULT_LOG10_FLOOR,
    format_colorbar_tick,
    log10_display_limits,
    log10_display_values,
    log_colorbar_ticks,
)


def test_log10_display_values_use_plotting_floor() -> None:
    values = np.array([0.0, 1.0e-300, 1.0e-20, 1.0, np.nan])

    displayed = log10_display_values(values)

    assert displayed[0] == np.log10(DEFAULT_LOG10_FLOOR)
    assert displayed[1] == np.log10(DEFAULT_LOG10_FLOOR)
    assert displayed[2] == -20.0
    assert displayed[3] == 0.0
    assert np.isnan(displayed[4])


def test_log10_display_limits_cap_low_dynamic_range() -> None:
    values = np.array([0.0, 1.0e-300, 1.0e-20, 1.0e-8, 1.0])

    vmin, vmax = log10_display_limits(values, max_decades=8.0)

    assert vmax == 0.0
    assert vmin == -8.0


def test_colorbar_tick_formatting_and_decade_selection() -> None:
    assert format_colorbar_tick(0.0) == "0"
    assert format_colorbar_tick(10.0) == "10"
    assert format_colorbar_tick(1.0e-5) == "1e-05"

    ticks, labels = log_colorbar_ticks(1.0e-3, 1.0e2, max_ticks=7)
    np.testing.assert_allclose(ticks, [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
    assert labels == ["1e-03", "0.01", "0.1", "1", "10", "100"]

    # Subsamples cleanly when decade span exceeds max_ticks.
    sparse_ticks, _ = log_colorbar_ticks(1.0e-10, 1.0e2, max_ticks=4)
    assert 1 <= len(sparse_ticks) <= 4
