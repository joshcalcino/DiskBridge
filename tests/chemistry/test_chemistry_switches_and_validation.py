"""Fast tests for abundance switches and chemistry conservation validation.

Protects:
- symmetric nearest-surface vertical column integration in abundance_switches
- smooth photodesorption recovery from eps_frz = 0 in pinte_switches
- Zg-aware carbon budget checking in validate_chemistry_state
"""

from __future__ import annotations

import numpy as np
import pytest

from diskbridge._constants import X_C_TOT
from diskbridge._units import Quantity
from diskbridge.chemistry.models.abundance_switches import compute_vertical_cd_cm2
from diskbridge.chemistry.models.pinte_switches import (
    compute_freezeout_factor,
    apply_photodesorption_escape,
)
from diskbridge.chemistry.validation import validate_chemistry_state
from diskbridge.model.mesh import Axis, Mesh


def test_abundance_switches_vertical_cd_is_symmetric_across_midplane():
    """Lower-hemisphere cells integrate toward -z instead of through the midplane."""
    mesh = Mesh.cartesian(
        x=Axis(edges=Quantity([-1.0, 1.0], "cm")),
        y=Axis(edges=Quantity([-1.0, 1.0], "cm")),
        z=Axis(edges=Quantity([-2.0, -1.0, 0.0, 1.0, 2.0], "cm")),
    )
    nH = np.array([1.0e4, 1.0e6, 1.0e6, 1.0e4], dtype=np.float64).reshape(mesh.shape)
    cd = compute_vertical_cd_cm2(mesh, nH)
    np.testing.assert_allclose(cd[0, 0, 0], cd[0, 0, 3], rtol=1.0e-12)
    np.testing.assert_allclose(cd[0, 0, 1], cd[0, 0, 2], rtol=1.0e-12)


def test_pinte_smooth_photodesorption_recovers_from_zero_freezeout():
    """eps_frz=0.0 still restores abundance smoothly when photodesorption turns on."""
    T = np.array([10.0, 10.0, 10.0], dtype=float)
    F, mask_frz = compute_freezeout_factor(T, Tfrz=20.0, eps=0.0, smooth_Tfrz=0.0)
    X0 = 1.0e-4
    X = X0 * F
    chi_over_nH = np.array([-30.0, -9.0, -2.0], dtype=float)

    X_out, mask_pdes = apply_photodesorption_escape(
        X,
        X0=X0,
        freezeout=True,
        freeze_factor=F,
        mask_frz=mask_frz,
        chi_over_nH=chi_over_nH,
        log_thr_pdes=-9.0,
        smooth_log_chi_nH_dex=2.0,
    )
    assert X_out[0] == pytest.approx(0.0)
    assert X_out[1] == pytest.approx(0.5 * X0)
    assert X_out[2] == pytest.approx(X0)
    assert np.array_equal(mask_pdes, np.array([False, False, True]))


def test_validate_chemistry_state_respects_custom_carbon_budget():
    """validate_chemistry_state accepts Zg > 1 budgets and catches Zg < 1 excesses."""
    nH = Quantity(np.array([1.0e4]), "cm^-3")
    nH2 = Quantity(np.array([0.5e4]), "cm^-3")
    nHI = Quantity(np.array([0.0]), "cm^-3")
    nC = Quantity(np.array([0.0]), "cm^-3")
    nCplus = Quantity(np.array([0.0]), "cm^-3")
    nCO = Quantity(np.array([1.8 * X_C_TOT * 1.0e4]), "cm^-3")

    validate_chemistry_state(
        nH=nH, nH2=nH2, nHI=nHI, nC=nC, nCplus=nCplus, nco_total=nCO,
        X_C_tot=2.0 * X_C_TOT,
    )
    with pytest.raises(ValueError, match="Carbon budget violated"):
        validate_chemistry_state(
            nH=nH, nH2=nH2, nHI=nHI, nC=nC, nCplus=nCplus, nco_total=nCO,
            X_C_tot=0.5 * X_C_TOT,
        )
