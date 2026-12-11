"""
Physical and model constants for DiskBridge.

This module loads constants from the Pint unit registry (populated from
``config.toml``) and model parameters from ``config.toml``, converting them to
plain CGS floats for numerical code and Numba kernels.

Constants are organized into sections:
- Physical constants (from Pint registry)
- Astronomical constants (from Pint registry definitions)
- Common chemistry parameters (shared across models)
- Model-specific parameters (pinte_switches, layered_column_switches)
"""

from __future__ import annotations

from diskbridge._units import units, Quantity
from diskbridge._config import get_config

_cfg = get_config()

# =============================================================================
# PHYSICAL CONSTANTS (from Pint built-ins & custom m_H - CGS floats for Numba)
# =============================================================================

K_B = units("boltzmann_constant").to_base_units().magnitude                  # erg/K
M_H = units("m_H").to_base_units().magnitude                                 # g
C_LIGHT = units("speed_of_light").to_base_units().magnitude                  # cm/s
H_PLANCK = units("planck_constant").to_base_units().magnitude                # erg*s
SIGMA_SB = units("stefan_boltzmann_constant").to_base_units().magnitude      # erg/(cm^2 s K^4)
G_GRAV = units("newtonian_constant_of_gravitation").to_base_units().magnitude  # cm^3/(g s^2)

# Draine ISRF UV energy density (erg/cm^3)
# Reference: Draine 1978, ApJS, 36, 595
U_DRAINE = 9.0e-14

# =============================================================================
# RADMC-3D EXTERNAL BOUNDARY FIELD
# =============================================================================

# Scaling of the Draine/Leiden UV-optical-NIR ISRF is controlled by
# params.external_uv_chi. The MMP83 IR background is scaled at write time so
# the total external-field integral corresponds to params.external_ir_Tback.
MMP83_IR_TABLE = "MMP83_IR.dat"

# =============================================================================
# ASTRONOMICAL CONSTANTS (CGS float values from Pint built-ins & custom units)
# =============================================================================

SOLAR_MASS = units("solar_mass").to_base_units().magnitude              # g
SOLAR_RADIUS = units("solar_radius").to_base_units().magnitude          # cm
SOLAR_LUMINOSITY = units("solar_luminosity").to_base_units().magnitude  # erg/s
AU = units("au").to_base_units().magnitude                              # cm
T_CMB = 2.725                                                           # K

# =============================================================================
# COMMON CHEMISTRY PARAMETERS (shared across all chemistry models)
# =============================================================================

_chem_common = _cfg['chemistry']['common']

# Elemental abundances (dimensionless, relative to H)
X_C_TOT = float(_chem_common['X_C_tot'])
X_O_TOT = float(_chem_common['X_O_tot'])

# CO molecular properties
E_BIND_CO = Quantity(_chem_common['E_bind_co']).to_base_units().magnitude    # K
NU0_CO = Quantity(_chem_common['nu0_co']).to_base_units().magnitude          # Hz (s^-1)

# CO surface / photodesorption (used by gow17 enable_co_phase)
F_DRAINE = Quantity(_chem_common['F_DRAINE']).to_base_units().magnitude      # 1/(cm^2 s)
N_LAY = int(_chem_common['N_LAY'])                                           # dimensionless
N_SURF = Quantity(_chem_common['n_surf']).to_base_units().magnitude          # 1/cm^2
Y_CO = float(_chem_common['Y_CO'])                                           # molecules/photon

# =============================================================================
# PINTE SWITCHES MODEL
# =============================================================================

_pinte = _cfg['chemistry']['pinte_switches']

T_FRZ = Quantity(_pinte['T_frz']).to_base_units().magnitude   # K
EPS_FRZ = float(_pinte['eps_frz'])                            # dimensionless
LOG_CHI_OVER_NH_PDISS = float(_pinte['log_chi_over_nH_pdiss'])  # dimensionless
LOG_CHI_OVER_NH_PDES = float(_pinte['log_chi_over_nH_pdes'])    # dimensionless
EPS_CHI = float(_pinte['eps_chi'])                            # dimensionless

# =============================================================================
# ABUNDANCE SWITCHES MODEL
# =============================================================================

_ab_switch = _cfg['chemistry']['layered_column_switches']

CD_THRESHOLD_PDES = Quantity(_ab_switch['CD_threshold_pdes']).to_base_units().magnitude  # cm^-2
CD_THRESHOLD_PDISS = Quantity(_ab_switch['CD_threshold_pdiss']).to_base_units().magnitude  # cm^-2
