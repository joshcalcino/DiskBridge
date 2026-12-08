# db-keywords: uv-products, photodesorption, line-transfer, config, units, radmc3d, field, io, serialization
# db-role: entrypoint
# db-scope: package
# db-purpose: Package module for uv-products, photodesorption, line-transfer, config.

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Union, List, Optional, Dict, get_origin, get_args, get_type_hints
import re
import sys

from ._units import Quantity, units


# Default params file shipped with the package
DEFAULT_PARAMS_FILE = Path(__file__).parent / "params.txt"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Typed parameter container 
# ---------------------------------------------------------------------------

@dataclass
class Params:
    # simulation / photons
    nbcores: int
    nphot_thermal: int
    nphot_scat: int
    nphot_mono: int

    # global rescaling (dimensionless)
    length_scale: float
    mass_scale: float

    # wavelengths
    n_lambda: int
    lambda_min: Quantity
    lambda_max: Quantity

    # map
    nbpixels: int
    mapsize: Quantity
    distance: Quantity
    inclination: Union[float, List[float]]
    posangle: float

    # dust_rt
    scat_mode: int

    # dust_sizes (can be scalar or list for multi-component dust)
    amin: Union[Quantity, List[Quantity]]
    amax: Union[Quantity, List[Quantity]]
    pindex: Union[float, List[float]]
    dust_to_gas_ratio: Union[float, List[float]]
    nbins: Union[int, List[int]]
    grain_density: Optional[Union[Quantity, List[Quantity]]]
    disk_dust_mode: str
    disk_dust_settling_alpha: float

    # opacity (can be scalar or list for multi-component dust)
    species: Union[str, List[str]]
    opacity_dir: str

    # gas_rt (can be scalar or list for multi-species line transfer)
    gasspecies: Union[str, List[str]]
    iline: Union[int, List[int]]
    abundance: Union[float, List[float]]
    width: Union[Quantity, List[Quantity]]
    nline: Union[int, List[int]]
    turbvel: Union[Quantity, List[Quantity]]
    microturbulence: Optional[Union[Quantity, List[Quantity]]]
    line_mode: Union[int, List[int]]
    line_colliders: Union[str, List[str]]
    line_h2_opr: float
    photodissociation: Union[bool, List[bool]]
    freezeout: Union[bool, List[bool]]
    photodesorption: Union[bool, List[bool]]
    uv_min: Quantity
    uv_max: Quantity
    uv_n_wavelengths: int
    co_E_bind_co: Quantity

    external_uv: bool
    external_uv_chi: float
    external_ir_background: bool
    external_ir_Tback: Quantity
    external_cmb: bool

    nside: int
    w_rays_keep_closure_diagnostics: bool

    # segmented RT
    segmented_tol: float
    segmented_r_clip_min: Quantity
    segmented_max_splits: int
    segmented_stop_factor: float
    segmented_nphot_ratio: float
    segmented_final_nphot_multiplier: float
    segmented_full_nphot_retry: bool

    # star
    rstar: Quantity
    teff: Quantity
    mstar: Quantity

    mdot: float
    accretion_fill_factor: float
    accretion_start_radius_rstar: Optional[float]

    # radmc
    secondorder: bool
    noscat: bool
    doppcatch: bool

    # naming
    prepend_name: str
    append_name: str

    def to_dict(self) -> Dict[str, object]:
        """Return a complete, JSON-serializable snapshot of these parameters.

        Every dataclass field is included. Pint quantities render as
        ``{"value": <magnitude>, "unit": <unit>}`` using the canonical unit from
        :data:`PARAM_UNITS` when known, otherwise the quantity's own unit. Lists
        render element-wise, ``Path`` becomes ``str``, and ``None`` stays null.
        The result is deterministic for a given ``Params`` and suitable for run
        provenance manifests.
        """

        return {
            f.name: _param_value_to_jsonable(f.name, getattr(self, f.name))
            for f in fields(self)
        }


# ---------------------------------------------------------------------------
# Simple "key = value" parser
# ---------------------------------------------------------------------------

def _parse_param_file(path: Path) -> Dict[str, str]:
    """Return {key: raw_value_string} from a flat key=value file."""
    result: Dict[str, str] = {}
    if not path.exists():
        return result

    with path.open("r") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()

    return result


# ---------------------------------------------------------------------------
# Parameter to unit mapping
# ---------------------------------------------------------------------------

# Map parameter names to their expected units
PARAM_UNITS = {
    'lambda_min': 'micron',
    'lambda_max': 'micron',
    'mapsize': 'au',
    'distance': 'pc',
    'amin': 'micron',
    'amax': 'micron',
    'grain_density': 'g/cm^3',
    'width': 'km/s',
    'turbvel': 'm/s',
    'microturbulence': 'km/s',
    'uv_min': 'nm',
    'uv_max': 'nm',
    'co_E_bind_co': 'K',
    'external_ir_Tback': 'K',
    'rstar': 'solar_radius',
    'teff': 'K',
    'mstar': 'solar_mass',
    'segmented_r_clip_min': 'au',
}


def _quantity_to_jsonable(name: str, q) -> Dict[str, object]:
    """Render a Pint quantity as ``{"value", "unit"}`` in its canonical unit.

    The canonical unit is taken from :data:`PARAM_UNITS` when ``name`` is known,
    otherwise the quantity's own unit is used.
    """

    unit = PARAM_UNITS.get(name)
    if unit is not None:
        return {"value": float(q.to(unit).magnitude), "unit": unit}
    return {"value": float(q.magnitude), "unit": str(q.units)}


def _param_value_to_jsonable(name: str, value):
    """Render one ``Params`` field value as a JSON-serializable object."""

    if value is None:
        return None
    # Duck-type Pint quantities (matches diskbridge.utils.serialization.jsonable).
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        return _quantity_to_jsonable(name, value)
    if isinstance(value, (list, tuple)):
        return [_param_value_to_jsonable(name, v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Type casting
# ---------------------------------------------------------------------------

def _parse_bool(raw: str) -> bool:
    raw = raw.strip().lower()
    return raw in ("1", "true", "t", "yes", "y")


def default_line_colliders_for_species(species: str) -> List[str]:
    """Return the chemistry-aware collider set for a non-LTE line species."""

    from diskbridge.radmc3d.colliders import gow17_lamda_colliders

    return gow17_lamda_colliders(species)


def _parse_scalar(raw: str, target_type, param_name: str = ''):
    raw = raw.strip()
    if target_type is bool:
        return _parse_bool(raw)
    if target_type is int:
        return int(float(raw))  # handles 1e6, etc.
    if target_type is float:
        return float(raw)
    if target_type is str:
        return raw
    # Handle Quantity type
    if target_type is Quantity or (hasattr(target_type, '__origin__') and target_type.__origin__ is Quantity):
        # Get the unit for this parameter
        unit_str = PARAM_UNITS.get(param_name, 'dimensionless')
        value = float(raw)
        return Quantity(value, unit_str)
    return raw


def _parse_value(raw: str, target_type, param_name: str = ''):
    raw = raw.split("#", 1)[0].strip()
    origin = get_origin(target_type)
    args = get_args(target_type)

    if raw.lower() in {"none", "null", ""}:
        if target_type is Optional or type(None) in args:
            return None

    # Union[T, List[T]] support (e.g. Union[Quantity, List[Quantity]])
    if origin is Union:
        list_type = next((t for t in args if get_origin(t) is list or t is list), None)
        if list_type:
            # Check if raw value is a list
            if "," in raw or "[" in raw:
                # Parse as list
                if get_origin(list_type) is list:
                    inner = get_args(list_type)[0]
                else:
                    # Fallback for older Python or edge cases
                    scalar_type = next((t for t in args if t is not list_type), None)
                    inner = scalar_type if scalar_type else str
                
                vals = raw.strip("[]").strip()
                if not vals:
                    return []
                parts = [p for p in re.split(r"[\s,]+", vals) if p]
                return [_parse_scalar(part.strip(), inner, param_name) for part in parts]
            else:
                # Parse as scalar - find the non-list type in the Union
                scalar_type = next((t for t in args if get_origin(t) is not list and t is not list), None)
                if scalar_type:
                    return _parse_scalar(raw, scalar_type, param_name)
                # Fallback
                return raw

        if len(args) == 2 and type(None) in args:
            scalar_type = next(t for t in args if t is not type(None))
            return _parse_scalar(raw, scalar_type, param_name)

    # List[T]
    if origin is list:
        inner = get_args(target_type)[0]
        vals = raw.strip("[]").strip()
        if not vals:
            return []
        parts = [p for p in re.split(r"[\s,]+", vals) if p]
        return [_parse_scalar(part.strip(), inner, param_name) for part in parts]

    return _parse_scalar(raw, target_type, param_name)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

params: Params  # global


def _set_global_params(params_obj: Params) -> Params:
    """Set and publish the active DiskBridge parameters.

    Parameters
    ----------
    params_obj : Params
        Parameter object to make active.

    Returns
    -------
    Params
        The active parameter object.
    """
    global params

    params = params_obj
    package = sys.modules.get("diskbridge")
    if package is not None:
        package.__dict__["params"] = params_obj
    return params_obj


def read_params(filename: Optional[Union[str, Path]] = None) -> Params:
    """Load and activate DiskBridge parameters.

    Parameters
    ----------
    filename : str or pathlib.Path, optional
        User parameter file containing overrides. If not provided, only the
        package defaults are loaded.

    Returns
    -------
    Params
        The active parameter object after applying defaults and overrides.
    """

    # 1. Read defaults (the *real* default source)
    values = _parse_param_file(DEFAULT_PARAMS_FILE)

    # 2. Overlay user file
    if filename is not None:
        user_vals = _parse_param_file(Path(filename))
        values.update(user_vals)

    # 3. Build typed Params instance
    # Use get_type_hints to resolve string annotations to actual types
    type_hints = get_type_hints(Params)
    
    kwargs = {}
    for field in fields(Params):
        key = field.name
        # Use the resolved type from type_hints, not field.type which may be a string
        field_type = type_hints[key]
        if key not in values:
            if type(None) in get_args(field_type):
                kwargs[key] = None
                continue
            raise KeyError(
                f"Missing required parameter '{key}' in params.txt (no default provided)."
            )
        raw = values[key]
        parsed = _parse_value(raw, field_type, param_name=key)
        kwargs[key] = parsed

    params_obj = Params(**kwargs)
    opacity_path = Path(params_obj.opacity_dir)
    if not opacity_path.is_absolute():
        params_obj.opacity_dir = str((REPO_ROOT / opacity_path).resolve())
    return _set_global_params(params_obj)


def canonicalize_dust_params(params_obj: Params) -> dict:
    """Canonicalize dust parameters to per-component lists with broadcasting.
    
    Rules:
    - Convert all dust params to lists
    - Determine ncomp from the longest list
    - Broadcast scalars (length-1 lists) to all components
    - Validate all lists have length 1 or ncomp
    
    Returns:
        dict with keys:
            - 'ncomp': int, number of dust components
            - 'amin': list of floats
            - 'amax': list of floats
            - 'pindex': list of floats
            - 'dust_to_gas_ratio': list of floats
            - 'nbins': list of ints
            - 'grain_density': list of floats
            - 'species': list of strings
    """
    # Dust parameters to canonicalize
    dust_param_names = [
        'amin', 'amax', 'pindex', 'dust_to_gas_ratio',
        'nbins', 'grain_density', 'species'
    ]
    
    # Convert each to list
    def to_list(x):
        return x if isinstance(x, list) else [x]
    
    lists = {k: to_list(getattr(params_obj, k)) for k in dust_param_names}
    
    # Determine number of components
    ncomp = max(len(v) for v in lists.values())
    
    # Broadcast scalars and validate lengths
    canonical = {'ncomp': ncomp}
    for k, v in lists.items():
        if len(v) == 1 and ncomp > 1:
            # Broadcast scalar to all components
            canonical[k] = v * ncomp
        elif len(v) == ncomp:
            # Already correct length
            canonical[k] = v
        else:
            raise ValueError(
                f"Dust parameter '{k}' has length {len(v)}, but other parameters "
                f"imply {ncomp} components. Each parameter must have length 1 or {ncomp}."
            )
    
    return canonical


def canonicalize_line_params(params_obj: Params) -> dict:
    """Canonicalize gas line parameters to per-species lists.

    Scalar values are broadcast to every species. List-valued parameters must
    either have length one or the number of requested gas species.

    Parameters
    ----------
    params_obj : Params
        Parsed parameter object.

    Returns
    -------
    dict
        Canonical gas line parameters with ``nlines`` and one list per line
        parameter.
    """
    line_param_names = [
        "gasspecies",
        "iline",
        "abundance",
        "width",
        "nline",
        "turbvel",
        "line_mode",
        "line_colliders",
        "photodissociation",
        "freezeout",
        "photodesorption",
    ]

    def to_list(x):
        return x if isinstance(x, list) else [x]

    lists = {k: to_list(getattr(params_obj, k)) for k in line_param_names}
    nlines = max(len(v) for v in lists.values())

    canonical = {"nlines": nlines}
    for k, v in lists.items():
        if len(v) == 1 and nlines > 1:
            canonical[k] = v * nlines
        elif len(v) == nlines:
            canonical[k] = v
        else:
            raise ValueError(
                f"Line parameter '{k}' has length {len(v)}, but other parameters "
                f"imply {nlines} line species. Each parameter must have length 1 "
                f"or {nlines}."
            )

    canonical["gasspecies"] = [str(sp).lower() for sp in canonical["gasspecies"]]
    raw_line_colliders = getattr(params_obj, "line_colliders", "gow17_lamda")
    collider_policy = str(raw_line_colliders).strip().lower()
    colliders = []
    for species_name, line_mode in zip(
        canonical["gasspecies"],
        canonical["line_mode"],
    ):
        if abs(int(line_mode)) in {3, 4} and collider_policy == "gow17_lamda":
            colliders.append(",".join(default_line_colliders_for_species(species_name)))
        elif abs(int(line_mode)) in {3, 4}:
            raise ValueError(
                "For GOW17 non-LTE line transfer, DiskBridge supports only "
                "line_colliders = gow17_lamda. "
                "Do not use [h2, h], h2, h, auto, or arbitrary collider lists."
            )
        else:
            colliders.append("none")
    canonical["line_colliders"] = colliders
    return canonical


# Params will be initialized in __init__.py after add_units() is called
params = None  # type: ignore
