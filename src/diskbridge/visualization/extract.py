"""Pure NumPy/Pint data extraction for DiskBridge 2D slices and 1D profiles.

This module has no Matplotlib dependency and prepares coordinate meshes,
unit-converted arrays, and physical labels for plotting or custom analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from diskbridge._units import Quantity
from diskbridge.model.field import Field
from diskbridge.model.profiles import compute_cell_volumes
from diskbridge.model.utils import field_data_as_order

if TYPE_CHECKING:
    from diskbridge.model.core import Model
    from diskbridge.radmc3d.model import RadModel


ModelLike = Union["Model", "RadModel"]
FieldLike = Union[str, Field]
CoordsLike = Union[str, tuple[str, str]]


@dataclass(frozen=True)
class Slice2D:
    """Extracted 2D slice or azimuthal average ready for ``pcolormesh`` / ``contour``.

    Attributes
    ----------
    x, y : ndarray
        2D cell-center coordinate arrays with shape ``(nx, ny)`` matching
        ``values`` (used for contours and overlays).
    x_edges, y_edges : ndarray
        Coordinate edge arrays for ``pcolormesh``: either 2D arrays of shape
        ``(nx + 1, ny + 1)`` for curved projections (``R-z``, ``R-z/R``,
        ``log-spherical``, polar ``x-y``) or 1D arrays of lengths ``nx + 1``
        and ``ny + 1`` for rectilinear projections (``r-z/r``, Cartesian).
    values : ndarray
        2D float64 array of shape ``(nx, ny)`` in ``unit``.
    x_label, y_label : str
        Physical axis labels including units.
    unit : str
        Pint unit string of ``values``.
    field_name : str
        Logical name of the extracted field.
    coords : str
        Canonical projection identifier (e.g. ``'R-z'``, ``'r-z/r'``,
        ``'R-z/R'``, ``'log-spherical'``, ``'xy'``).
    length_unit : str
        Display length unit string (e.g. ``'au'``).
    """

    x: np.ndarray
    y: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    values: np.ndarray
    x_label: str
    y_label: str
    unit: str
    field_name: str
    coords: str
    length_unit: str


@dataclass(frozen=True)
class Profile1D:
    """Extracted 1D radial or vertical profile ready for line plotting.

    Attributes
    ----------
    coord : ndarray
        1D float64 coordinate array.
    values : ndarray
        1D float64 profile values in ``unit``.
    coord_label : str
        Physical coordinate label including units.
    coord_unit : str
        Unit string of ``coord``.
    unit : str
        Pint unit string of ``values``.
    field_name : str
        Logical name of the extracted field.
    mode : str
        Reduction mode (e.g. ``'midplane'``, ``'volume_mean'``,
        ``'surface_density'``, ``'vertical'``).
    """

    coord: np.ndarray
    values: np.ndarray
    coord_label: str
    coord_unit: str
    unit: str
    field_name: str
    mode: str


def _unwrap_model(source: ModelLike) -> tuple["Model", Any]:
    """Return ``(model, rad_or_none)`` from a ``Model`` or ``RadModel``."""
    if hasattr(source, "model") and getattr(source, "model") is not None:
        model = source.model
        rad = source
    else:
        model = source
        rad = None
    if getattr(model, "mesh", None) is None:
        raise ValueError("Model must have a populated mesh before extracting slices or profiles")
    return model, rad


def resolve_field(source: ModelLike, field: FieldLike) -> tuple[Field, str]:
    """Resolve a field name or ``Field`` object from a ``Model`` or ``RadModel``.

    Lookup order for string keys:

    1. Explicit ``'dust:<key>'`` (e.g. ``'dust:density'``, ``'dust:bin_0'``,
       ``'dust:component_0'``).
    2. ``model.gas[field]``.
    3. ``model.dust['density']`` for ``'dust_density'``, or ``model.dust[field]``
       when present.
    4. Unregistered ``RadModel`` radiation fields (``'dust_temperature'``,
       ``'chi'``, or entries in ``rad.uv_products``).

    Parameters
    ----------
    source : Model or RadModel
        Data container holding mesh, gas, dust, or radiation fields.
    field : str or Field
        Field name or ``Field`` instance.

    Returns
    -------
    field_obj : Field
        Resolved ``Field`` object.
    field_name : str
        Canonical field name for labeling.

    Raises
    ------
    KeyError
        If a string field name cannot be found on ``source``.
    """
    model, rad = _unwrap_model(source)
    if isinstance(field, Field):
        return field, str(field.quantity)

    name = str(field).strip()
    dust = getattr(model, "dust", None)

    if name.startswith("dust:"):
        if dust is None:
            raise KeyError(f"Model has no dust submodel for field {name!r}")
        sub = name.removeprefix("dust:")
        if sub.startswith("component_"):
            comp_idx = int(sub.removeprefix("component_"))
            comp_fields = dust.component_density_fields()
            if comp_idx not in comp_fields:
                raise KeyError(f"Dust component {comp_idx} not found (available: {sorted(comp_fields)})")
            return comp_fields[comp_idx], name
        if sub == "density":
            return dust["density"], name
        if sub.startswith("bin_"):
            return dust[sub]["density"], name
        return dust[sub], name

    gas = getattr(model, "gas", None)
    if gas is not None and name in gas:
        return gas[name], name

    if dust is not None:
        if name == "dust_density" and getattr(dust, "nbin", 0) > 0:
            return dust["density"], name
        if name.startswith("bin_") and name in getattr(dust, "bins", {}):
            return dust[name]["density"], f"dust:{name}"
        if name in dust:
            entry = dust[name]
            if isinstance(entry, Field):
                return entry, name

    if rad is not None:
        if name == "dust_temperature" and getattr(rad, "dust_temperature", None) is not None:
            return (
                Field("dust_temperature", rad.dust_temperature, model.mesh.axis_names()),
                name,
            )
        if name == "chi" and getattr(rad, "chi", None) is not None:
            return Field("chi", rad.chi, model.mesh.axis_names()), name
        uv_products = getattr(rad, "uv_products", None) or {}
        if name in uv_products and uv_products[name] is not None:
            return Field(name, uv_products[name], model.mesh.axis_names()), name

    raise KeyError(f"Field {name!r} not found on model")


def _field_array_canonical(
    model: "Model",
    field_obj: Field,
    *,
    unit: str | None = None,
) -> tuple[np.ndarray, str]:
    """Return field data in canonical mesh axis order and requested Pint unit."""
    target_axes = model.mesh.axis_names()
    data = field_data_as_order(field_obj, target_axes)
    if isinstance(data, Quantity):
        converted = data.to(unit) if unit is not None else data
        unit_str = f"{converted.units:~}" if str(converted.units) != "dimensionless" else "dimensionless"
        return np.asarray(converted.magnitude, dtype=np.float64), unit_str
    if unit is not None:
        converted = Quantity(np.asarray(data, dtype=np.float64), unit)
        unit_str = f"{converted.units:~}" if str(converted.units) != "dimensionless" else "dimensionless"
        return np.asarray(converted.magnitude, dtype=np.float64), unit_str
    return np.asarray(data, dtype=np.float64), "dimensionless"


def _normalize_rz_coords(coords: CoordsLike) -> str:
    if isinstance(coords, tuple):
        if len(coords) != 2:
            raise ValueError(f"coords tuple must have length 2, got {coords!r}")
        key = f"{coords[0].strip().lower()}-{coords[1].strip().lower()}"
    else:
        key = str(coords).strip().lower().replace("_", "-")
    aliases = {
        "r-z": "R-z" if (isinstance(coords, str) and coords.strip().startswith("R")) or (isinstance(coords, tuple) and coords[0].strip() == "R") else "R-z",
        "r-z/r": "r-z/r",
        "r-z-over-r": "r-z/r",
        "log-spherical": "log-spherical",
        "log-r-log-z": "log-spherical",
    }
    # Distinguish ("R", "z/R") vs ("r", "z/r") explicitly by case on the second axis
    if isinstance(coords, tuple):
        a, b = coords[0].strip(), coords[1].strip()
        if a == "R" and b in ("z/R", "z_over_R"):
            return "R-z/R"
        if a == "R" and b == "z":
            return "R-z"
        if a.lower() == "r" and b.lower() in ("z/r", "z_over_r"):
            return "r-z/r"
        if a.lower() == "log_r" and b.lower() == "log_z":
            return "log-spherical"
    else:
        raw = str(coords).strip()
        if raw in ("R-z/R", "R_z/R", "R-z_over_R"):
            return "R-z/R"
        if raw in ("R-z", "R_z"):
            return "R-z"
        if raw in ("r-z/r", "r_z/r", "r-z_over_r"):
            return "r-z/r"
        if raw in ("log-spherical", "log_spherical"):
            return "log-spherical"
    if key in aliases:
        return aliases[key]
    raise ValueError(
        f"Unsupported coords={coords!r}. Expected one of 'R-z', 'r-z/r', 'R-z/R', or 'log-spherical'."
    )


def _project_spherical_rz(
    model: "Model",
    values_rt: np.ndarray,
    *,
    coords: CoordsLike,
    length_unit: str,
    unit: str,
    field_name: str,
    log_r_ref: float = 1.0,
) -> Slice2D:
    """Build a ``Slice2D`` on curved or rectilinear spherical ``(r, theta)`` grids."""
    proj = _normalize_rz_coords(coords)
    mesh = model.mesh
    r_c = np.asarray(mesh.centers("r").to(length_unit).magnitude, dtype=np.float64)
    r_e = np.asarray(mesh.edges("r").to(length_unit).magnitude, dtype=np.float64)
    t_c = np.asarray(mesh.centers("theta").to("radian").magnitude, dtype=np.float64)
    t_e = np.asarray(mesh.edges("theta").to("radian").magnitude, dtype=np.float64)

    vals = np.asarray(values_rt, dtype=np.float64)
    if vals.shape != (r_c.size, t_c.size):
        raise ValueError(f"Expected (nr, ntheta)={r_c.size, t_c.size}, got {vals.shape}")

    if proj == "R-z":
        rr_c, tt_c = np.meshgrid(r_c, t_c, indexing="ij")
        rr_e, tt_e = np.meshgrid(r_e, t_e, indexing="ij")
        return Slice2D(
            x=rr_c * np.sin(tt_c),
            y=rr_c * np.cos(tt_c),
            x_edges=rr_e * np.sin(tt_e),
            y_edges=rr_e * np.cos(tt_e),
            values=vals,
            x_label=f"R [{length_unit}]",
            y_label=f"z [{length_unit}]",
            unit=unit,
            field_name=field_name,
            coords=proj,
            length_unit=length_unit,
        )

    if proj == "r-z/r":
        y_e = np.cos(t_e)
        y_c = np.cos(t_c)
        if y_e[0] > y_e[-1]:
            y_e = y_e[::-1]
            y_c = y_c[::-1]
            vals = vals[:, ::-1]
        xx_c, yy_c = np.meshgrid(r_c, y_c, indexing="ij")
        return Slice2D(
            x=xx_c,
            y=yy_c,
            x_edges=r_e,
            y_edges=y_e,
            values=vals,
            x_label=f"r [{length_unit}]",
            y_label="z / r",
            unit=unit,
            field_name=field_name,
            coords=proj,
            length_unit=length_unit,
        )

    if proj == "R-z/R":
        sin_e = np.maximum(np.sin(t_e), 1.0e-12)
        sin_c = np.maximum(np.sin(t_c), 1.0e-12)
        z_over_r_e = np.cos(t_e) / sin_e
        z_over_r_c = np.cos(t_c) / sin_c
        t_e_use = t_e
        t_c_use = t_c
        if z_over_r_e[0] > z_over_r_e[-1]:
            z_over_r_e = z_over_r_e[::-1]
            z_over_r_c = z_over_r_c[::-1]
            t_e_use = t_e_use[::-1]
            t_c_use = t_c_use[::-1]
            vals = vals[:, ::-1]
        rr_c, tt_c = np.meshgrid(r_c, t_c_use, indexing="ij")
        rr_e, tt_e = np.meshgrid(r_e, t_e_use, indexing="ij")
        _, yy_c = np.meshgrid(r_c, z_over_r_c, indexing="ij")
        _, yy_e = np.meshgrid(r_e, z_over_r_e, indexing="ij")
        return Slice2D(
            x=rr_c * np.sin(tt_c),
            y=yy_c,
            x_edges=rr_e * np.sin(tt_e),
            y_edges=yy_e,
            values=vals,
            x_label=f"R [{length_unit}]",
            y_label="z / R",
            unit=unit,
            field_name=field_name,
            coords=proj,
            length_unit=length_unit,
        )

    # proj == "log-spherical"
    r_ref = float(log_r_ref)
    if not np.isfinite(r_ref) or r_ref <= 0.0:
        raise ValueError("log_r_ref must be finite and > 0")
    if np.any(r_e <= r_ref):
        raise ValueError(
            f"log-spherical projection requires all r_edges > log_r_ref ({r_ref} {length_unit}); "
            f"got min(r_edges)={float(np.min(r_e)):.4g} {length_unit}"
        )
    s_c = np.log10(r_c / r_ref)[:, None]
    s_e = np.log10(r_e / r_ref)[:, None]
    return Slice2D(
        x=s_c * np.sin(t_c)[None, :],
        y=s_c * np.cos(t_c)[None, :],
        x_edges=s_e * np.sin(t_e)[None, :],
        y_edges=s_e * np.cos(t_e)[None, :],
        values=vals,
        x_label=rf"$\log_{{10}}(r / \mathrm{{{length_unit}}}) \sin\theta$",
        y_label=rf"$\log_{{10}}(r / \mathrm{{{length_unit}}}) \cos\theta$",
        unit=unit,
        field_name=field_name,
        coords=proj,
        length_unit=length_unit,
    )


def phi_average(
    source: ModelLike,
    field: FieldLike,
    *,
    coords: CoordsLike = "R-z",
    length_unit: str = "au",
    unit: str | None = None,
    weight: FieldLike | np.ndarray | None = None,
    log_r_ref: float = 1.0,
) -> Slice2D:
    """Azimuthally average a 3D spherical field onto an ``(r, theta)`` projection.

    Parameters
    ----------
    source : Model or RadModel
        Spherical model or ``RadModel`` wrapper.
    field : str or Field
        Field name or ``Field`` instance.
    coords : {'R-z', 'r-z/r', 'R-z/R', 'log-spherical'}, optional
        Target 2D coordinate projection.
    length_unit : str, optional
        Pint unit for spatial axes (default: ``'au'``).
    unit : str, optional
        Pint unit to convert field values into. Defaults to the field's units.
    weight : str, Field, or ndarray, optional
        Optional non-negative weighting field (e.g. ``'density'`` for a
        mass-weighted azimuthal mean).
    log_r_ref : float, optional
        Reference radius in ``length_unit`` for ``coords='log-spherical'``.

    Returns
    -------
    Slice2D
        Extracted 2D azimuthal average.
    """
    model, _ = _unwrap_model(source)
    if model.mesh.coord_system != "spherical":
        raise ValueError(
            f"phi_average requires a spherical mesh, got {model.mesh.coord_system!r}"
        )
    field_obj, field_name = resolve_field(source, field)
    arr, unit_str = _field_array_canonical(model, field_obj, unit=unit)

    if weight is None:
        reduced = np.nanmean(arr, axis=2)
    else:
        if isinstance(weight, (str, Field)):
            w_field, _ = resolve_field(source, weight)
            w_arr, _ = _field_array_canonical(model, w_field)
        else:
            w_arr = np.asarray(weight, dtype=np.float64)
        if w_arr.shape != arr.shape:
            raise ValueError(f"Weight shape {w_arr.shape} does not match field shape {arr.shape}")
        valid = np.isfinite(arr) & np.isfinite(w_arr) & (w_arr > 0.0)
        num = np.sum(np.where(valid, arr * w_arr, 0.0), axis=2)
        den = np.sum(np.where(valid, w_arr, 0.0), axis=2)
        reduced = np.divide(
            num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0.0
        )

    return _project_spherical_rz(
        model,
        reduced,
        coords=coords,
        length_unit=length_unit,
        unit=unit_str,
        field_name=field_name,
        log_r_ref=log_r_ref,
    )


def slice_phi(
    source: ModelLike,
    field: FieldLike,
    *,
    phi: float | Quantity = 0.0,
    coords: CoordsLike = "R-z",
    length_unit: str = "au",
    unit: str | None = None,
    log_r_ref: float = 1.0,
) -> Slice2D:
    """Extract a single azimuthal slice of a 3D spherical field.

    Parameters
    ----------
    source : Model or RadModel
        Spherical model or ``RadModel`` wrapper.
    field : str or Field
        Field name or ``Field`` instance.
    phi : float or Quantity, optional
        Target azimuth (radians if plain float, or Pint angle ``Quantity``).
    coords : {'R-z', 'r-z/r', 'R-z/R', 'log-spherical'}, optional
        Target 2D coordinate projection.
    length_unit : str, optional
        Pint unit for spatial axes (default: ``'au'``).
    unit : str, optional
        Pint unit to convert field values into.
    log_r_ref : float, optional
        Reference radius in ``length_unit`` for ``coords='log-spherical'``.

    Returns
    -------
    Slice2D
        Extracted 2D azimuthal slice.
    """
    model, _ = _unwrap_model(source)
    if model.mesh.coord_system != "spherical":
        raise ValueError(
            f"slice_phi requires a spherical mesh, got {model.mesh.coord_system!r}"
        )
    field_obj, field_name = resolve_field(source, field)
    arr, unit_str = _field_array_canonical(model, field_obj, unit=unit)

    phi_rad = float(phi.to("radian").magnitude) if isinstance(phi, Quantity) else float(phi)
    phi_centers = np.asarray(model.mesh.centers("phi").to("radian").magnitude, dtype=np.float64)
    # Periodic angular distance
    delta = np.angle(np.exp(1j * (phi_centers - phi_rad)))
    iphi = int(np.argmin(np.abs(delta)))

    return _project_spherical_rz(
        model,
        arr[:, :, iphi],
        coords=coords,
        length_unit=length_unit,
        unit=unit_str,
        field_name=field_name,
        log_r_ref=log_r_ref,
    )


def slice_cartesian(
    source: ModelLike,
    field: FieldLike,
    *,
    plane: str = "xy",
    coord: float | Quantity = 0.0,
    length_unit: str = "au",
    unit: str | None = None,
) -> Slice2D:
    """Extract a rectilinear 2D slice from a Cartesian mesh.

    Parameters
    ----------
    source : Model or RadModel
        Cartesian model or ``RadModel`` wrapper.
    field : str or Field
        Field name or ``Field`` instance.
    plane : {'xy', 'xz', 'yz'}, optional
        Slice plane (default: ``'xy'``).
    coord : float or Quantity, optional
        Coordinate along the normal axis (in ``length_unit`` if float).
    length_unit : str, optional
        Pint unit for spatial axes (default: ``'au'``).
    unit : str, optional
        Pint unit to convert field values into.

    Returns
    -------
    Slice2D
        Extracted Cartesian 2D slice.
    """
    model, _ = _unwrap_model(source)
    if model.mesh.coord_system != "cartesian":
        raise ValueError(
            f"slice_cartesian requires a cartesian mesh, got {model.mesh.coord_system!r}"
        )
    plane_norm = str(plane).strip().lower()
    plane_map = {
        "xy": ("x", "y", "z", 2),
        "xz": ("x", "z", "y", 1),
        "yz": ("y", "z", "x", 0),
    }
    if plane_norm not in plane_map:
        raise ValueError(f"Unsupported Cartesian plane {plane!r}; expected 'xy', 'xz', or 'yz'")

    ax_x, ax_y, ax_n, normal_idx = plane_map[plane_norm]
    field_obj, field_name = resolve_field(source, field)
    arr, unit_str = _field_array_canonical(model, field_obj, unit=unit)

    coord_val = (
        float(coord.to(length_unit).magnitude) if isinstance(coord, Quantity) else float(coord)
    )
    n_centers = np.asarray(model.mesh.centers(ax_n).to(length_unit).magnitude, dtype=np.float64)
    idx = int(np.argmin(np.abs(n_centers - coord_val)))
    values = np.take(arr, idx, axis=normal_idx)

    x_c = np.asarray(model.mesh.centers(ax_x).to(length_unit).magnitude, dtype=np.float64)
    y_c = np.asarray(model.mesh.centers(ax_y).to(length_unit).magnitude, dtype=np.float64)
    x_e = np.asarray(model.mesh.edges(ax_x).to(length_unit).magnitude, dtype=np.float64)
    y_e = np.asarray(model.mesh.edges(ax_y).to(length_unit).magnitude, dtype=np.float64)
    xx_c, yy_c = np.meshgrid(x_c, y_c, indexing="ij")

    return Slice2D(
        x=xx_c,
        y=yy_c,
        x_edges=x_e,
        y_edges=y_e,
        values=np.asarray(values, dtype=np.float64),
        x_label=f"{ax_x} [{length_unit}]",
        y_label=f"{ax_y} [{length_unit}]",
        unit=unit_str,
        field_name=field_name,
        coords=plane_norm,
        length_unit=length_unit,
    )


def midplane_slice(
    source: ModelLike,
    field: FieldLike,
    *,
    theta_half_width: float | Quantity | None = None,
    length_unit: str = "au",
    unit: str | None = None,
) -> Slice2D:
    """Extract an equatorial/midplane ``(x, y)`` slice from a spherical or Cartesian model.

    Parameters
    ----------
    source : Model or RadModel
        Spherical or Cartesian model or ``RadModel`` wrapper.
    field : str or Field
        Field name or ``Field`` instance.
    theta_half_width : float or Quantity, optional
        For spherical meshes, average over cells with
        ``|theta - pi/2| <= theta_half_width`` (radians if float). If ``None``,
        selects the single polar cell closest to ``pi/2``.
    length_unit : str, optional
        Pint unit for spatial axes (default: ``'au'``).
    unit : str, optional
        Pint unit to convert field values into.

    Returns
    -------
    Slice2D
        Midplane ``(x, y)`` slice with exact curved polar edges for spherical
        meshes or rectilinear edges for Cartesian meshes.
    """
    model, _ = _unwrap_model(source)
    if model.mesh.coord_system == "cartesian":
        return slice_cartesian(
            source, field, plane="xy", coord=0.0, length_unit=length_unit, unit=unit
        )
    if model.mesh.coord_system != "spherical":
        raise ValueError(
            f"midplane_slice supports spherical or cartesian meshes, got {model.mesh.coord_system!r}"
        )

    field_obj, field_name = resolve_field(source, field)
    arr, unit_str = _field_array_canonical(model, field_obj, unit=unit)

    mesh = model.mesh
    r_c = np.asarray(mesh.centers("r").to(length_unit).magnitude, dtype=np.float64)
    r_e = np.asarray(mesh.edges("r").to(length_unit).magnitude, dtype=np.float64)
    theta_c = np.asarray(mesh.centers("theta").to("radian").magnitude, dtype=np.float64)
    phi_c = np.asarray(mesh.centers("phi").to("radian").magnitude, dtype=np.float64)
    phi_e = np.asarray(mesh.edges("phi").to("radian").magnitude, dtype=np.float64)

    if theta_half_width is None:
        it_mid = int(np.argmin(np.abs(theta_c - 0.5 * np.pi)))
        values = arr[:, it_mid, :]
    else:
        hw_rad = (
            float(theta_half_width.to("radian").magnitude)
            if isinstance(theta_half_width, Quantity)
            else float(theta_half_width)
        )
        if not np.isfinite(hw_rad) or hw_rad <= 0.0:
            raise ValueError("theta_half_width must be finite and > 0")
        mask = np.abs(theta_c - 0.5 * np.pi) <= hw_rad
        if not np.any(mask):
            it_mid = int(np.argmin(np.abs(theta_c - 0.5 * np.pi)))
            values = arr[:, it_mid, :]
        else:
            values = np.nanmean(arr[:, mask, :], axis=1)

    rr_c, pp_c = np.meshgrid(r_c, phi_c, indexing="ij")
    rr_e, pp_e = np.meshgrid(r_e, phi_e, indexing="ij")
    return Slice2D(
        x=rr_c * np.cos(pp_c),
        y=rr_c * np.sin(pp_c),
        x_edges=rr_e * np.cos(pp_e),
        y_edges=rr_e * np.sin(pp_e),
        values=np.asarray(values, dtype=np.float64),
        x_label=f"x [{length_unit}]",
        y_label=f"y [{length_unit}]",
        unit=unit_str,
        field_name=field_name,
        coords="xy",
        length_unit=length_unit,
    )


def radial_profile(
    source: ModelLike,
    field: FieldLike,
    *,
    mode: str = "midplane",
    length_unit: str = "au",
    unit: str | None = None,
) -> Profile1D:
    """Compute a 1D radial profile from a 3D spherical model.

    Parameters
    ----------
    source : Model or RadModel
        Spherical model or ``RadModel`` wrapper.
    field : str or Field
        Field name or ``Field`` instance.
    mode : {'midplane', 'volume_mean', 'surface_density'}, optional
        Radial reduction mode:

        - ``'midplane'``: azimuthal average at the polar cell closest to ``pi/2``.
        - ``'volume_mean'``: cell-volume-weighted spherical shell mean.
        - ``'surface_density'``: polar integral ``sum(field * r * dtheta)``
          averaged over azimuth (multiplies the field's unit by length).
    length_unit : str, optional
        Pint unit for the radial axis (default: ``'au'``).
    unit : str, optional
        Pint unit to convert profile values into.

    Returns
    -------
    Profile1D
        Extracted 1D radial profile.
    """
    model, _ = _unwrap_model(source)
    if model.mesh.coord_system != "spherical":
        raise ValueError(
            f"radial_profile requires a spherical mesh, got {model.mesh.coord_system!r}"
        )

    mode_norm = str(mode).strip().lower()
    field_obj, field_name = resolve_field(source, field)
    mesh = model.mesh
    r_vals = np.asarray(mesh.centers("r").to(length_unit).magnitude, dtype=np.float64)

    if mode_norm == "midplane":
        arr, unit_str = _field_array_canonical(model, field_obj, unit=unit)
        theta_c = np.asarray(mesh.centers("theta").to("radian").magnitude, dtype=np.float64)
        it_mid = int(np.argmin(np.abs(theta_c - 0.5 * np.pi)))
        prof = np.nanmean(arr[:, it_mid, :], axis=1)
        return Profile1D(
            coord=r_vals,
            values=np.asarray(prof, dtype=np.float64),
            coord_label=f"r [{length_unit}]",
            coord_unit=length_unit,
            unit=unit_str,
            field_name=field_name,
            mode=mode_norm,
        )

    if mode_norm == "volume_mean":
        arr, unit_str = _field_array_canonical(model, field_obj, unit=unit)
        dV = compute_cell_volumes(model)
        valid = np.isfinite(arr) & np.isfinite(dV) & (dV > 0.0)
        num = np.sum(np.where(valid, arr * dV, 0.0), axis=(1, 2))
        den = np.sum(np.where(valid, dV, 0.0), axis=(1, 2))
        prof = np.divide(
            num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0.0
        )
        return Profile1D(
            coord=r_vals,
            values=np.asarray(prof, dtype=np.float64),
            coord_label=f"r [{length_unit}]",
            coord_unit=length_unit,
            unit=unit_str,
            field_name=field_name,
            mode=mode_norm,
        )

    if mode_norm == "surface_density":
        data_q = field_data_as_order(field_obj, mesh.axis_names())
        if not isinstance(data_q, Quantity):
            data_q = Quantity(np.asarray(data_q, dtype=np.float64), "dimensionless")
        r_c_q = mesh.centers("r").to("cm")
        dtheta = np.abs(np.diff(mesh.edges("theta").to("radian").magnitude))
        # Integrate over theta at each (r, phi) then average over phi
        ds_cm = r_c_q.magnitude[:, None, None] * dtheta[None, :, None]
        phi_mean_integral = np.nanmean(
            np.nansum(np.asarray(data_q.magnitude, dtype=np.float64) * ds_cm, axis=1),
            axis=1,
        )
        sigma_q = Quantity(phi_mean_integral, data_q.units * Quantity(1.0, "cm").units)
        if unit is not None:
            sigma_q = sigma_q.to(unit)
        else:
            sigma_q = sigma_q.to_compact() if str(sigma_q.units) == "dimensionless" else sigma_q.to_base_units()
        unit_str = (
            f"{sigma_q.units:~}" if str(sigma_q.units) != "dimensionless" else "dimensionless"
        )
        return Profile1D(
            coord=r_vals,
            values=np.asarray(sigma_q.magnitude, dtype=np.float64),
            coord_label=f"r [{length_unit}]",
            coord_unit=length_unit,
            unit=unit_str,
            field_name=field_name,
            mode=mode_norm,
        )

    raise ValueError(
        f"Unsupported radial_profile mode={mode!r}; expected 'midplane', 'volume_mean', or 'surface_density'"
    )


def vertical_profile(
    source: ModelLike,
    field: FieldLike,
    *,
    radius: float | Quantity,
    phi: float | Quantity | None = None,
    z_coords: str = "z/R",
    length_unit: str = "au",
    unit: str | None = None,
) -> Profile1D:
    """Interpolate a spherical field along a vertical cut at fixed cylindrical ``R``.

    Parameters
    ----------
    source : Model or RadModel
        Spherical model or ``RadModel`` wrapper.
    field : str or Field
        Field name or ``Field`` instance.
    radius : float or Quantity
        Target cylindrical radius ``R`` (in ``length_unit`` if plain float).
    phi : float or Quantity, optional
        If provided, sample at the single azimuth closest to ``phi``; otherwise
        use the azimuthal average.
    z_coords : {'z/R', 'z'}, optional
        Vertical coordinate axis (default: ``'z/R'``).
    length_unit : str, optional
        Pint unit for ``radius`` and ``z`` (default: ``'au'``).
    unit : str, optional
        Pint unit to convert profile values into.

    Returns
    -------
    Profile1D
        Vertical profile sorted in ascending vertical coordinate.
    """
    model, _ = _unwrap_model(source)
    if model.mesh.coord_system != "spherical":
        raise ValueError(
            f"vertical_profile requires a spherical mesh, got {model.mesh.coord_system!r}"
        )

    radius_val = (
        float(radius.to(length_unit).magnitude)
        if isinstance(radius, Quantity)
        else float(radius)
    )
    if not np.isfinite(radius_val) or radius_val <= 0.0:
        raise ValueError("radius must be finite and > 0")

    z_norm = str(z_coords).strip()
    if z_norm not in ("z/R", "z"):
        raise ValueError(f"Unsupported z_coords={z_coords!r}; expected 'z/R' or 'z'")

    if phi is None:
        slc = phi_average(source, field, coords="R-z", length_unit=length_unit, unit=unit)
    else:
        slc = slice_phi(source, field, phi=phi, coords="R-z", length_unit=length_unit, unit=unit)

    mesh = model.mesh
    r_centers = np.asarray(mesh.centers("r").to(length_unit).magnitude, dtype=np.float64)
    theta_centers = np.asarray(mesh.centers("theta").to("radian").magnitude, dtype=np.float64)
    sin_t = np.sin(theta_centers)
    cos_t = np.cos(theta_centers)

    with np.errstate(divide="ignore", invalid="ignore"):
        target_r = np.where(sin_t > 0.0, radius_val / sin_t, np.nan)
        z_over_R = np.where(sin_t > 0.0, cos_t / sin_t, np.nan)

    profile = np.full(theta_centers.shape, np.nan, dtype=np.float64)
    for it, r_t in enumerate(target_r):
        if not np.isfinite(r_t):
            continue
        col = slc.values[:, it]
        valid = np.isfinite(col)
        if np.count_nonzero(valid) < 2:
            continue
        r_valid = r_centers[valid]
        if r_t < r_valid[0] or r_t > r_valid[-1]:
            continue
        profile[it] = float(np.interp(r_t, r_valid, col[valid]))

    if z_norm == "z/R":
        coord = z_over_R
        coord_label = "z / R"
        coord_unit = "dimensionless"
    else:
        coord = z_over_R * radius_val
        coord_label = f"z [{length_unit}]"
        coord_unit = length_unit

    order = np.argsort(coord)
    return Profile1D(
        coord=np.asarray(coord[order], dtype=np.float64),
        values=np.asarray(profile[order], dtype=np.float64),
        coord_label=coord_label,
        coord_unit=coord_unit,
        unit=slc.unit,
        field_name=slc.field_name,
        mode="vertical",
    )
