"""Shared colormaps, field-family defaults, and axis/colorbar label formatting."""

from __future__ import annotations

from dataclasses import dataclass

from .scales import DEFAULT_LOG10_FLOOR, DEFAULT_LOG10_MAX_DECADES


TEMPERATURE_CMAP_NAME = "temperature_blue_cyan_green_yellow_red"
_TEMPERATURE_COLORS = ("#061a8a", "#00d5ff", "#18a84f", "#ffe600", "#d7191c")


@dataclass(frozen=True)
class FieldStyle:
    """Default display metadata for one physical field family.

    Attributes
    ----------
    label : str
        Concise physical symbol/label (mathtext-safe).
    cmap : str
        Default Matplotlib colormap name (or ``"temperature"`` for the
        DiskBridge/PRIZMO blue-cyan-green-yellow-red temperature map).
    log10 : bool
        Whether the field is normally plotted on a base-10 log scale.
    max_decades : float
        Default maximum dynamic range in dex when ``log10=True``.
    floor : float
        Default positive display floor when ``log10=True``.
    """

    label: str
    cmap: str = "viridis"
    log10: bool = True
    max_decades: float = DEFAULT_LOG10_MAX_DECADES
    floor: float = DEFAULT_LOG10_FLOOR


_EXACT_FIELD_STYLES: dict[str, FieldStyle] = {
    "density": FieldStyle(
        label=r"$\rho_{\mathrm{gas}}$",
        cmap="magma",
        log10=True,
        max_decades=8.0,
        floor=1.0e-30,
    ),
    "surface_density": FieldStyle(
        label=r"$\Sigma_{\mathrm{gas}}$",
        cmap="magma",
        log10=True,
        max_decades=6.0,
        floor=1.0e-12,
    ),
    "nH": FieldStyle(
        label=r"$n_{\mathrm{H}}$",
        cmap="magma",
        log10=True,
        max_decades=8.0,
        floor=1.0e-6,
    ),
    "dust_density": FieldStyle(
        label=r"$\rho_{\mathrm{dust}}$",
        cmap="magma",
        log10=True,
        max_decades=8.0,
        floor=1.0e-32,
    ),
    "dust_to_gas": FieldStyle(
        label=r"$\rho_{\mathrm{dust}} / \rho_{\mathrm{gas}}$",
        cmap="viridis",
        log10=True,
        max_decades=6.0,
        floor=1.0e-12,
    ),
    "temperature": FieldStyle(
        label=r"$T$",
        cmap="temperature",
        log10=True,
        max_decades=4.0,
        floor=1.0,
    ),
    "gas_temperature": FieldStyle(
        label=r"$T_{\mathrm{gas}}$",
        cmap="temperature",
        log10=True,
        max_decades=4.0,
        floor=1.0,
    ),
    "dust_temperature": FieldStyle(
        label=r"$T_{\mathrm{dust}}$",
        cmap="temperature",
        log10=True,
        max_decades=4.0,
        floor=1.0,
    ),
    "chi": FieldStyle(
        label=r"$\chi_{\mathrm{UV}}$",
        cmap="inferno",
        log10=True,
        max_decades=8.0,
        floor=1.0e-12,
    ),
    "chi_broad": FieldStyle(
        label=r"$\chi_{\mathrm{UV}}$",
        cmap="inferno",
        log10=True,
        max_decades=8.0,
        floor=1.0e-12,
    ),
    "chi_eff": FieldStyle(
        label=r"$\chi_{\mathrm{eff}}$",
        cmap="inferno",
        log10=True,
        max_decades=8.0,
        floor=1.0e-12,
    ),
    "disk_weight": FieldStyle(
        label=r"$w_{\mathrm{disc}}$",
        cmap="viridis",
        log10=False,
    ),
    "disk_mask": FieldStyle(
        label="disc mask",
        cmap="viridis",
        log10=False,
    ),
}

_SPECIES_LATEX: dict[str, str] = {
    "h": r"\mathrm{H}",
    "h2": r"\mathrm{H}_2",
    "h+": r"\mathrm{H}^{+}",
    "hplus": r"\mathrm{H}^{+}",
    "h2+": r"\mathrm{H}_2^{+}",
    "h2plus": r"\mathrm{H}_2^{+}",
    "h3+": r"\mathrm{H}_3^{+}",
    "h3plus": r"\mathrm{H}_3^{+}",
    "co": r"\mathrm{CO}",
    "co_ice": r"\mathrm{CO}_{\mathrm{ice}}",
    "c": r"\mathrm{C}",
    "catom": r"\mathrm{C}",
    "c+": r"\mathrm{C}^{+}",
    "cplus": r"\mathrm{C}^{+}",
    "chx": r"\mathrm{CH}_x",
    "hco+": r"\mathrm{HCO}^{+}",
    "hcoplus": r"\mathrm{HCO}^{+}",
    "o": r"\mathrm{O}",
    "o+": r"\mathrm{O}^{+}",
    "oplus": r"\mathrm{O}^{+}",
    "ohx": r"\mathrm{OH}_x",
    "e": r"\mathrm{e}^{-}",
    "he": r"\mathrm{He}",
    "he+": r"\mathrm{He}^{+}",
}


def temperature_cmap():
    """Return the established DiskBridge/PRIZMO temperature colormap.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Perceptually ordered blue-cyan-green-yellow-red colormap.
    """
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        TEMPERATURE_CMAP_NAME,
        list(_TEMPERATURE_COLORS),
    )


def resolve_cmap(cmap):
    """Resolve a colormap name or object, handling ``'temperature'`` aliases.

    Parameters
    ----------
    cmap : str or matplotlib.colors.Colormap
        Matplotlib colormap name, ``'temperature'``,
        ``'temperature_blue_cyan_green_yellow_red'``, or a ``Colormap`` object.

    Returns
    -------
    matplotlib.colors.Colormap
        Resolved colormap instance.
    """
    from matplotlib import colormaps

    if not isinstance(cmap, str):
        return cmap
    key = cmap.strip()
    if key in ("temperature", "diskbridge_temperature", TEMPERATURE_CMAP_NAME):
        return temperature_cmap()
    return colormaps[key]


def _species_label(species: str) -> str:
    low = species.strip().lower()
    return _SPECIES_LATEX.get(low, rf"\mathrm{{{species}}}")


def field_style(name: str) -> FieldStyle:
    """Return sensible display defaults for a DiskBridge field name.

    Parameters
    ----------
    name : str
        Field name (e.g. ``'density'``, ``'gas_temperature'``,
        ``'abundance_co'``, ``'number_density_co'``, ``'G_CO_diss'``).

    Returns
    -------
    FieldStyle
        Default label, colormap, and scaling hints.
    """
    key = str(name).strip()
    if key in _EXACT_FIELD_STYLES:
        return _EXACT_FIELD_STYLES[key]
    if key.startswith("dust:"):
        sub = key.removeprefix("dust:")
        if sub in ("density", "total"):
            return _EXACT_FIELD_STYLES["dust_density"]
        return FieldStyle(
            label=rf"$\rho_{{\mathrm{{dust}}}}({sub})$",
            cmap="magma",
            log10=True,
            max_decades=8.0,
            floor=1.0e-32,
        )
    if key.startswith("abundance_"):
        sp = _species_label(key.removeprefix("abundance_"))
        return FieldStyle(
            label=rf"$n({sp}) / n_{{\mathrm{{H}}}}$",
            cmap="turbo",
            log10=True,
            max_decades=6.0,
            floor=1.0e-16,
        )
    if key.startswith("number_density_"):
        sp = _species_label(key.removeprefix("number_density_"))
        return FieldStyle(
            label=rf"$n({sp})$",
            cmap="magma",
            log10=True,
            max_decades=8.0,
            floor=1.0e-12,
        )
    if key.startswith(("G_", "chi_")):
        return FieldStyle(
            label=key.replace("_", " "),
            cmap="inferno",
            log10=True,
            max_decades=8.0,
            floor=1.0e-12,
        )
    if key.startswith("theta_"):
        sp = _species_label(key.removeprefix("theta_"))
        return FieldStyle(
            label=rf"$\Theta({sp})$",
            cmap="viridis",
            log10=True,
            max_decades=6.0,
            floor=1.0e-8,
        )
    if "temperature" in key.lower():
        return FieldStyle(
            label=key.replace("_", " "),
            cmap="temperature",
            log10=True,
            max_decades=4.0,
            floor=1.0,
        )
    if key.startswith(("velocity_", "v_")):
        return FieldStyle(
            label=key.replace("_", " "),
            cmap="RdBu_r",
            log10=False,
        )
    return FieldStyle(label=key.replace("_", " "), cmap="viridis", log10=True)


def format_colorbar_label(
    field_name: str,
    unit: str,
    *,
    log10: bool = False,
    style: FieldStyle | None = None,
) -> str:
    """Format a physical colorbar or y-axis label with units.

    Parameters
    ----------
    field_name : str
        Field name.
    unit : str
        Display unit string (e.g. ``'g/cm^3'``, ``'K'``, ``'dimensionless'``).
    log10 : bool, optional
        Whether displayed values are ``log10`` of the physical quantity.
    style : FieldStyle, optional
        Pre-resolved field style.

    Returns
    -------
    str
        Human-readable label including units when non-dimensionless.
    """
    resolved = style if style is not None else field_style(field_name)
    base = resolved.label
    unit_clean = str(unit).strip()
    is_dimless = unit_clean in ("", "dimensionless", "1")
    if log10:
        if is_dimless:
            return f"log10({base})"
        return f"log10({base}) [{unit_clean}]"
    if is_dimless:
        return base
    return f"{base} [{unit_clean}]"
