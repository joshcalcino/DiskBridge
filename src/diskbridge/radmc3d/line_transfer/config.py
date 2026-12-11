from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from diskbridge.radmc3d.colliders import gow17_lamda_colliders


H2OPRMode = Literal["fixed_3_to_1"]
ColliderPolicy = Literal["gow17_lamda"]


_COLLIDER_ALIASES = {
    "h": "h",
    "h-atom": "h",
    "e": "e",
    "e-": "e",
    "electron": "e",
    "h+": "h+",
    "hp": "h+",
    "hplus": "h+",
    "he": "he",
    "h2": "h2",
    "p-h2": "p-h2",
    "ph2": "p-h2",
    "para-h2": "p-h2",
    "o-h2": "o-h2",
    "oh2": "o-h2",
    "ortho-h2": "o-h2",
}


def normalize_collider_name(name: str) -> str:
    """Return the RADMC-3D collider label used by DiskBridge."""

    key = str(name).strip().lower().replace("_", "-")
    return _COLLIDER_ALIASES.get(key, key)


@dataclass(frozen=True)
class SpeciesLineConfig:
    """Line-transfer settings for one emitting species."""

    species: str
    line_mode: int = 3
    colliders: list[str] = field(default_factory=list)
    transition: int | None = None
    collider_policy: ColliderPolicy = "gow17_lamda"

    def __post_init__(self) -> None:
        """Require the single strict GOW17/LAMDA collider policy."""

        species = str(self.species).lower().strip()
        object.__setattr__(self, "species", species)
        if self.collider_policy != "gow17_lamda":
            raise ValueError("Only collider_policy='gow17_lamda' is supported")

        if abs(int(self.line_mode)) not in {3, 4}:
            if self.colliders:
                raise ValueError("LTE line modes must not specify non-LTE colliders")
            return

        expected = gow17_lamda_colliders(species)
        requested = [normalize_collider_name(c) for c in self.colliders]
        if not requested:
            object.__setattr__(self, "colliders", expected)
            return
        if requested != expected:
            raise ValueError(
                "Non-LTE GOW17 line transfer supports only the strict "
                f"GOW17/LAMDA collider order for {species}: {expected}; "
                f"got {requested}."
            )
        object.__setattr__(self, "colliders", expected)


@dataclass(frozen=True)
class NonLTELineTransferConfig:
    """Configuration for staged RADMC-3D non-LTE line-transfer runs.

    Parameters
    ----------
    use_gow17_tgas : bool, optional
        If True (default), stage and read GOW17 ``gas_temperature.binp`` with
        ``tgas_eq_tdust = 0``.
    tgas_eq_tdust : bool or None, optional
        RADMC-3D ``tgas_eq_tdust`` toggle. Defaults to ``not use_gow17_tgas``;
        setting a value equal to ``use_gow17_tgas`` raises ``ValueError``.
    """

    use_gow17_tgas: bool = True
    tgas_eq_tdust: bool | None = None
    require_gas_velocity: bool = True
    h2_opr_mode: H2OPRMode = "fixed_3_to_1"
    lines_nonlte_maxiter: int = 300
    lines_nonlte_convcrit: float = 1.0e-4
    lines_slowlvg_as_alternative: bool = False
    incl_dust: int = 1
    itempdecoup: int = 1
    rto_style: int = 3
    line_tgas_min_K: float = 2.0
    line_tgas_max_K: float = 2999.0

    def __post_init__(self) -> None:
        """Keep ``use_gow17_tgas`` and ``tgas_eq_tdust`` mutually exclusive."""

        use_gow17 = bool(self.use_gow17_tgas)
        object.__setattr__(self, "use_gow17_tgas", use_gow17)
        if self.tgas_eq_tdust is None:
            object.__setattr__(self, "tgas_eq_tdust", not use_gow17)
        else:
            tgas_eq = bool(self.tgas_eq_tdust)
            if tgas_eq == use_gow17:
                raise ValueError(
                    "NonLTELineTransferConfig: use_gow17_tgas and "
                    "tgas_eq_tdust are mutually exclusive"
                )
            object.__setattr__(self, "tgas_eq_tdust", tgas_eq)
