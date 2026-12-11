from __future__ import annotations

from pathlib import Path

from .config import SpeciesLineConfig, normalize_collider_name


def lines_inp_content(species_config: SpeciesLineConfig) -> str:
    """Return the single-species RADMC-3D ``lines.inp`` content."""

    species = str(species_config.species).strip().lower()
    colliders = [normalize_collider_name(c) for c in species_config.colliders]
    lines = [
        "2",
        "1",
        f"{species}    leiden    0    0    {len(colliders)}",
        *colliders,
    ]
    return "\n".join(lines) + "\n"


def write_lines_inp(path: str | Path, species_config: SpeciesLineConfig) -> Path:
    """Write a single-species RADMC-3D ``lines.inp`` file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lines_inp_content(species_config))
    return path
