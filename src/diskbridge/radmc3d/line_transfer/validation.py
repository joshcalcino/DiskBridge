from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import NonLTELineTransferConfig, SpeciesLineConfig
from .lines_inp import lines_inp_content, normalize_collider_name
from diskbridge.radmc3d.colliders import assert_lamda_collision_order, gow17_lamda_colliders
from diskbridge.radmc3d.data import (
    read_amr_grid_cell_count,
    read_levelpop_dat,
    read_radmc_binp_field,
)
from diskbridge.radmc3d.utils import parse_radmc3d_inp, update_key_value_file
from diskbridge.utils import sha256_file


def _inputs_dir(work_dir: Path) -> Path:
    candidate = work_dir / "radmc3d_inputs"
    return candidate if candidate.exists() else work_dir


def _outputs_dir(work_dir: Path) -> Path:
    candidate = work_dir / "radmc3d_outputs"
    return candidate if candidate.exists() else work_dir


def write_line_radmc3d_inp(
    path: str | Path,
    *,
    line_mode: int,
    config: NonLTELineTransferConfig,
) -> Path:
    """Write or update RADMC-3D settings for a staged line-transfer run."""

    line_mode = int(line_mode)
    if abs(line_mode) == 50 and config.tgas_eq_tdust:
        raise ValueError(
            "External-population runs (|lines_mode| == 50) require "
            "tgas_eq_tdust=False (use_gow17_tgas=True)"
        )
    settings = {
        "incl_dust": str(int(config.incl_dust)),
        "incl_lines": "1",
        "lines_mode": str(line_mode),
        "tgas_eq_tdust": "1" if config.tgas_eq_tdust else "0",
        "itempdecoup": str(int(config.itempdecoup)),
        "rto_style": str(int(config.rto_style)),
        "lines_nonlte_maxiter": str(int(config.lines_nonlte_maxiter)),
        "lines_nonlte_convcrit": f"{float(config.lines_nonlte_convcrit):.6g}",
        "lines_slowlvg_as_alternative": "1" if config.lines_slowlvg_as_alternative else "0",
    }
    return update_key_value_file(path, settings)


def ensure_gas_temperature_for_nonlte(
    work_dir: str | Path,
    radmc3d_settings: dict[str, str],
    *,
    use_gow17_tgas: bool = True,
) -> Path | None:
    """Require GOW17 gas temperature for non-LTE runs when configured."""

    if not use_gow17_tgas:
        return None
    inp = _inputs_dir(Path(work_dir))
    path = inp / "gas_temperature.binp"
    if not path.exists():
        raise FileNotFoundError(
            "Non-LTE line transfer with use_gow17_tgas=True requires "
            "gas_temperature.binp in the staged RADMC-3D input directory."
        )
    if str(radmc3d_settings.get("tgas_eq_tdust", "0")).strip() == "1":
        raise ValueError(
            "Non-LTE GOW17 run is configured with tgas_eq_tdust=1. "
            "Set tgas_eq_tdust=0 so RADMC-3D reads gas_temperature.*."
        )
    return path


def _grid_cell_count(amr_grid: Path) -> int | None:
    if not amr_grid.exists():
        return None
    return read_amr_grid_cell_count(amr_grid)


def check_radmc_binp_file(
    path: str | Path,
    *,
    expected_ncells: int | None,
    components: int,
    nonnegative: bool = False,
    positive: bool = False,
) -> np.ndarray:
    path = Path(path)
    values, ncells = read_radmc_binp_field(path, components=components)
    if ncells is not None and expected_ncells is not None and ncells != expected_ncells:
        raise ValueError(f"{path.name} has {ncells} cells, expected {expected_ncells}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path.name} contains non-finite values")
    if nonnegative and np.any(values < 0.0):
        raise ValueError(f"{path.name} contains negative values")
    if positive and np.any(values <= 0.0):
        raise ValueError(f"{path.name} contains non-positive values")
    return values


def _check_required(path: Path, message: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(message)
    return path


def _density_path(inp: Path, species: str) -> Path | None:
    species = str(species).lower()
    path = inp / f"numberdens_{species}.binp"
    return path if path.exists() else None


def validate_line_run(
    work_dir: str | Path,
    config: NonLTELineTransferConfig,
    species_config: SpeciesLineConfig,
) -> dict:
    """Validate a staged single-species non-LTE line-transfer directory."""

    work = Path(work_dir)
    inp = _inputs_dir(work)
    out = _outputs_dir(work)
    species = str(species_config.species).lower()
    colliders = [normalize_collider_name(c) for c in species_config.colliders]
    if abs(int(species_config.line_mode)) in {3, 4}:
        expected_colliders = gow17_lamda_colliders(species)
        if colliders != expected_colliders:
            raise ValueError(
                "Non-LTE GOW17 line transfer supports only the strict "
                f"GOW17/LAMDA collider order for {species}: {expected_colliders}; "
                f"got {colliders}."
            )

    radmc3d_inp = _check_required(inp / "radmc3d.inp", "Missing radmc3d.inp")
    settings = parse_radmc3d_inp(radmc3d_inp)
    if settings.get("incl_lines") != "1":
        raise ValueError("radmc3d.inp must contain incl_lines = 1")
    if int(settings.get("lines_mode", "0")) != int(species_config.line_mode):
        raise ValueError("radmc3d.inp lines_mode does not match species config")
    if abs(int(species_config.line_mode)) in {3, 4} and not colliders:
        raise ValueError("non-LTE line modes require at least one collider")
    gas_temp = ensure_gas_temperature_for_nonlte(
        work,
        settings,
        use_gow17_tgas=config.use_gow17_tgas,
    )

    lines_inp = _check_required(inp / "lines.inp", "Missing lines.inp")
    actual = lines_inp.read_text()
    expected = lines_inp_content(species_config)
    if actual != expected:
        raise ValueError("lines.inp does not match the requested species/collider setup")

    molecule = _check_required(
        inp / f"molecule_{species}.inp",
        f"Missing molecule_{species}.inp",
    )
    if colliders:
        assert_lamda_collision_order(molecule, colliders)
    emitter = _density_path(inp, species)
    if emitter is None:
        raise FileNotFoundError(f"Missing numberdens_{species}.binp")

    collider_paths = {}
    for collider in colliders:
        path = _density_path(inp, collider)
        if path is None:
            raise FileNotFoundError(f"Missing numberdens_{collider}.binp")
        collider_paths[collider] = path

    gas_velocity = inp / "gas_velocity.binp"
    if not gas_velocity.exists():
        if config.require_gas_velocity:
            raise FileNotFoundError("Missing gas_velocity.binp")
        gas_velocity = None

    _check_required(inp / "amr_grid.inp", "Missing amr_grid.inp")
    ncells = _grid_cell_count(inp / "amr_grid.inp")
    if gas_temp is not None:
        check_radmc_binp_file(
            gas_temp,
            expected_ncells=ncells,
            components=1,
            positive=True,
        )
    check_radmc_binp_file(
        emitter,
        expected_ncells=ncells,
        components=1,
        nonnegative=True,
    )
    for path in collider_paths.values():
        check_radmc_binp_file(
            path,
            expected_ncells=ncells,
            components=1,
            nonnegative=True,
        )
    if gas_velocity is not None:
        check_radmc_binp_file(gas_velocity, expected_ncells=ncells, components=3)

    return {
        "work_dir": str(work),
        "input_dir": str(inp),
        "output_dir": str(out),
        "species": species,
        "line_mode": int(species_config.line_mode),
        "colliders": colliders,
        "molecule_file": str(molecule),
        "gas_temperature_file": str(gas_temp) if gas_temp is not None else None,
        "gas_velocity_file": str(gas_velocity) if gas_velocity is not None else None,
        "number_density_files": {
            species: str(emitter),
            **{name: str(path) for name, path in collider_paths.items()},
        },
        "ncells": ncells,
    }


def _read_lines_inp(path: Path) -> tuple[str, int]:
    """Return ``(species, n_colliders_declared)`` from a single-species ``lines.inp``."""
    text_lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(text_lines) < 3:
        raise ValueError(f"{path} is too short to be a valid lines.inp")
    if text_lines[0] != "2":
        raise ValueError(f"{path}: expected first token '2', got {text_lines[0]!r}")
    if text_lines[1] != "1":
        raise ValueError(
            f"{path}: external-population staging requires exactly one species; "
            f"got {text_lines[1]!r}"
        )
    parts = text_lines[2].split()
    if len(parts) < 5:
        raise ValueError(f"{path}: malformed species declaration: {text_lines[2]!r}")
    species = parts[0].lower()
    n_coll = int(parts[4])
    return species, n_coll


def validate_external_population_run(
    work_dir: str | Path,
    species: str,
    *,
    allow_unconverged: bool = False,
    gas_velocity_sha256: str | None = None,
) -> dict:
    """Validate a staged ``lines_mode = 50`` RADMC-3D directory."""
    work = Path(work_dir)
    inp = _inputs_dir(work)
    species = str(species).lower().strip()

    radmc3d_inp = _check_required(inp / "radmc3d.inp", "Missing radmc3d.inp")
    settings = parse_radmc3d_inp(radmc3d_inp)
    if int(settings.get("lines_mode", "0")) != 50:
        raise ValueError(
            f"radmc3d.inp must set lines_mode = 50 for external populations; "
            f"got {settings.get('lines_mode')!r}"
        )
    if settings.get("incl_lines") != "1":
        raise ValueError("radmc3d.inp must contain incl_lines = 1")
    if str(settings.get("tgas_eq_tdust", "0")).strip() != "0":
        raise ValueError(
            "External-population runs require tgas_eq_tdust = 0 (RADMC-3D reads "
            "gas_temperature.binp for line broadening)."
        )

    lines_inp = _check_required(inp / "lines.inp", "Missing lines.inp")
    lines_species, n_colliders = _read_lines_inp(lines_inp)
    if lines_species != species:
        raise ValueError(
            f"lines.inp species {lines_species!r} does not match expected {species!r}"
        )
    if n_colliders != 0:
        raise ValueError(
            "External-population lines.inp must declare zero RADMC collision "
            f"partners; got {n_colliders}"
        )

    molecule = _check_required(
        inp / f"molecule_{species}.inp",
        f"Missing molecule_{species}.inp",
    )
    manifest = _check_required(
        inp / f"external_levelpop_manifest_{species}.json",
        f"Missing external_levelpop_manifest_{species}.json",
    )
    manifest_payload = json.loads(manifest.read_text())
    if manifest_payload.get("species") != species:
        raise ValueError(
            f"{manifest.name} species {manifest_payload.get('species')!r} does not "
            f"match expected {species!r}"
        )
    manifest_allows_unconverged = bool(manifest_payload.get("allow_unconverged", False))
    if (
        not bool(manifest_payload.get("converged", False))
        and not bool(allow_unconverged)
        and not manifest_allows_unconverged
    ):
        raise ValueError(f"{manifest.name} does not describe a converged solve")
    expected_sha = manifest_payload.get("molecule_sha256")
    if not expected_sha:
        raise ValueError(f"{manifest.name} does not record molecule_sha256")
    if sha256_file(molecule) != expected_sha:
        raise ValueError(
            f"{molecule.name} does not match the molecule file used to solve populations"
        )
    levelpop = _check_required(
        inp / f"levelpop_{species}.dat",
        f"Missing levelpop_{species}.dat",
    )
    emitter = _check_required(
        inp / f"numberdens_{species}.binp",
        f"Missing numberdens_{species}.binp",
    )
    gas_temp = _check_required(
        inp / "gas_temperature.binp",
        "Missing gas_temperature.binp",
    )
    gas_vel = _check_required(inp / "gas_velocity.binp", "Missing gas_velocity.binp")
    micro = _check_required(inp / "microturbulence.binp", "Missing microturbulence.binp")

    amr = _check_required(inp / "amr_grid.inp", "Missing amr_grid.inp")
    ncells = _grid_cell_count(amr)

    emitter_values = check_radmc_binp_file(
        emitter, expected_ncells=ncells, components=1, nonnegative=True
    )
    check_radmc_binp_file(
        gas_temp,
        expected_ncells=ncells,
        components=1,
        positive=True,
    )
    check_radmc_binp_file(
        micro,
        expected_ncells=ncells,
        components=1,
        nonnegative=True,
    )
    check_radmc_binp_file(gas_vel, expected_ncells=ncells, components=3)
    actual_gas_velocity_sha = (
        gas_velocity_sha256 if gas_velocity_sha256 is not None else sha256_file(gas_vel)
    )
    expected_gas_velocity_sha = manifest_payload.get("gas_velocity_sha256")
    if expected_gas_velocity_sha and actual_gas_velocity_sha != expected_gas_velocity_sha:
        raise ValueError(
            "gas_velocity.binp does not match the velocity field used by the "
            "external population solver"
        )

    n_cells_lp, n_levels_lp, levels, populations = read_levelpop_dat(levelpop)
    if ncells is not None and n_cells_lp != ncells:
        raise ValueError(
            f"{levelpop.name} has {n_cells_lp} cells, amr_grid expects {ncells}"
        )
    expected_levels = np.arange(1, n_levels_lp + 1, dtype=np.int64)
    if not np.array_equal(levels, expected_levels):
        raise ValueError(
            f"{levelpop.name} level list must be 1..{n_levels_lp}; got {levels.tolist()}"
        )
    if not np.all(np.isfinite(populations)):
        raise ValueError(f"{levelpop.name} contains non-finite populations")
    if np.any(populations < 0.0):
        raise ValueError(f"{levelpop.name} contains negative populations")

    if emitter_values is not None:
        if emitter_values.size != n_cells_lp:
            raise ValueError(
                f"numberdens cell count {emitter_values.size} does not match "
                f"levelpop cell count {n_cells_lp}"
            )
        level_sums = populations.sum(axis=1)
        ref = emitter_values
        scale = np.maximum(ref, 1.0)
        diff = np.abs(level_sums - ref) / scale
        worst = float(diff.max()) if diff.size else 0.0
        if worst > 1.0e-6:
            n_bad = int(np.count_nonzero(diff > 1.0e-6))
            raise ValueError(
                f"levelpop sum disagrees with numberdens in {n_bad} cells "
                f"(max relative error {worst:.3e})"
            )

    return {
        "work_dir": str(work),
        "input_dir": str(inp),
        "species": species,
        "line_mode": 50,
        "solver_manifest_file": str(manifest),
        "molecule_file": str(molecule),
        "levelpop_file": str(levelpop),
        "gas_temperature_file": str(gas_temp),
        "gas_velocity_file": str(gas_vel),
        "gas_velocity_sha256": actual_gas_velocity_sha,
        "microturbulence_file": str(micro),
        "numberdens_file": str(emitter),
        "ncells": ncells,
        "n_levels": int(n_levels_lp),
    }
