"""Tests for RADMC-3D non-LTE line-transfer setup contracts.

Uses small synthetic files and configs to protect LAMDA collider policy,
packaged molecule staging/reordering, ``lines.inp`` formatting, gas-temperature
exclusivity, and run staging/validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import diskbridge.radmc3d.colliders as collider_module
from diskbridge._params import default_line_colliders_for_species
from diskbridge.radmc3d.colliders import (
    INSTALLED_LAMDA_DIR,
    assert_lamda_collision_order,
    gow17_lamda_colliders,
    install_validated_molecule_file,
    read_lamda_collision_order,
)
from diskbridge.radmc3d.line_transfer import (
    NonLTELineTransferConfig,
    SpeciesLineConfig,
    prepare_nonlte_line_run,
    validate_line_run,
    write_lines_inp,
)
from diskbridge.radmc3d.line_transfer.lines_inp import normalize_collider_name
from diskbridge.radmc3d.line_transfer.validation import write_line_radmc3d_inp


def _write_molecule(path: Path, colliders: list[str]) -> None:
    blocks = []
    for idx, collider in enumerate(colliders, start=2):
        blocks.extend(
            [
                "!COLLISIONS BETWEEN",
                f"{idx} CO + {collider}",
                "!NUMBER OF COLL TRANS",
                "0",
                "!NUMBER OF COLL TEMPS",
                "1",
                "!COLL TEMPS",
                "10.0",
                "!TRANS + UP + LOW + COLLRATES(cm^3 s^-1)",
            ]
        )
    path.write_text(
        "\n".join(["!MOLECULE", "CO", "!NUMBER OF COLL PARTNERS", str(len(colliders)), *blocks])
        + "\n"
    )


def _write_base_inputs(base: Path, radmc_io, *, include_gas_temperature: bool = True) -> Path:
    inputs = base / "radmc3d_inputs"
    outputs = base / "radmc3d_outputs"
    inputs.mkdir(parents=True)
    outputs.mkdir(parents=True)
    radmc_io.write_amr_grid(inputs / "amr_grid.inp", 2, 1, 1, coord_system=101)
    (inputs / "wavelength_micron.inp").write_text("1\n1000.0\n")
    (inputs / "radmc3d.inp").write_text("incl_lines = 1\nlines_mode = 3\ntgas_eq_tdust = 0\n")
    _write_molecule(inputs / "molecule_co.inp", ["p-H2", "o-H2"])
    radmc_io.write_vector_binp(inputs / "gas_velocity.binp", np.zeros((2, 3)))
    radmc_io.write_scalar_binp(inputs / "numberdens_co.binp", [1.0, 2.0])
    radmc_io.write_scalar_binp(inputs / "numberdens_p-h2.binp", [2.5, 5.0])
    radmc_io.write_scalar_binp(inputs / "numberdens_o-h2.binp", [7.5, 15.0])
    if include_gas_temperature:
        radmc_io.write_scalar_binp(inputs / "gas_temperature.binp", [30.0, 40.0])
    (outputs / "dust_temperature.bdat").write_bytes(b"unused")
    return inputs


def test_write_lines_inp_co_h2(tmp_path: Path) -> None:
    cfg = SpeciesLineConfig(species="co", line_mode=3, colliders=["p-h2", "o-h2"])
    path = write_lines_inp(tmp_path / "lines.inp", cfg)
    assert path.read_text() == "2\n1\nco    leiden    0    0    2\np-h2\no-h2\n"


def test_strict_lamda_collision_policy_and_collider_normalization() -> None:
    assert default_line_colliders_for_species("co") == gow17_lamda_colliders("co") == ["p-h2", "o-h2"]
    assert default_line_colliders_for_species("catom") == gow17_lamda_colliders("catom") == [
        "h", "p-h2", "o-h2", "e",
    ]
    assert default_line_colliders_for_species("hco+") == gow17_lamda_colliders("hco+") == ["p-h2", "o-h2"]

    assert read_lamda_collision_order(INSTALLED_LAMDA_DIR / "co.dat") == ["p-h2", "o-h2"]
    assert read_lamda_collision_order(INSTALLED_LAMDA_DIR / "hco+.dat") == ["p-h2", "o-h2"]
    assert read_lamda_collision_order(INSTALLED_LAMDA_DIR / "catom.dat") == [
        "h", "e", "h+", "he", "p-h2", "o-h2",
    ]
    assert_lamda_collision_order(INSTALLED_LAMDA_DIR / "co.dat", gow17_lamda_colliders("co"))
    assert_lamda_collision_order(INSTALLED_LAMDA_DIR / "hco+.dat", gow17_lamda_colliders("hco+"))

    for raw in ("h", "h_atom", "h-atom", "H_ATOM"):
        assert normalize_collider_name(raw) == "h"

    with pytest.raises(ValueError, match="No strict GOW17/LAMDA collider policy"):
        default_line_colliders_for_species("unknown")
    with pytest.raises(ValueError, match="strict GOW17/LAMDA collider order"):
        SpeciesLineConfig(species="catom", line_mode=3, colliders=["h", "p-h2"])


def test_catom_installed_molecule_is_reordered_to_active_colliders(tmp_path: Path) -> None:
    staged = install_validated_molecule_file("catom", tmp_path)
    assert read_lamda_collision_order(staged) == ["h", "p-h2", "o-h2", "e"]
    assert_lamda_collision_order(staged, gow17_lamda_colliders("catom"))


@pytest.mark.parametrize(
    ("kind", "species", "exc_type", "match"),
    [
        ("missing", "co", FileNotFoundError, "Reinstall DiskBridge"),
        ("malformed", "hco+", ValueError, "missing required collision block"),
    ],
)
def test_invalid_installed_lamda_file_fails_without_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    species: str,
    exc_type: type[Exception],
    match: str,
) -> None:
    moldata = tmp_path / "moldata"
    if kind == "malformed":
        moldata.mkdir()
        (moldata / f"{species}.dat").write_text("not a LAMDA molecule file\n")
    monkeypatch.setattr(collider_module, "INSTALLED_LAMDA_DIR", moldata)

    with pytest.raises(exc_type, match=match):
        install_validated_molecule_file(species, tmp_path / "inputs")
    assert not (tmp_path / "inputs" / f"molecule_{species}.inp").exists()


def test_prepare_nonlte_line_run_and_validation(tmp_path: Path, radmc_io) -> None:
    """Staging copies inventory-listed matrices and validation enforces GOW17 Tgas contracts."""
    source_inputs = _write_base_inputs(tmp_path / "source", radmc_io, include_gas_temperature=True)
    (source_inputs / "dustopac.inp").write_text("2\n1\n----------\n10\n0\nmixed0\n----------\n")
    matrix = source_inputs / "dustkapscatmat_mixed0.inp"
    matrix.write_text("1\n1\n5\n1 2 3 .1\n0\n45\n90\n135\n180\n" + "1 0 1 1 0 1\n" * 5)
    (source_inputs / "dustkappa_unused.inp").write_text("1\n1\n1 2\n")

    work = tmp_path / "line_rt" / "co_J3"
    species = SpeciesLineConfig(species="co", line_mode=3, colliders=["p-h2", "o-h2"], transition=3)
    cfg = NonLTELineTransferConfig(use_gow17_tgas=True)
    prepare_nonlte_line_run(
        source_inputs_dir=source_inputs,
        work_dir=work,
        config=cfg,
        species_config=species,
        copy_mode="copy",
    )

    inputs = work / "radmc3d_inputs"
    assert "tgas_eq_tdust = 0" in (inputs / "radmc3d.inp").read_text()
    assert (inputs / "lines.inp").read_text() == "2\n1\nco    leiden    0    0    2\np-h2\no-h2\n"
    assert (inputs / matrix.name).read_bytes() == matrix.read_bytes()
    assert not (inputs / "dustkappa_unused.inp").exists()
    manifest = json.loads((work / "line_rt_manifest.json").read_text())
    assert (manifest["species"], manifest["colliders"], manifest["use_gow17_tgas"]) == (
        "co", ["p-h2", "o-h2"], True,
    )

    summary = validate_line_run(work, cfg, species)
    assert summary["ncells"] == 2
    assert summary["gas_temperature_file"].endswith("gas_temperature.binp")

    # Reject tgas_eq_tdust = 1 when use_gow17_tgas=True.
    (inputs / "radmc3d.inp").write_text("incl_lines = 1\nlines_mode = 3\ntgas_eq_tdust = 1\n")
    with pytest.raises(ValueError, match="tgas_eq_tdust=1"):
        validate_line_run(work, cfg, species)

    # Reject missing gas_temperature.binp.
    (inputs / "radmc3d.inp").write_text("incl_lines = 1\nlines_mode = 3\ntgas_eq_tdust = 0\n")
    (inputs / "gas_temperature.binp").unlink()
    with pytest.raises(FileNotFoundError, match="gas_temperature"):
        validate_line_run(work, cfg, species)


def test_nonlte_config_enforces_consistent_tgas_eq_tdust(tmp_path: Path) -> None:
    """use_gow17_tgas and tgas_eq_tdust stay mutually exclusive across config and inp."""
    default_cfg = NonLTELineTransferConfig()
    assert default_cfg.use_gow17_tgas is True and default_cfg.tgas_eq_tdust is False

    tdust_cfg = NonLTELineTransferConfig(use_gow17_tgas=False)
    assert tdust_cfg.use_gow17_tgas is False and tdust_cfg.tgas_eq_tdust is True

    for bad in ((True, True), (False, False)):
        with pytest.raises(ValueError, match="mutually exclusive"):
            NonLTELineTransferConfig(use_gow17_tgas=bad[0], tgas_eq_tdust=bad[1])

    inp_path = tmp_path / "radmc3d.inp"
    write_line_radmc3d_inp(inp_path, line_mode=3, config=tdust_cfg)
    assert "tgas_eq_tdust = 1" in inp_path.read_text()

    with pytest.raises(ValueError, match="lines_mode"):
        write_line_radmc3d_inp(inp_path, line_mode=50, config=tdust_cfg)
