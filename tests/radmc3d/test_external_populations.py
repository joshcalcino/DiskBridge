"""Tests for DiskBridge's 3D HEALPix external-population non-LTE solver and staging.

Protects LAMDA parsing, LTE Boltzmann populations, statistical-equilibrium
high-density/CMB limits, collisional-rate endpoint holding, ``levelpop_*.dat``
I/O, staged-directory validation, and end-to-end HEALPix solve/abundance-floor
contracts.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diskbridge._constants import H_PLANCK, K_B
from diskbridge._units import Quantity
from diskbridge.radmc3d.colliders import INSTALLED_LAMDA_DIR
from diskbridge.radmc3d.data import read_levelpop_dat
from diskbridge.radmc3d.line_transfer import (
    HealpixSEConfig,
    prepare_external_population_line_run,
    solve_and_write_healpix_levelpop,
    validate_external_population_run,
)
from diskbridge.radmc3d.line_transfer.molecular_rates import (
    MoleculeData,
    lte_populations,
    parse_lamda_molecule_file,
    stack_collider_tables,
)
from diskbridge.radmc3d.line_transfer.se_solver import (
    compute_collisional_rates,
    solve_statistical_equilibrium,
)
from diskbridge.radmc3d.writer import RadWriter
from diskbridge.utils import sha256_file


_CO_LAMDA = INSTALLED_LAMDA_DIR / "co.dat"


def _toy_two_level_molecule(nlev=2, A_ul=1.0e-5, gu=3.0, gl=1.0, dE_K=10.0) -> MoleculeData:
    energy = np.array([0.0, dE_K * K_B], dtype=np.float64)
    tgrid = np.array([5.0, 10.0, 50.0, 200.0], dtype=np.float64)
    table = np.zeros((tgrid.size, nlev, nlev), dtype=np.float64)
    table[:, 1, 0] = 1.0e-10
    return MoleculeData(
        name="toy",
        molweight=28.0,
        nlev=nlev,
        nlin=1,
        energy_erg=energy,
        weight=np.array([gl, gu], dtype=np.float64),
        iup=np.array([1], dtype=np.int64),
        ilow=np.array([0], dtype=np.int64),
        aud=np.array([A_ul], dtype=np.float64),
        freq_hz=np.array([(energy[1] - energy[0]) / H_PLANCK], dtype=np.float64),
        collider_names=("p-h2",),
        collider_tgrid_K=(tgrid,),
        collider_down_rates=(table,),
    )


def _make_rad_and_chem(make_cartesian_model, n: int = 2, *, n_co: float = 10.0, n_h2: float = 1.0e8):
    model = make_cartesian_model(
        nx=n,
        ny=n,
        nz=n,
        half_width_cm=1.0e16,
        gas_fields={
            "gas_temperature": (30.0, "K"),
            "microturbulence": (1.0e4, "cm/s"),
            "vx": (0.0, "cm/s"),
            "vy": (0.0, "cm/s"),
            "vz": (0.0, "cm/s"),
        },
    )
    shape = (n, n, n)
    chem = SimpleNamespace(
        number_densities={
            "co": Quantity(np.full(shape, n_co, dtype=np.float64), "cm^-3"),
            "p-h2": Quantity(np.full(shape, 0.25 * n_h2, dtype=np.float64), "cm^-3"),
            "o-h2": Quantity(np.full(shape, 0.75 * n_h2, dtype=np.float64), "cm^-3"),
        }
    )
    return SimpleNamespace(model=model), chem, shape


def test_lamda_parser_co_levels_and_lines():
    mol = parse_lamda_molecule_file(_CO_LAMDA)
    assert mol.name.lower().startswith("co")
    assert mol.nlev > 10 and mol.nlin > 0
    assert mol.energy_erg[0] == pytest.approx(0.0, abs=1e-30)
    assert np.all(mol.weight > 0) and np.all(mol.aud > 0) and np.all(mol.freq_hz > 0)
    assert int(mol.iup.max()) < mol.nlev and int(mol.ilow.min()) >= 0
    assert len(mol.collider_names) >= 1
    assert all(tab.shape[1] == mol.nlev and np.any(tab > 0) for tab in mol.collider_down_rates)


def test_lte_populations_sum_to_one_and_boltzmann_ratio():
    mol = parse_lamda_molecule_file(_CO_LAMDA)
    T = np.array([5.0, 30.0, 200.0])
    f = lte_populations(mol, T)
    np.testing.assert_allclose(f.sum(axis=-1), 1.0, rtol=1e-12)
    for i, t in enumerate(T):
        expected = (mol.weight[1] / mol.weight[0]) * np.exp(-(mol.energy_erg[1] - mol.energy_erg[0]) / (K_B * t))
        assert f[i, 1] / f[i, 0] == pytest.approx(expected, rel=1e-10)


def test_se_high_collider_density_recovers_lte():
    mol = _toy_two_level_molecule()
    T = np.array([30.0], dtype=np.float64)
    tgrids, ntemps, tables = stack_collider_tables(mol)
    f = solve_statistical_equilibrium(
        molecule=mol,
        Tgas_cand=T,
        collider_dens_cand=np.array([[1.0e14]], dtype=np.float64),
        beta=np.array([[1.0]], dtype=np.float64),
        tbg_K=2.7255,
        tgrids=tgrids,
        ntemps=ntemps,
        tables=tables,
    )
    np.testing.assert_allclose(f, lte_populations(mol, T), rtol=1e-3)


def test_se_negligible_collisions_cmb_only_limit():
    """With negligible collisions and CMB background, populations match radiative equilibrium at Tbg."""
    Tbg = 30.0
    mol = _toy_two_level_molecule(A_ul=1.0e-8, dE_K=5.0)
    tgrids, ntemps, tables = stack_collider_tables(mol)
    f = solve_statistical_equilibrium(
        molecule=mol,
        Tgas_cand=np.array([10.0], dtype=np.float64),
        collider_dens_cand=np.array([[1.0e-30]], dtype=np.float64),
        beta=np.array([[1.0]], dtype=np.float64),
        tbg_K=Tbg,
        tgrids=tgrids,
        ntemps=ntemps,
        tables=tables,
    )
    expected = (mol.weight[1] / mol.weight[0]) * np.exp(-(mol.energy_erg[1] - mol.energy_erg[0]) / (K_B * Tbg))
    assert f[0, 1] / f[0, 0] == pytest.approx(expected, rel=1e-3)


def test_collisional_rates_hold_nearest_temperature_endpoint():
    """Temperatures outside a table use its first or last downward rate."""
    temperatures = np.array([5.0, 10.0, 15.0, 20.0, 25.0])
    tables = np.zeros((1, 2, 2, 2))
    tables[0, :, 1, 0] = [1.0, 3.0]
    rates = compute_collisional_rates(
        temperatures,
        np.full((temperatures.size, 1), 2.0),
        np.array([[10.0, 20.0]]),
        np.array([2], dtype=np.int64),
        tables,
        np.array([1.0, 3.0]),
        np.array([0.0, 1.0e-15]),
    )
    np.testing.assert_allclose(rates[:, 1, 0], [2.0, 2.0, 4.0, 6.0, 6.0])


def test_write_levelpop_dat_format_and_negative_guard(tmp_path: Path):
    pop = np.array([[1.0e3, 2.0e2, 3.0e1], [0.0, 0.0, 0.0]], dtype=np.float64)
    path = RadWriter.write_levelpop_dat(
        tmp_path / "levelpop_co.dat",
        levelpop_cm3_radmc_order=pop,
        level_numbers_1based=np.array([1, 2, 3]),
    )
    text = path.read_text().splitlines()
    assert text[:4] == ["1", "2", "3", "1 2 3"]
    assert [float(x) for x in text[4].split()] == pytest.approx([1.0e3, 2.0e2, 3.0e1])

    with pytest.raises(ValueError, match="negative"):
        RadWriter.write_levelpop_dat(
            tmp_path / "bad.dat",
            levelpop_cm3_radmc_order=np.array([[1.0, -1.0e-10]]),
            level_numbers_1based=np.array([1, 2]),
        )


def _make_min_staged_dir(tmp_path: Path, radmc_io, *, species="co", pop=None) -> Path:
    work = tmp_path / "run"
    inp = work / "radmc3d_inputs"
    inp.mkdir(parents=True)
    radmc_io.write_amr_grid(inp / "amr_grid.inp", 2, 1, 1, coord_system=101)
    (inp / "wavelength_micron.inp").write_text("1\n1000.0\n")
    (inp / "radmc3d.inp").write_text("incl_lines = 1\nlines_mode = 50\ntgas_eq_tdust = 0\n")
    (inp / "lines.inp").write_text(f"2\n1\n{species}    leiden    0    0    0\n")
    molecule = inp / f"molecule_{species}.inp"
    molecule.write_text("!stub\n")
    (inp / f"external_levelpop_manifest_{species}.json").write_text(
        json.dumps(
            {
                "species": species,
                "converged": True,
                "allow_unconverged": False,
                "molecule_sha256": sha256_file(molecule),
            }
        )
        + "\n"
    )
    radmc_io.write_scalar_binp(inp / f"numberdens_{species}.binp", [1.0e5, 2.0e5])
    radmc_io.write_scalar_binp(inp / "gas_temperature.binp", [20.0, 30.0])
    radmc_io.write_scalar_binp(inp / "microturbulence.binp", [1.0e4, 1.0e4])
    radmc_io.write_vector_binp(inp / "gas_velocity.binp", np.zeros((2, 3)))
    if pop is None:
        pop = np.array([[1.0e5, 0.0, 0.0], [2.0e5, 0.0, 0.0]], dtype=np.float64)
    RadWriter.write_levelpop_dat(
        inp / f"levelpop_{species}.dat",
        levelpop_cm3_radmc_order=pop,
        level_numbers_1based=np.array([1, 2, 3]),
    )
    return work


@pytest.mark.parametrize(
    ("fault", "exc_type", "match"),
    [
        ("none", None, ""),
        ("lines_mode", ValueError, "lines_mode"),
        ("sum_mismatch", ValueError, "levelpop sum"),
        ("missing_microturb", FileNotFoundError, "microturbulence"),
        ("nan_velocity", ValueError, "gas_velocity.*non-finite"),
        ("negative_pop", ValueError, "negative"),
        ("missing_mol_hash", ValueError, "does not record molecule_sha256"),
    ],
)
def test_validate_external_population_run_contracts(
    tmp_path: Path,
    radmc_io,
    fault: str,
    exc_type: type[Exception] | None,
    match: str,
):
    bad_pop = np.array([[1.0e5, 0.0, 0.0], [9.0e5, 0.0, 0.0]]) if fault == "sum_mismatch" else None
    work = _make_min_staged_dir(tmp_path, radmc_io, pop=bad_pop)
    inp = work / "radmc3d_inputs"
    if fault == "lines_mode":
        (inp / "radmc3d.inp").write_text("incl_lines = 1\nlines_mode = 3\ntgas_eq_tdust = 0\n")
    elif fault == "missing_microturb":
        (inp / "microturbulence.binp").unlink()
    elif fault == "nan_velocity":
        radmc_io.write_vector_binp(inp / "gas_velocity.binp", np.array([[0.0, 0.0, np.nan], [0.0, 0.0, 0.0]]))
    elif fault == "negative_pop":
        (inp / "levelpop_co.dat").write_text("1\n2\n3\n1 2 3\n1.0e5 -1.0 0.0\n2.0e5 0.0 0.0\n")
    elif fault == "missing_mol_hash":
        mpath = inp / "external_levelpop_manifest_co.json"
        payload = json.loads(mpath.read_text())
        payload.pop("molecule_sha256")
        mpath.write_text(json.dumps(payload))

    if exc_type is None:
        info = validate_external_population_run(work, species="co")
        assert (info["line_mode"], info["species"], info["n_levels"]) == (50, "co", 3)
    else:
        with pytest.raises(exc_type, match=match):
            validate_external_population_run(work, species="co")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"species_abundance_floor": -1.0}, "species_abundance_floor"),
        ({"species_abundance_floor": np.nan}, "species_abundance_floor"),
        ({"species_abundance_floor": np.inf}, "species_abundance_floor"),
        ({"spherical_inner_boundary": "reflect"}, "spherical_inner_boundary"),
        ({"spherical_theta_boundary": "periodic"}, "spherical_theta_boundary"),
    ],
)
def test_healpix_se_config_rejects_invalid_options(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        HealpixSEConfig(**kwargs)


def test_solve_stage_and_checkpoint_mismatch_smoke(tmp_path: Path, make_cartesian_model, radmc_io):
    """End-to-end HEALPix solve writes normalized levelpops, rejects mismatched resumes, and stages cleanly."""
    rad, chem, shape = _make_rad_and_chem(make_cartesian_model, n=2, n_co=10.0)
    out_dir = tmp_path / "pops"
    config = HealpixSEConfig(nside=1, maxiter=20, convcrit=1.0e-3, memory_budget_gib=1.0, max_ray_steps=200)

    levelpop_path = solve_and_write_healpix_levelpop(
        rad=rad, chemistry_result=chem, species="co", output_dir=out_dir, config=config
    )
    ncells, nlev, levels, pop = read_levelpop_dat(levelpop_path)
    assert ncells == int(np.prod(shape))
    assert nlev == pop.shape[1]
    assert pop.shape[0] == int(np.prod(shape))
    assert np.array_equal(levels, np.arange(1, pop.shape[1] + 1))
    assert np.all(np.isfinite(pop)) and np.all(pop >= 0.0)
    np.testing.assert_allclose(pop.sum(axis=1), 10.0, rtol=1e-6)
    assert (out_dir / "molecule_co.inp").is_file()

    # Staging into a RADMC-3D line run passes full external-population validation.
    src_inputs = tmp_path / "src" / "radmc3d_inputs"
    src_inputs.mkdir(parents=True)
    radmc_io.write_amr_grid(src_inputs / "amr_grid.inp", *shape, coord_system=0)
    (src_inputs / "wavelength_micron.inp").write_text("1\n1000.0\n")
    ncells = int(np.prod(shape))
    radmc_io.write_scalar_binp(src_inputs / "numberdens_co.binp", np.full(ncells, 10.0))
    radmc_io.write_scalar_binp(src_inputs / "gas_temperature.binp", np.full(ncells, 30.0))
    radmc_io.write_scalar_binp(src_inputs / "microturbulence.binp", np.full(ncells, 1.0e4))
    radmc_io.write_vector_binp(src_inputs / "gas_velocity.binp", np.zeros((ncells, 3)))

    work = tmp_path / "staged"
    prepare_external_population_line_run(
        source_inputs_dir=src_inputs, work_dir=work, species="co", levelpop_file=levelpop_path, copy_mode="copy"
    )
    info = validate_external_population_run(work, species="co")
    assert info["line_mode"] == 50 and Path(info["levelpop_file"]).is_file()

    # Resuming with a different boundary policy must reject the saved checkpoint.
    with pytest.raises(ValueError, match="does not match the current inputs"):
        solve_and_write_healpix_levelpop(
            rad=rad,
            chemistry_result=chem,
            species="co",
            output_dir=out_dir,
            config=replace(config, maxiter=config.maxiter + 1, resume_from_checkpoint=True, spherical_theta_boundary="vacuum"),
        )


def test_abundance_floor_selects_abundant_cells_and_validates_inputs(tmp_path: Path, make_cartesian_model):
    """Abundance floor restricts SE to abundant cells, leaves excluded cells in LTE, and rejects bad inputs."""
    rad, chem, shape = _make_rad_and_chem(make_cartesian_model, n=2, n_co=10.0)
    cfg = HealpixSEConfig(nside=1, maxiter=20, convcrit=1.0e-3, max_ray_steps=200, species_abundance_floor=1.0e-8)

    with pytest.raises(KeyError, match=r"abundances\['co'\]"):
        solve_and_write_healpix_levelpop(rad=rad, chemistry_result=chem, species="co", output_dir=tmp_path / "miss", config=cfg)

    for label, arr, msg in (
        ("shape", np.full((1, 1, 1), 1.0e-6), "abundance shape"),
        ("nan", np.where(np.arange(8).reshape(shape) == 0, np.nan, 1.0e-6), "non-finite"),
        ("neg", np.where(np.arange(8).reshape(shape) == 0, -1.0, 1.0e-6), "negative"),
    ):
        chem.abundances = {"co": Quantity(arr, "dimensionless")}
        with pytest.raises(ValueError, match=msg):
            solve_and_write_healpix_levelpop(rad=rad, chemistry_result=chem, species="co", output_dir=tmp_path / label, config=cfg)

    abundance = np.full(shape, 1.0e-6)
    abundance[0, :, :] = 1.0e-10
    chem.abundances = {"co": Quantity(abundance, "dimensionless")}
    out_dir = tmp_path / "partial"
    path = solve_and_write_healpix_levelpop(rad=rad, chemistry_result=chem, species="co", output_dir=out_dir, config=cfg)

    manifest = json.loads((out_dir / "external_levelpop_manifest_co.json").read_text())
    assert manifest["cell_counts"]["species_candidate_cells"] == 4
    assert manifest["cell_counts"]["lte_fallback_species_cells"] == 4
    checkpoint = json.loads((out_dir / "checkpoints" / "checkpoint_latest_co.json").read_text())
    assert checkpoint["fingerprint"]["species_abundance_floor"] == pytest.approx(1.0e-8)
    assert checkpoint["fingerprint"]["species_abundance_sha256"] is not None

    _, _, _, pop = read_levelpop_dat(path)
    expected_lte = 10.0 * lte_populations(parse_lamda_molecule_file(_CO_LAMDA), np.array([30.0]))[0]
    excluded = RadWriter.flatten_scalar_to_radmc_order(rad.model.mesh, abundance < 1.0e-8).astype(bool)
    np.testing.assert_allclose(pop[excluded], np.broadcast_to(expected_lte, pop[excluded].shape), rtol=1.0e-12)
    np.testing.assert_allclose(pop.sum(axis=1), 10.0, rtol=1e-6)
