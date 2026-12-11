"""RADMC-3D input file writer for DiskBridge Models.

This module provides the RadWriter class that takes a Model instance
and writes the necessary RADMC-3D input files, handling unit conversion
from Pint Quantities to CGS units.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Optional, List
from pathlib import Path
import numpy as np

if TYPE_CHECKING:
    from diskbridge.model.core import Model

from diskbridge._logging import logger
from diskbridge._units import Quantity, units
from diskbridge._constants import (
    C_LIGHT as C_CGS,
    H_PLANCK as H_CGS,
    K_B as K_B_CGS,
    MMP83_IR_TABLE,
    SIGMA_SB as SIGMA_SB_CGS,
    T_CMB,
)
import diskbridge
from .opacities import write_dust_opacity
from .wavelengths import build_wavelength_grid, read_wavelength_file, write_wavelength_file
from diskbridge.model.utils import transpose_to_axis_order
from diskbridge.model.microturbulence import MICROTURBULENCE_FIELD, ensure_microturbulence_field
from diskbridge.model.stellar import accretion_hotspot
from diskbridge.utils import sha256_radmc3d_vector_binp

class RadWriter:
    """Write RADMC-3D input files from a DiskBridge Model.
    
    This class handles conversion from Pint Quantities to CGS units
    and writes all necessary RADMC-3D input files.
    
    Example:
        model = Model()
        model.load_model('path/to/data', reader='fargo')
        
        writer = RadWriter(model)
        writer.write_amr_grid(output_dir='.')
        writer.write_dust_density(output_dir='.')
        writer.write_wavelength_grid(output_dir='.')
    """
    
    def __init__(self, model: 'Model', organize_files: bool = True):
        """Initialize the writer with a Model instance.
        
        Args:
            model: DiskBridge Model instance containing the hydro data
            organize_files: If True, organize files into subdirectories (default: True)
        """
        self.model = model
        self.params = diskbridge.params  # Reference to global params (updated dynamically)
        self.organize_files = organize_files
        
        # Define single input directory for all radmc3d input files
        self.inputs_dir = 'radmc3d_inputs'
        
        # Track written files for symlink management
        self.written_files = {}

    @staticmethod
    def radmc_spherical_phi_edges_rad(mesh) -> np.ndarray:
        """Return the phi edges DiskBridge writes to RADMC-3D spherical grids."""

        if mesh.coord_system != 'spherical':
            raise ValueError(
                f"radmc_spherical_phi_edges_rad requires a spherical mesh, got {mesh.coord_system}"
            )
        edges = mesh.edges_f64("phi", "rad")
        tol = 1.0e-10
        if edges[0] >= -tol and edges[-1] <= 2.0 * np.pi + tol:
            out = np.array(edges, copy=True)
            out[0] = max(out[0], 0.0)
            out[-1] = min(out[-1], 2.0 * np.pi)
            return out
        raise ValueError(
            "Spherical mesh phi edges must lie within [0, 2*pi] rad for RADMC-3D; "
            f"got [{edges[0]:.6g}, {edges[-1]:.6g}] rad."
        )

    @staticmethod
    def flatten_scalar_to_radmc_order(
        mesh,
        arr3d: np.ndarray,
        *,
        axis_order: Optional[tuple[str, ...]] = None,
    ) -> np.ndarray:
        """Flatten a native mesh-order scalar field in RADMC-3D cell order.

        Parameters
        ----------
        mesh : diskbridge.model.mesh.Mesh
            Spherical or Cartesian mesh describing the native array axes.
        arr3d : ndarray
            Scalar field in ``axis_order`` (defaults to ``mesh.axis_names()``).
        axis_order : tuple of str, optional
            Explicit axis order of ``arr3d`` if different from ``mesh.axis_names()``.

        Returns
        -------
        ndarray
            One-dimensional field with the RADMC-3D x/r index varying fastest.
        """
        from_order = mesh.axis_names() if axis_order is None else axis_order
        arr = np.asarray(arr3d)
        if mesh.coord_system == 'spherical':
            arr = transpose_to_axis_order(
                arr,
                from_order=from_order,
                to_order=('phi', 'theta', 'r'),
            )
            return np.ascontiguousarray(arr).reshape(-1, order='C')
        if mesh.coord_system == 'cartesian':
            arr = transpose_to_axis_order(
                arr,
                from_order=from_order,
                to_order=('x', 'y', 'z'),
            )
            return np.asarray(arr).reshape(-1, order='F')
        raise ValueError(f"Unsupported coordinate system: {mesh.coord_system}")

    @staticmethod
    def flatten_vector_to_radmc_order(mesh, components: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        """Return interleaved RADMC-3D vector rows, shape ``(ncells, 3)``."""

        flats = [
            RadWriter.flatten_scalar_to_radmc_order(mesh, np.asarray(component))
            for component in components
        ]
        return np.ascontiguousarray(np.stack(flats, axis=1), dtype=np.float64)

    @staticmethod
    def gas_velocity_binp_sha256(mesh, components: tuple[np.ndarray, np.ndarray, np.ndarray]) -> str:
        """Hash the exact binary payload written by ``write_gas_velocity``."""

        vectors = RadWriter.flatten_vector_to_radmc_order(mesh, components)
        return sha256_radmc3d_vector_binp(vectors)

    @staticmethod
    def write_levelpop_dat(
        path: str | Path,
        *,
        levelpop_cm3_radmc_order: np.ndarray,
        level_numbers_1based: np.ndarray,
    ) -> Path:
        """Write a RADMC-3D ``levelpop_<species>.dat`` file."""

        path = Path(path)
        pop = np.ascontiguousarray(levelpop_cm3_radmc_order, dtype=np.float64)
        if pop.ndim != 2:
            raise ValueError(
                f"levelpop_cm3_radmc_order must be 2D, got shape {pop.shape}"
            )
        n_cells, n_levels = pop.shape
        levels = np.ascontiguousarray(level_numbers_1based, dtype=np.int64)
        if levels.ndim != 1 or levels.size != n_levels:
            raise ValueError(
                f"level_numbers_1based shape {levels.shape} inconsistent with "
                f"n_levels={n_levels}"
            )
        if not np.all(np.isfinite(pop)):
            raise ValueError("levelpop_cm3_radmc_order contains non-finite values")
        if np.any(pop < 0.0):
            raise ValueError("levelpop_cm3_radmc_order contains negative values")

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w') as f:
            f.write('1\n')
            f.write(f'{n_cells}\n')
            f.write(f'{n_levels}\n')
            f.write(' '.join(str(int(x)) for x in levels) + '\n')
            for i in range(n_cells):
                row = pop[i]
                f.write(' '.join(f'{x:.16e}' for x in row) + '\n')
        return path

    def write_levelpop(
        self,
        species: str,
        levelpop_cm3: np.ndarray,
        output_dir: str | Path = '.',
        level_numbers_1based: np.ndarray | None = None,
    ) -> None:
        """Write native mesh-order level populations to ``levelpop_<species>.dat``."""

        mesh = self.model.mesh
        if mesh is None:
            raise ValueError('Model has no mesh defined')
        pop = np.asarray(levelpop_cm3, dtype=np.float64)
        if pop.ndim != 4:
            raise ValueError(f"levelpop_cm3 must have shape (n0, n1, n2, nlev), got {pop.shape}")
        n_levels = pop.shape[-1]
        if level_numbers_1based is None:
            level_numbers_1based = np.arange(1, n_levels + 1, dtype=np.int64)

        pop_radmc_order = np.stack(
            [
                self.flatten_scalar_to_radmc_order(mesh, pop[..., k])
                for k in range(n_levels)
            ],
            axis=1,
        )
        output_dir = self._get_output_dir(Path(output_dir), 'molecule')
        species = str(species).lower().strip()
        fpath = output_dir / f'levelpop_{species}.dat'
        self.write_levelpop_dat(
            fpath,
            levelpop_cm3_radmc_order=pop_radmc_order,
            level_numbers_1based=level_numbers_1based,
        )
        self.written_files[fpath.name] = fpath
        logger.info(f'Wrote {fpath}')
    
    def _get_output_dir(self, base_dir: Path, file_type: str) -> Path:
        """Get output directory for a file type.
        
        Args:
            base_dir: Base output directory
            file_type: Type of file (all input files go to radmc3d_inputs)
            
        Returns:
            Path to output directory
        """
        if not self.organize_files:
            return base_dir
        
        # All input files now go to the same directory
        output_dir = base_dir / self.inputs_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    
    
    def write_amr_grid(
        self,
        output_dir: str | Path = '.',
        coordsys_code: int = 101,
    ) -> None:
        """Write amr_grid.inp file.
        
        Args:
            output_dir: Directory to write the file
            coordsys_code: RADMC-3D coordinate system code
                - 0-99: Cartesian
                - 100-199: Spherical
                Default: 101 (spherical)
        """
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'grid')
        filepath = output_dir / 'amr_grid.inp'
        
        mesh = self.model.mesh
        if mesh is None:
            raise ValueError("Model has no mesh defined")
        
        # Determine coordinate system
        if mesh.coord_system == 'spherical':
            if coordsys_code < 100 or coordsys_code >= 200:
                coordsys_code = 101
            axis_names = ('r', 'theta', 'phi')
        elif mesh.coord_system == 'cartesian':
            if coordsys_code >= 100:
                coordsys_code = 1
            axis_names = ('x', 'y', 'z')
        else:
            raise ValueError(f"Unsupported coordinate system: {mesh.coord_system}")
        
        # Get grid dimensions
        dims = []
        active_dims = [0, 0, 0]
        
        for i, name in enumerate(axis_names):
            ncell = mesh.ncell(name)
            if ncell is not None and ncell > 0:
                dims.append(ncell)
                active_dims[i] = 0 if (
                    mesh.coord_system == 'spherical' and name == 'phi' and int(ncell) == 1
                ) else 1
            else:
                dims.append(1)  # Inactive dimension has size 1
        
        with open(filepath, 'w') as f:
            f.write('1\n')  # iformat
            f.write('0\n')  # AMR grid style (0=regular)
            f.write(f'{coordsys_code}\n')  # Coordinate system
            f.write('0\n')  # gridinfo
            f.write(f'{active_dims[0]} {active_dims[1]} {active_dims[2]}\n')
            f.write(f'{dims[0]} {dims[1]} {dims[2]}\n')
            
            # Write grid edges for each dimension (in cm or radians) as plain floats
            for name in axis_names:
                edges = mesh.edges(name)
                if edges is not None:
                    # Convert to base units and drop units so we write pure numbers
                    edges_cgs = edges.to_base_units().magnitude
                    
                    # RADMC-3D requires spherical phi in [0, 2*pi]. Hydro
                    # readers should canonicalize meshes to this convention at
                    # load time; the helper keeps old saved snapshots readable.
                    if name == 'phi':
                        edges_cgs = self.radmc_spherical_phi_edges_rad(mesh)
                    
                    for val in edges_cgs:
                        f.write(f'{val:.16e} ')
                else:
                    # Write dummy edges for inactive dimension
                    f.write('0.0 1.0 ')
                f.write('\n')
        
        self.written_files['amr_grid.inp'] = filepath
        logger.info(f"Wrote AMR grid file: {filepath}")
    
    def write_wavelength_grid(
        self,
        output_dir: str | Path = '.',
    ) -> None:
        """Write wavelength_micron.inp file.
        
        Args:
            output_dir: Directory to write the file
        """
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'grid')
        filepath = output_dir / 'wavelength_micron.inp'

        waves = build_wavelength_grid(
            self.params.lambda_min,
            self.params.lambda_max,
            self.params.n_lambda,
            spacing='log',
        )
        write_wavelength_file(filepath, waves, fmt='13.6e')

        self.written_files['wavelength_micron.inp'] = filepath
        logger.info(f"Wrote wavelength grid file: {filepath}")
    
    def write_stars(
        self,
        output_dir: str | Path = '.',
    ) -> None:
        """Write the photosphere and optional accretion hotspot to ``stars.inp``.

        Parameters
        ----------
        output_dir : str or pathlib.Path
            Directory in which to write the input file.
        """
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'star')
        filepath = output_dir / 'stars.inp'
        
        # Get parameters from params and convert to CGS / microns
        rstar_cgs = self.params.rstar.to('cm').magnitude
        mstar_cgs = self.params.mstar.to('g').magnitude
        tstar_K = self.params.teff.to('K').magnitude
        pos0 = Quantity(0.0, 'au').to('cm').magnitude
        pos_cgs = [pos0, pos0, pos0]  # Always at origin
        nwav = self.params.n_lambda

        # Build wavelength grid (matches wavelength_micron.inp)
        waves_micron = build_wavelength_grid(
            self.params.lambda_min,
            self.params.lambda_max,
            nwav,
            spacing='log',
        )

        stars = []
        stars.append({'R_cm': rstar_cgs, 'M_g': mstar_cgs, 'T_K': tstar_K})

        hotspot = accretion_hotspot(self.params)
        if hotspot is not None:
            hotspot_radius, hotspot_temperature = hotspot
            stars.append({'R_cm': hotspot_radius, 'M_g': mstar_cgs, 'T_K': hotspot_temperature})

        with open(filepath, 'w') as f:
            f.write('2\n')
            f.write(f'{len(stars)} {nwav}\n')
            for s in stars:
                f.write(f"{s['R_cm']:13.6e} {s['M_g']:13.6e} ")
                f.write(f"{pos_cgs[0]:13.6e} {pos_cgs[1]:13.6e} {pos_cgs[2]:13.6e}\n")
            for wav in waves_micron:
                f.write(f'{wav:13.6e}\n')
            for s in stars:
                f.write(f"{-s['T_K']:13.6e}\n")
        
        self.written_files['stars.inp'] = filepath
        logger.info(f"Wrote stars file: {filepath}")
    
    def write_radmc3d_inp(
        self,
        output_dir: str | Path = '.',
        incl_dust: int = 1,
        incl_lines: int = 0,
        nphot: Optional[int] = None,
        nphot_scat: Optional[int] = None,
        nphot_mono: Optional[int] = None,
        scattering_mode_max: Optional[int] = None,
        modified_random_walk: int = 1,
        setthreads: Optional[int] = None,
    ) -> None:
        """Write radmc3d.inp control file.
        
        Args:
            output_dir: Directory to write the file
            incl_dust: Include dust (1=yes, 0=no)
            incl_lines: Include lines (1=yes, 0=no)
            nphot: Number of photons for thermal Monte Carlo
            nphot_scat: Number of photons for scattering Monte Carlo
            scattering_mode_max: Scattering mode (0=no scat, 1=isotropic, etc.)
            modified_random_walk: Use modified random walk (1=yes, 0=no)
            setthreads: Number of OpenMP threads
        """
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'config')
        filepath = output_dir / 'radmc3d.inp'

        if nphot is None:
            nphot = int(self.params.nphot_thermal)
        if nphot_scat is None:
            nphot_scat = int(self.params.nphot_scat)
        if nphot_mono is None:
            nphot_mono = int(getattr(self.params, 'nphot_mono', self.params.nphot_thermal))
        if scattering_mode_max is None:
            scattering_mode_max = self.params.scat_mode
        if setthreads is None:
            setthreads = self.params.nbcores
        line_params = diskbridge.canonicalize_line_params(self.params)
        line_modes = {int(mode) for mode in line_params["line_mode"]}
        if len(line_modes) != 1:
            raise ValueError(
                "RADMC-3D uses one global lines_mode per run; got "
                f"{sorted(line_modes)} from params."
            )
        line_mode = next(iter(line_modes))
        
        with open(filepath, 'w') as f:
            f.write(f'incl_dust = {incl_dust}\n')
            f.write(f'incl_lines = {incl_lines}\n')
            f.write(f'lines_mode = {line_mode}\n')
            f.write(f'nphot = {nphot}\n')
            f.write(f'nphot_scat = {nphot_scat}\n')
            f.write(f'nphot_mono = {nphot_mono}\n')
            f.write(f'scattering_mode_max = {scattering_mode_max}\n')
            f.write(f'modified_random_walk = {modified_random_walk}\n')
            f.write(f'setthreads = {setthreads}\n')
            f.write('rto_style = 3\n')
        
        self.written_files['radmc3d.inp'] = filepath
        logger.info(f"Wrote radmc3d.inp control file: {filepath}")
    
    def write_dust_density(
        self,
        output_dir: str | Path = '.',
    ) -> None:
        """Write binary ``dust_density.binp`` for all configured dust bins.

        Parameters
        ----------
        output_dir : str or pathlib.Path, optional
            Directory in which to write ``dust_density.binp``.
        """
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'dust')

        if self.model.dust is None:
            raise ValueError("Model has no dust data")

        nbin = self.model.dust.nbin
        if nbin == 0:
            raise ValueError("Model has no dust bins defined")

        mesh = self.model.mesh
        if mesh is None:
            raise ValueError("Model has no mesh defined")

        ncells = int(np.prod(mesh.shape))
        filepath = output_dir / 'dust_density.binp'

        with open(filepath, 'wb') as f:
            # Header: format_number, precision(8=double), ncells, nbin
            np.array([1, 8, ncells, nbin], dtype=np.int64).tofile(f)
            for ibin in range(nbin):
                bin_data = self.model.dust.bins[f"bin_{ibin}"]
                rho_field = bin_data['density']
                rho_cgs = np.asarray(rho_field.data.to_base_units().magnitude)
                rho_flat = self.flatten_scalar_to_radmc_order(
                    mesh,
                    rho_cgs,
                    axis_order=rho_field.axis_order,
                )
                rho_flat.astype(np.float64).tofile(f)

        self.written_files['dust_density.binp'] = filepath
        logger.info(f"Wrote dust density file: {filepath}")
    
    def write_dustopac(
        self,
        output_dir: str | Path = '.',
        species_names: Optional[List[str]] = None,
        scattering_mode: Optional[int] = None,
    ) -> None:
        """Write dustopac.inp file.
        
        Args:
            output_dir: Directory to write the file
            species_names: One name per bin, defaulting to each bin opacity species
            scattering_mode: Scattering mode (0=no scat, >=3=full matrix)
        """
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'opacity')
        filepath = output_dir / 'dustopac.inp'
        
        if self.model.dust is None:
            raise ValueError("Model has no dust data")
        
        nbin = self.model.dust.nbin
        if species_names is None:
            species_names = [self.model.dust.bins[f"bin_{i}"].opacity_species for i in range(nbin)]
        if len(species_names) != nbin or len(set(species_names)) != nbin:
            raise ValueError("dustopac species must contain one unique name per dust bin")
        if scattering_mode is None:
            scattering_mode = self.params.scat_mode

        # Determine input style based on scattering mode
        inputstyle = 10 if scattering_mode >= 3 else 1
        
        with open(filepath, 'w') as f:
            f.write('2\n')  # Format number
            f.write(f'{nbin}\n')
            f.write('-' * 77 + '\n')
            
            for i, name in enumerate(species_names):
                f.write(f'{inputstyle}\n')
                f.write('0\n')  # 0=thermal grains
                f.write(f'{name}\n')
                f.write('-' * 77 + '\n')
        
        self.written_files['dustopac.inp'] = filepath
        logger.info(f"Wrote dustopac.inp file: {filepath}")
    
    def compute_and_write_dust_opacities(
        self,
        output_dir: str | Path = '.',
        *,
        scattering_mode: Optional[int] = None,
        executable: Optional[str | Path] = None,
        threads: Optional[int] = None,
    ) -> list[Path]:
        """Generate native Optool opacity tables for every dust bin.

        Parameters
        ----------
        output_dir : str or pathlib.Path, optional
            Base output directory, using the writer's input layout.
        scattering_mode : int, optional
            RADMC-3D mode; modes at least three select full scattering matrices.
            Defaults to the configured scattering mode.
        executable : str or pathlib.Path, optional
            Optool executable; otherwise use OPTOOL_EXECUTABLE or PATH.
        threads : int, optional
            OpenMP threads per Optool process. Defaults to ``params.nbcores``.

        Returns
        -------
        list of pathlib.Path
            Native opacity tables in the same order as the dust-density bins.

        Notes
        -----
        Each bin uses its component's DustOpacity configuration and resolved
        material density. Wavelengths follow the model wavelength parameters.
        """
        if self.model.dust is None:
            raise ValueError("Model has no dust data")
        if scattering_mode is None:
            scattering_mode = self.params.scat_mode
        if threads is None:
            threads = int(self.params.nbcores)
        output_dir = self._get_output_dir(Path(output_dir), 'opacity')
        wavelengths = Quantity(
            build_wavelength_grid(
                self.params.lambda_min,
                self.params.lambda_max,
                self.params.n_lambda,
                spacing='log',
            ),
            'micron',
        )
        paths = []
        for ibin in range(self.model.dust.nbin):
            dust_bin = self.model.dust.bins[f"bin_{ibin}"]
            path = write_dust_opacity(
                dust_bin.opacity,
                dust_bin.size,
                wavelengths,
                output_dir,
                species_name=dust_bin.opacity_species,
                scattering_mode=scattering_mode,
                threads=threads,
                executable=executable,
                opacity_dir=self.params.opacity_dir,
                bulk_density=dust_bin.density_material,
            )
            opposite = "dustkappa" if scattering_mode >= 3 else "dustkapscatmat"
            self.written_files.pop(f"{opposite}_{dust_bin.opacity_species}.inp", None)
            self.written_files[path.name] = path
            paths.append(path)
        logger.info("Wrote %d Optool opacity files", len(paths))
        return paths

    def write_all_input_files(
        self,
        output_dir: str | Path = '.',
        scattering_mode: Optional[int] = None,
        nphot: Optional[int] = None,
        nphot_scat: Optional[int] = None,
        setthreads: Optional[int] = None,
    ) -> None:
        """Write the grid, sources, dust density and RADMC-3D controls.
        
        Args:
            output_dir: Directory to write all files
            scattering_mode: Scattering mode (0=none, >=3=full matrix)
            nphot: Number of photons for Monte Carlo
            nphot_scat: Number of photons for scattering Monte Carlo
            setthreads: Number of OpenMP threads
        """
        logger.info(f"Writing all RADMC-3D input files to {output_dir}")

        # Fill defaults from global parameter set if not explicitly given
        if scattering_mode is None:
            scattering_mode = self.params.scat_mode
        if nphot is None:
            nphot = int(self.params.nphot_thermal)
        if nphot_scat is None:
            nphot_scat = int(self.params.nphot_scat)
        if setthreads is None:
            setthreads = self.params.nbcores
        
        # Write grid files
        self.write_amr_grid(output_dir)
        self.write_wavelength_grid(output_dir)
        
        # Write stellar source
        self.write_stars(output_dir)
        
        # Write dust data
        if self.model.dust is not None and self.model.dust.nbin > 0:
            self.write_dust_density(output_dir)
            self.write_dustopac(output_dir, scattering_mode=scattering_mode)
            
        ensure_microturbulence_field(self.model, self.params)
        if self.model.gas is not None and MICROTURBULENCE_FIELD in self.model.gas:
            self.write_microturbulence(output_dir)
        
        # Write control file
        self.write_radmc3d_inp(
            output_dir,
            scattering_mode_max=scattering_mode,
            nphot=nphot,
            nphot_scat=nphot_scat,
            setthreads=setthreads,
        )

        logger.info("All RADMC-3D input files written successfully")

    def write_model_inputs(
        self,
        output_dir: str | Path = '.',
        *,
        compute_opacities: bool = True,
        include_gas_velocity: bool = True,
        include_external_source: Optional[bool] = None,
        executable: Optional[str | Path] = None,
        **kwargs,
    ) -> None:
        """Write model inputs and generate the configured Optool opacities.

        Parameters
        ----------
        output_dir : str or pathlib.Path, optional
            Base directory using the writer's input layout.
        compute_opacities : bool, optional
            Generate native opacity tables, by default True.
        include_gas_velocity : bool, optional
            Write the gas velocity field, by default True.
        include_external_source : bool, optional
            Write the configured external radiation source. Defaults to the
            external-UV parameter.
        executable : str or pathlib.Path, optional
            Optool executable; otherwise use OPTOOL_EXECUTABLE or PATH.
        **kwargs
            Control options accepted by ``write_all_input_files``. The same
            scattering mode and thread count are used for opacity generation.
        """
        self.write_all_input_files(output_dir, **kwargs)

        if include_gas_velocity:
            self.write_gas_velocity(output_dir)

        if include_external_source is None:
            include_external_source = bool(getattr(self.params, "external_uv", False))
        if include_external_source:
            self.write_external_source(output_dir)

        if compute_opacities and self.model.dust is not None and self.model.dust.nbin > 0:
            self.compute_and_write_dust_opacities(
                output_dir,
                scattering_mode=kwargs.get("scattering_mode"),
                threads=kwargs.get("setthreads"),
                executable=executable,
            )
    
    def _planck_B_nu(self, nu_hz: np.ndarray, T: float) -> np.ndarray:
        nu = np.asarray(nu_hz, dtype=float)
        x = H_CGS * nu / (K_B_CGS * float(T))
        x = np.clip(x, 1.0e-10, 1.0e3)
        prefac = 2.0 * H_CGS * nu**3 / C_CGS**2
        with np.errstate(over="ignore"):
            return prefac / np.expm1(x)

    def _load_leiden_draine_i_nu(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        data = np.loadtxt(str(path), comments="#")
        lam_nm = data[:, 0]
        photon_flux_nm = data[:, 1]
        lam_cm = lam_nm * 1.0e-7
        e_ph = H_CGS * C_CGS / lam_cm
        # table is photons s^-1 cm^-2 nm^-1
        # convert nm^-1 -> cm^-1, then divide by 4pi for isotropic intensity
        i_lambda = photon_flux_nm * e_ph / 1.0e-7 / (4.0 * np.pi)
        # I_nu = I_lambda * lambda^2 / c
        i_nu = i_lambda * lam_cm**2 / C_CGS
        order = np.argsort(lam_cm)
        return lam_cm[order], i_nu[order]

    def _load_mmp83_ir_i_nu(self, lam_cm: np.ndarray, path: Path) -> np.ndarray:
        data = np.loadtxt(str(path), comments="#")
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError(f"Invalid MMP83 IR table: {path}")
        lam_tab_cm = np.asarray(data[:, 0], dtype=float) * 1.0e-4
        i_nu_tab = np.asarray(data[:, 1], dtype=float)
        order = np.argsort(lam_tab_cm)
        lam_tab_cm = lam_tab_cm[order]
        i_nu_tab = i_nu_tab[order]

        i_ir = np.zeros_like(lam_cm, dtype=float)
        m = (lam_cm >= lam_tab_cm.min()) & (lam_cm <= lam_tab_cm.max())
        if np.any(m):
            good = (i_nu_tab > 0.0) & np.isfinite(i_nu_tab)
            i_ir[m] = np.exp(
                np.interp(
                    np.log(lam_cm[m]),
                    np.log(lam_tab_cm[good]),
                    np.log(i_nu_tab[good]),
                )
            )
        return i_ir

    def _integrate_i_nu(self, i_nu: np.ndarray, nu_hz: np.ndarray) -> float:
        i_nu = np.asarray(i_nu, dtype=float)
        nu = np.asarray(nu_hz, dtype=float)
        order = np.argsort(nu)
        return float(np.trapezoid(i_nu[order], nu[order]))

    def _compute_chi_ir(
        self,
        i_uv: np.ndarray,
        i_ir_shape: np.ndarray,
        i_cmb: np.ndarray,
        nu_hz: np.ndarray,
        T_back: float,
    ) -> float:
        target = SIGMA_SB_CGS / np.pi * float(T_back) ** 4
        base = self._integrate_i_nu(i_uv + i_cmb, nu_hz)
        ir_unit = self._integrate_i_nu(i_ir_shape, nu_hz)
        if not np.isfinite(ir_unit) or ir_unit <= 0.0:
            return 0.0
        chi_ir = max((target - base) / ir_unit, 0.0)
        return float(chi_ir)

    def _make_external_i_nu(
        self,
        lam_cm: np.ndarray,
        chi: float,
        isrf_path: Path,
        ir_path: Path,
        include_ir_background: bool = True,
        T_back_ir: float = 10.0,
        include_cmb: bool = True,
    ) -> np.ndarray:
        """Build external RADMC-3D boundary intensity I_nu.

        The Draine/Leiden UV-optical-NIR ISRF is scaled by ``chi``. The MMP83
        IR component is scaled so the total external intensity corresponds to
        ``T_back_ir``. The CMB component is unscaled.
        """
        lam_cm = np.asarray(lam_cm, dtype=float)
        nu = C_CGS / lam_cm
        lam_tab_cm, i_nu_tab = self._load_leiden_draine_i_nu(isrf_path)
        i_draine = np.zeros_like(lam_cm)
        m = (lam_cm >= lam_tab_cm.min()) & (lam_cm <= lam_tab_cm.max())
        if np.any(m):
            good = i_nu_tab > 0.0
            i_draine[m] = np.exp(
                np.interp(
                    np.log(lam_cm[m]),
                    np.log(lam_tab_cm[good]),
                    np.log(i_nu_tab[good]),
                )
            )
        i_uv = float(chi) * i_draine
        i_cmb = self._planck_B_nu(nu, T_CMB) if include_cmb else np.zeros_like(lam_cm)
        i_ir_shape = (
            self._load_mmp83_ir_i_nu(lam_cm, ir_path)
            if include_ir_background
            else np.zeros_like(lam_cm)
        )
        chi_ir = (
            self._compute_chi_ir(i_uv, i_ir_shape, i_cmb, nu, T_back_ir)
            if include_ir_background
            else 0.0
        )

        # External field:
        # I_ext = chi_uv * I_Draine/Leiden + chi_ir * I_MMP83_IR + B_nu(T_CMB).
        # chi_ir is chosen so that int I_ext dnu = sigma/pi * T_back**4,
        # following the DIANA/ProDiMo background-field prescription, except that
        # we retain the Draine/Leiden UV field for consistency with the chemistry.
        i_total = i_uv + chi_ir * i_ir_shape + i_cmb
        i_total = np.where(np.isfinite(i_total), i_total, 0.0)
        i_total = np.maximum(i_total, 0.0)
        return i_total

    def _external_source_content(
        self,
        output_dir: str | Path = '.',
        chi: Optional[float] = None,
        isrf_path: str | Path = 'ISRF.dat',
    ) -> tuple[Path, str]:
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'external')
        data_dir = Path(__file__).resolve().parents[3] / 'data'
        isrf_name = Path(isrf_path).name
        isrf_path = data_dir / isrf_name
        isrf_file = isrf_path
        mmp83_file = data_dir / MMP83_IR_TABLE
        if not isrf_file.exists():
            raise FileNotFoundError(f"Missing external UV table: {isrf_file}")
        if not mmp83_file.exists():
            raise FileNotFoundError(f"Missing MMP83 IR table: {mmp83_file}")
        wav_file = output_dir / 'wavelength_micron.inp'
        lam_um = read_wavelength_file(wav_file)
        include_ir_background = bool(getattr(self.params, "external_ir_background", True))
        if np.max(lam_um) < 3000.0 and include_ir_background:
            raise ValueError(
                "MMP83 IR background normalization requires lambda_max >= 3000 micron."
            )
        lam_cm = lam_um * 1.0e-4
        if chi is None:
            chi_val = float(getattr(self.params, 'external_uv_chi', 1.0))
        else:
            chi_val = float(chi)
        i_nu_scaled = self._make_external_i_nu(
            lam_cm,
            chi=chi_val,
            isrf_path=isrf_file,
            ir_path=mmp83_file,
            include_ir_background=include_ir_background,
            T_back_ir=float(
                getattr(self.params, "external_ir_Tback", Quantity(10.0, "K"))
                .to("K")
                .magnitude
            ),
            include_cmb=bool(getattr(self.params, "external_cmb", True)),
        )
        filepath = output_dir / 'external_source.inp'
        lines = ['2', str(lam_um.size)]
        lines.extend(f"{w:13.6e}" for w in lam_um)
        lines.extend(f"{val:13.6e}" for val in i_nu_scaled)
        return filepath, "\n".join(lines) + "\n"

    def write_external_source(
        self,
        output_dir: str | Path = '.',
        chi: Optional[float] = None,
        isrf_path: str | Path = 'ISRF.dat',
    ) -> None:
        filepath, content = self._external_source_content(
            output_dir,
            chi=chi,
            isrf_path=isrf_path,
        )
        filepath.write_text(content)
        self.written_files['external_source.inp'] = filepath
        logger.info(f"Wrote external_source.inp file: {filepath}")

    def ensure_external_source(
        self,
        output_dir: str | Path = '.',
        chi: Optional[float] = None,
        isrf_path: str | Path = 'ISRF.dat',
    ) -> Path:
        """Write a missing configured external source or validate an existing one.

        Parameters
        ----------
        output_dir : str or pathlib.Path, optional
            RADMC-3D model directory or direct input directory.
        chi : float, optional
            External UV scaling. The configured value is used when omitted.
        isrf_path : str or pathlib.Path, optional
            Name of the packaged external UV spectrum.

        Returns
        -------
        pathlib.Path
            Validated or newly written external-source path.

        Raises
        ------
        RuntimeError
            If an existing source differs from the configured spectrum.
        """
        filepath, expected = self._external_source_content(
            output_dir,
            chi=chi,
            isrf_path=isrf_path,
        )
        if filepath.exists():
            if not filepath.is_file() or filepath.read_text() != expected:
                raise RuntimeError(
                    "Existing external source does not match the configured "
                    f"spectrum: {filepath}. Remove the run directory before rerunning."
                )
            return filepath
        filepath.write_text(expected)
        self.written_files['external_source.inp'] = filepath
        logger.info("Wrote external_source.inp file: %s", filepath)
        return filepath

    def write_gas_temperature(
        self,
        temperature: Quantity,
        output_dir: str | Path = '.',
    ) -> None:
        """Write binary gas temperature to ``gas_temperature.binp``.

        Parameters
        ----------
        temperature : Quantity
            Gas temperature field in K, matching ``model.mesh.shape``.
        output_dir : str or pathlib.Path, optional
            Directory to write file (default: '.').
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fpath = output_dir / 'gas_temperature.binp'

        temp = np.asarray(temperature.to('K').magnitude)

        mesh = self.model.mesh
        if mesh is None:
            raise ValueError('Model has no mesh defined')
        temp_flat = self.flatten_scalar_to_radmc_order(mesh, temp)
        ncells = temp_flat.size

        logger.info(
            f"Writing gas temperature to {fpath}: {ncells} cells, "
            f"T_range=[{temp.min():.1f}, {temp.max():.1f}] K"
        )

        with open(fpath, 'wb') as f:
            np.array([1, 8, ncells], dtype=np.int64).tofile(f)
            temp_flat.astype(np.float64).tofile(f)

        self.written_files[fpath.name] = fpath
        logger.info(f"Wrote {fpath}")

    def write_dust_temperature(
        self,
        temperature: Quantity,
        output_dir: str | Path = '.',
        nspec: int = 1,
    ) -> None:
        """Write dust temperature to binary ``dust_temperature.bdat``.

        Parameters
        ----------
        temperature : Quantity
            Dust temperatures in K, shape ``(nspec, *model.mesh.shape)``.
            A mesh-shaped array is accepted only for a single species.
        output_dir : str or Path, optional
            Directory to write file (default: '.')
        nspec : int, optional
            Number of dust species in the file header (default: 1)

        Notes
        -----
        Writes binary format dust_temperature.bdat. The file format matches what
        RadData._readScalarFieldBinary() expects: header [iformat=1, prec=8, ncells, nspec], then values.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fpath = output_dir / 'dust_temperature.bdat'

        temp = np.asarray(temperature.to('K').magnitude)

        mesh = self.model.mesh
        if mesh is None:
            raise ValueError('Model has no mesh defined')

        nspec_i = int(nspec)
        if nspec_i <= 0:
            raise ValueError(f'nspec must be > 0, got {nspec_i}')

        if temp.ndim not in (3, 4):
            raise ValueError(
                f"dust_temperature must be 3D (single species) or 4D (nspec, ...), got shape={temp.shape}"
            )

        if temp.ndim == 3 and nspec_i != 1:
            raise ValueError("Multiple dust species require a separate temperature array for each bin")
        if temp.shape[-3:] != tuple(mesh.shape):
            raise ValueError(
                f"Dust temperature spatial shape {temp.shape[-3:]} does not match mesh {mesh.shape}"
            )

        if temp.ndim == 4 and int(temp.shape[0]) != nspec_i:
            raise ValueError(
                f"dust_temperature nspec mismatch: nspec={nspec_i}, temperature.shape[0]={int(temp.shape[0])}"
            )

        ncells = int(np.prod(mesh.shape))
        species_arrays = (temp,) if temp.ndim == 3 else tuple(temp[ispec, ...] for ispec in range(nspec_i))

        logger.info(
            f"Writing dust temperature to {fpath}: {ncells} cells, nspec={nspec_i}, "
            f"T_range=[{float(np.min(temp)):.1f}, {float(np.max(temp)):.1f}] K"
        )

        # Write binary format: header [iformat=1, prec=8, ncells, nspec], then data
        with open(fpath, 'wb') as f:
            np.array([1, 8, ncells, nspec_i], dtype=np.int64).tofile(f)
            for temp_s in species_arrays:
                temp_s_flat = self.flatten_scalar_to_radmc_order(mesh, temp_s)
                if int(temp_s_flat.size) != ncells:
                    raise ValueError(
                        f"dust_temperature ncells mismatch: got {int(temp_s_flat.size)}, expected {ncells}"
                    )
                temp_s_flat.astype(np.float64).tofile(f)

        self.written_files[fpath.name] = fpath
        logger.info(f"Wrote {fpath}")

    def write_number_density(
        self,
        molecule: str,
        number_density: Quantity,
        output_dir: str | Path = '.',
    ) -> None:
        """Write binary molecular number density to ``numberdens_<molecule>.binp``."""
        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'molecule')

        mol_lower = str(molecule).lower()
        n_dens = np.asarray(number_density.to('cm^-3').magnitude)

        mesh = self.model.mesh
        if mesh is None:
            raise ValueError('Model has no mesh defined')

        n_dens_flat = self.flatten_scalar_to_radmc_order(mesh, n_dens)
        ncells = int(n_dens_flat.size)

        fpath = output_dir / f'numberdens_{mol_lower}.binp'
        with open(fpath, 'wb') as f:
            np.array([1, 8, ncells], dtype=np.int64).tofile(f)
            n_dens_flat.astype(np.float64).tofile(f)

        self.written_files[fpath.name] = fpath
        logger.info(f'Wrote {fpath}')

    def write_microturbulence(
        self,
        vturb: Optional[Quantity | str | Path] = None,
        output_dir: str | Path = '.',
    ) -> None:
        """Write RADMC-3D microturbulent linewidth to ``microturbulence.binp``.

        If ``vturb`` is omitted, ``model.gas["microturbulence"]`` is used.
        Values are written in cm/s.
        """
        if isinstance(vturb, (str, Path)) and output_dir == '.':
            output_dir = vturb
            vturb = None

        if vturb is None:
            if self.model.gas is None or MICROTURBULENCE_FIELD not in self.model.gas:
                raise KeyError(
                    "Cannot infer microturbulence field; "
                    "model.gas['microturbulence'] is missing"
                )
            vturb = self.model.gas[MICROTURBULENCE_FIELD].data

        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'gas')

        vturb_cgs = np.asarray(vturb.to('cm/s').magnitude)

        mesh = self.model.mesh
        if mesh is None:
            raise ValueError('Model has no mesh defined')
        vturb_flat = np.asarray(
            self.flatten_scalar_to_radmc_order(mesh, vturb_cgs),
            dtype=np.float64,
        )
        ncells = int(vturb_flat.size)

        fpath = output_dir / 'microturbulence.binp'
        logger.info(f"Writing microturbulence (binary) to {fpath}: {ncells} cells")
        with open(fpath, 'wb') as f:
            np.array([1, 8, ncells], dtype=np.int64).tofile(f)
            vturb_flat.astype(np.float64).tofile(f)

        self.written_files[fpath.name] = fpath
        logger.info(f"Wrote {fpath}")
        
    def write_gas_velocity(
        self,
        vr: Optional[Quantity | str | Path] = None,
        vtheta: Optional[Quantity] = None,
        vphi: Optional[Quantity] = None,
        output_dir: str | Path = '.',
    ) -> None:
        """Write binary gas velocity to ``gas_velocity.binp``.
        
        Parameters
        ----------
        vr : Quantity or str or Path, optional
            Radial velocity component, shape (nx, ny, nz). If omitted, this is
            read from ``self.model.gas['vr']``. For convenience,
            ``write_gas_velocity(output_dir)`` is also accepted.
        vtheta : Quantity, optional
            Theta velocity component, shape (nx, ny, nz). If omitted, this is
            read from ``self.model.gas['vtheta']``.
        vphi : Quantity, optional
            Phi velocity component, shape (nx, ny, nz). If omitted, this is
            read from ``self.model.gas['vphi']``.
        output_dir : str or Path, optional
            Directory to write file (default: '.')
            
        Notes
        -----
        Writes binary gas velocity in cm/s for RADMC-3D line transfer.
        Velocities are ordered in RADMC-3D cell order matching the grid.
        """
        if (
            isinstance(vr, (str, Path))
            and vtheta is None
            and vphi is None
            and output_dir == '.'
        ):
            output_dir = vr
            vr = None

        mesh = self.model.mesh
        if mesh is None:
            raise ValueError('Model has no mesh defined')

        if vr is None and vtheta is None and vphi is None:
            if self.model.gas is None:
                raise ValueError(
                    "Model has no gas submodel; cannot infer gas velocity fields"
                )
            if mesh.coord_system == "spherical":
                component_names = ("vr", "vtheta", "vphi")
            elif mesh.coord_system == "cartesian":
                component_names = ("vx", "vy", "vz")
            else:
                raise ValueError(f'Unsupported coordinate system: {mesh.coord_system}')
            missing = [
                name
                for name in component_names
                if name not in self.model.gas
            ]
            if missing:
                raise KeyError(
                    "Cannot infer gas velocity fields from model.gas; missing "
                    + ", ".join(repr(name) for name in missing)
                )
            vr = self.model.gas[component_names[0]].data
            vtheta = self.model.gas[component_names[1]].data
            vphi = self.model.gas[component_names[2]].data
        elif vr is None or vtheta is None or vphi is None:
            raise ValueError(
                "Provide all three velocity components, "
                "or omit all of them to use model.gas fields"
            )

        base_dir = Path(output_dir)
        output_dir = self._get_output_dir(base_dir, 'gas')
        
        # Convert to cm/s and drop units so we work with plain floats
        vr_cgs = vr.to('cm/s').magnitude
        vtheta_cgs = vtheta.to('cm/s').magnitude
        vphi_cgs = vphi.to('cm/s').magnitude
        
        vectors = self.flatten_vector_to_radmc_order(
            mesh,
            (np.asarray(vr_cgs), np.asarray(vtheta_cgs), np.asarray(vphi_cgs)),
        )
        ncells = vectors.shape[0]
        
        fpath = output_dir / 'gas_velocity.binp'
        logger.info(f"Writing gas velocity (binary) to {fpath}: {ncells} cells")
        
        with open(fpath, 'wb') as f:
            np.array([1, 8, ncells], dtype=np.int64).tofile(f)
            vectors.tofile(f)
        
        # Track the written file
        self.written_files[fpath.name] = fpath
        logger.info(f"Wrote {fpath}")
