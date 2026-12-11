"""
Visser+2009 CO shielding functions with bundled reference tables.

- Loads the bundled Leiden CO shielding tables without network access.
- Can populate an explicitly supplied custom data directory from the archive.
- Parses a selected file into shielding grids for isotopologues.
- Provides interpolated theta(Nco, Nh2, b) factors.

Leiden source + naming convention:
  shield.A.B.C-D-E.dat
  A: b (km/s), B: Tex (K), C/D/E: isotope ratios
  Archive URL from Leiden CO photodissociation page.

References:
  Visser+2009 A&A 503, 323
  Leiden CO shielding archive: CO_shielding_functions.zip
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import re
import zipfile
import urllib.request

import numpy as np
from numba import njit, prange

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VISSER_DATA_DIR = PACKAGE_ROOT / "data" / "visser"


# Leiden archive URL (public)
LEIDEN_CO_ZIP = (
    "https://home.strw.leidenuniv.nl/~ewine/photo/data/"
    "CO_photodissociation/CO_shielding_functions.zip"
)

ArrayLike = Union[float, np.ndarray]

N_SHIELD_MIN = 1.0e10


@njit(cache=True, inline="always")
def _axis_bracket(axis: np.ndarray, value: float) -> tuple[int, float]:
    """Return the lower cell index and interpolation fraction."""
    if value <= axis[0]:
        lo = 0
    elif value >= axis[-1]:
        lo = axis.size - 2
    else:
        lo = int(np.searchsorted(axis, value, side="right")) - 1
    frac = (value - axis[lo]) / (axis[lo + 1] - axis[lo])
    return lo, frac


@njit(cache=True, inline="always")
def _bilinear_log_theta(
    log_theta: np.ndarray,
    log_nco_axis: np.ndarray,
    log_nh2_axis: np.ndarray,
    log_nco: float,
    log_nh2: float,
) -> float:
    """Evaluate one log-theta grid with linear extrapolation at its edges."""
    i, tx = _axis_bracket(log_nco_axis, log_nco)
    j, ty = _axis_bracket(log_nh2_axis, log_nh2)
    low = (1.0 - tx) * log_theta[i, j] + tx * log_theta[i + 1, j]
    high = (1.0 - tx) * log_theta[i, j + 1] + tx * log_theta[i + 1, j + 1]
    return (1.0 - ty) * low + ty * high


@njit(cache=True, parallel=True)
def _eval_log_theta_2d_kernel(
    log_nco: np.ndarray,
    log_nh2: np.ndarray,
    log_nco_axis: np.ndarray,
    log_nh2_axis: np.ndarray,
    log_theta: np.ndarray,
) -> np.ndarray:
    """Evaluate one 2-D log-theta grid for flattened log10 column arrays."""
    out = np.empty(log_nco.size, dtype=np.float64)
    for idx in prange(log_nco.size):
        theta = np.exp(
            _bilinear_log_theta(
                log_theta,
                log_nco_axis,
                log_nh2_axis,
                log_nco[idx],
                log_nh2[idx],
            )
        )
        out[idx] = min(max(theta, 0.0), 1.0)
    return out


@njit(cache=True, parallel=True)
def _theta_fixed_b_kernel(
    nco: np.ndarray,
    nh2: np.ndarray,
    log_nco_axis: np.ndarray,
    log_nh2_axis: np.ndarray,
    log_theta: np.ndarray,
) -> np.ndarray:
    """Evaluate one fixed-b Visser table for flattened, unitless column arrays."""
    out = np.empty(nco.size, dtype=np.float64)
    for idx in prange(nco.size):
        nco_i = nco[idx]
        nh2_i = nh2[idx]
        if nco_i < N_SHIELD_MIN and nh2_i < N_SHIELD_MIN:
            out[idx] = 1.0
            continue
        log_nco = np.log10(max(nco_i, N_SHIELD_MIN))
        log_nh2 = np.log10(max(nh2_i, N_SHIELD_MIN))
        theta = np.exp(
            _bilinear_log_theta(
                log_theta,
                log_nco_axis,
                log_nh2_axis,
                log_nco,
                log_nh2,
            )
        )
        out[idx] = min(max(theta, 0.0), 1.0)
    return out


@njit(cache=True, parallel=True)
def _theta_interpolated_b_kernel(
    nco: np.ndarray,
    nh2: np.ndarray,
    b_kms: np.ndarray,
    b_default: float,
    b_axis: np.ndarray,
    log_nco_axis: np.ndarray,
    log_nh2_axis: np.ndarray,
    log_theta_tables: np.ndarray,
) -> np.ndarray:
    """Evaluate Visser shielding for flattened, unitless input arrays."""
    out = np.empty(nco.size, dtype=np.float64)
    for idx in prange(nco.size):
        nco_i = nco[idx]
        nh2_i = nh2[idx]
        if nco_i < N_SHIELD_MIN and nh2_i < N_SHIELD_MIN:
            out[idx] = 1.0
            continue

        log_nco = np.log10(max(nco_i, N_SHIELD_MIN))
        log_nh2 = np.log10(max(nh2_i, N_SHIELD_MIN))
        b_i = b_kms[idx]
        if np.isnan(b_i):
            b_i = b_default
        b_i = min(max(b_i, b_axis[0]), b_axis[-1])

        if b_axis.size == 1:
            log_theta = _bilinear_log_theta(
                log_theta_tables[0],
                log_nco_axis,
                log_nh2_axis,
                log_nco,
                log_nh2,
            )
        else:
            hi = int(np.searchsorted(b_axis, b_i, side="right"))
            lo = max(hi - 1, 0)
            hi = min(hi, b_axis.size - 1)
            log_theta_lo = _bilinear_log_theta(
                log_theta_tables[lo],
                log_nco_axis,
                log_nh2_axis,
                log_nco,
                log_nh2,
            )
            if lo == hi:
                log_theta = log_theta_lo
            else:
                log_theta_hi = _bilinear_log_theta(
                    log_theta_tables[hi],
                    log_nco_axis,
                    log_nh2_axis,
                    log_nco,
                    log_nh2,
                )
                frac = (b_i - b_axis[lo]) / (b_axis[hi] - b_axis[lo])
                log_theta = (1.0 - frac) * log_theta_lo + frac * log_theta_hi

        theta = np.exp(log_theta)
        out[idx] = min(max(theta, 0.0), 1.0)
    return out


def ensure_visser_tables(
    data_dir: str | Path,
    url: str = LEIDEN_CO_ZIP,
    force: bool = False,
) -> Path:
    """
    Ensure Visser shielding tables exist locally.

    Parameters
    ----------
    data_dir : str or Path
        Target directory to store/extract tables.
    url : str
        Download URL for the Leiden shielding archive.
    force : bool
        Redownload/reextract even if files already exist.

    Returns
    -------
    Path
        Path to extracted data directory.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Quick check: any shield.*.dat already there?
    existing = list(data_dir.glob("shield.*.dat"))
    if existing and not force:
        return data_dir

    zip_path = data_dir / "CO_shielding_functions.zip"
    if force and zip_path.exists():
        zip_path.unlink()

    if not zip_path.exists():
        print(f"[Visser] Downloading shielding archive to {zip_path} ...")
        with urllib.request.urlopen(url) as resp:
            zip_bytes = resp.read()
        zip_path.write_bytes(zip_bytes)

    print(f"[Visser] Extracting {zip_path} to {data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    return data_dir


@dataclass(frozen=True)
class ShieldingGrid2D:
    logNco_grid: np.ndarray        # (nNco,)
    logNh2_grid: np.ndarray        # (nNh2,)
    theta_grid: np.ndarray         # (nNco, nNh2)

    def __post_init__(self):
        lgNco = np.ascontiguousarray(self.logNco_grid, dtype=np.float64)
        lgNh2 = np.ascontiguousarray(self.logNh2_grid, dtype=np.float64)
        th = np.asarray(self.theta_grid, dtype=np.float64)

        if lgNco.size < 2 or lgNh2.size < 2:
            raise ValueError("Visser shielding grid axes must each have at least two points.")
        if th.shape != (lgNco.size, lgNh2.size):
            raise ValueError("theta_grid shape mismatch with axis grids.")

        th = np.clip(th, 1.0e-300, 1.0)
        log_th = np.ascontiguousarray(np.log(th), dtype=np.float64)

        object.__setattr__(self, "logNco_grid", lgNco)
        object.__setattr__(self, "logNh2_grid", lgNh2)
        object.__setattr__(self, "_log_theta", log_th)

    def theta(self, logNco: ArrayLike, logNh2: ArrayLike) -> np.ndarray:
        logNco_arr = np.asarray(logNco, dtype=np.float64)
        logNh2_arr = np.asarray(logNh2, dtype=np.float64)
        a, b = np.broadcast_arrays(logNco_arr, logNh2_arr)
        out = _eval_log_theta_2d_kernel(
            np.ascontiguousarray(a.reshape(-1), dtype=np.float64),
            np.ascontiguousarray(b.reshape(-1), dtype=np.float64),
            self.logNco_grid,
            self.logNh2_grid,
            self._log_theta,
        )
        return out.reshape(a.shape)


class VisserShielding:
    """Loader and interpolator for the Visser CO shielding tables.

    Loads the bundled Leiden reference tables without network access and
    evaluates the shielding factor for an isotopologue as a function of CO
    and H2 column densities and Doppler parameter.

    Parameters
    ----------
    data_dir : str or pathlib.Path, optional
        Custom table directory. The default is the read-only bundled dataset.
    filename : str, optional
        Specific table filename; otherwise select the nearest Doppler parameter.
    b_kms : float, optional
        Requested CO Doppler parameter in km/s, by default 0.3.
    auto_download : bool, optional
        Populate an explicit custom directory from the Leiden archive when
        tables are absent, by default True. Bundled tables never download.

    Examples
    --------
    >>> vis = VisserShielding(data_dir=".../visser_tables")
    >>> theta = vis.theta("co", Nco, Nh2, b_kms=0.3)

    References
    ----------
    Visser et al. 2009, A&A 503, 323; see the shielding guide.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        filename: Optional[str] = None,
        b_kms: float = 0.3,
        auto_download: bool = True,
    ):
        if data_dir is None:
            self.data_dir = DEFAULT_VISSER_DATA_DIR
        else:
            self.data_dir = Path(data_dir)
            if auto_download:
                ensure_visser_tables(self.data_dir)

        self._header_cache: dict[str, tuple[float, float]] = {}

        if filename is None:
            filename = self._select_nearest_b_file(b_kms)

        self.filepath = self.data_dir / filename
        if not self.filepath.exists():
            raise FileNotFoundError(f"Shielding file not found: {self.filepath}")

        self.b_kms = self._header_for_file(self.filepath.name)[0]
        self._grids: Dict[str, ShieldingGrid2D] = self._parse_visser_file(self.filepath)
        self._grid_cache: Dict[str, Dict[str, ShieldingGrid2D]] = {
            self.filepath.name: self._grids
        }
        self._b_family_cache: dict[
            str,
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    # --------- public API ----------

    def available_files(self) -> list[str]:
        return sorted([p.name for p in self.data_dir.glob("shield.*.dat")])

    def theta(
        self,
        isotop: str,
        Nco: ArrayLike,
        Nh2: ArrayLike,
        b_kms: Optional[float] = None,
    ) -> np.ndarray:
        """Evaluate the CO shielding factor for one isotopologue.

        Interpolates the loaded Visser table in ``log10(Nco)`` and
        ``log10(Nh2)``. Cells below the table floor in both columns are treated
        as unshielded (theta = 1).

        Parameters
        ----------
        isotop : str
            One of "co", "13co", "c18o", "c17o" (case-insensitive).
        Nco, Nh2 : float or ndarray
            CO and H2 column densities [cm^-2]; broadcast against each other.
        b_kms : float, optional
            Doppler parameter [km/s]. Must match the loaded table; load a
            different file for another value.

        Returns
        -------
        ndarray
            Shielding factor in [0, 1], broadcast to the common input shape.

        Raises
        ------
        KeyError
            If ``isotop`` is not present in the loaded table.
        ValueError
            If ``b_kms`` differs from the loaded table's Doppler parameter.

        References
        ----------
        Visser et al. 2009, A&A 503, 323; see the shielding guide.
        """
        iso = isotop.lower()
        if iso not in self._grids:
            raise KeyError(f"Isotopologue {iso} not in {self.filepath.name}. "
                           f"Available: {list(self._grids)}")

        if b_kms is not None and abs(b_kms - self.b_kms) > 1e-6:
            raise ValueError(
                f"This VisserShielding instance was loaded for b={self.b_kms} km/s. "
                f"Load another file for b={b_kms}."
            )

        Nco_arr = np.asarray(Nco, dtype=np.float64)
        Nh2_arr = np.asarray(Nh2, dtype=np.float64)
        Nco_b, Nh2_b = np.broadcast_arrays(Nco_arr, Nh2_arr)
        grid = self._grids[iso]
        out = _theta_fixed_b_kernel(
            np.ascontiguousarray(Nco_b.reshape(-1), dtype=np.float64),
            np.ascontiguousarray(Nh2_b.reshape(-1), dtype=np.float64),
            grid.logNco_grid,
            grid.logNh2_grid,
            grid._log_theta,
        )
        return out.reshape(Nco_b.shape)

    def theta_interpolated_b(
        self,
        isotop: str,
        Nco: ArrayLike,
        Nh2: ArrayLike,
        b_kms: ArrayLike,
    ) -> np.ndarray:
        """Evaluate shielding with interpolation between bracketing b tables.

        Interpolation is linear in ``b`` and logarithmic in ``theta`` after the
        normal in-table interpolation over ``log10(Nco)`` and ``log10(Nh2)``.
        Files are restricted to the same table family as the loaded file
        (same excitation temperature and isotope-ratio suffix).

        Parameters
        ----------
        isotop : str
            Isotopologue name present in the selected table family.
        Nco, Nh2 : float or ndarray
            CO and H2 column densities [cm^-2]. Inputs are broadcast together.
        b_kms : float or ndarray
            CO Doppler parameter [km/s], broadcast with the column arrays.

        Returns
        -------
        ndarray
            Shielding factor in [0, 1], with the broadcast input shape.

        References
        ----------
        Visser et al. 2009, A&A 503, 323; see the shielding guide.
        """
        iso = isotop.lower()
        bvals, log_nco_axis, log_nh2_axis, log_theta_tables = (
            self._stacked_b_family(iso)
        )
        if bvals.size == 0:
            return self.theta(iso, Nco, Nh2, b_kms=self.b_kms)

        Nco_arr = np.asarray(Nco, float)
        Nh2_arr = np.asarray(Nh2, float)
        b_arr = np.asarray(b_kms, float)
        Nco_b, Nh2_b, b_b = np.broadcast_arrays(Nco_arr, Nh2_arr, b_arr)

        out = _theta_interpolated_b_kernel(
            np.ascontiguousarray(Nco_b.reshape(-1), dtype=np.float64),
            np.ascontiguousarray(Nh2_b.reshape(-1), dtype=np.float64),
            np.ascontiguousarray(b_b.reshape(-1), dtype=np.float64),
            float(self.b_kms),
            bvals,
            log_nco_axis,
            log_nh2_axis,
            log_theta_tables,
        )
        return out.reshape(Nco_b.shape)

    # --------- filename helpers ----------

    @staticmethod
    def _parse_header_b_tex(path: Path) -> tuple[float, float]:
        """Parse CO Doppler width and excitation temperature from table header."""
        b_val = np.nan
        tex_val = np.nan
        with path.open("r") as handle:
            for line in handle:
                if "b(CO,H2,H)" in line:
                    m = re.search(r"=\s*([0-9.]+)", line)
                    if m:
                        b_val = float(m.group(1))
                elif "Tex(CO,H2)" in line:
                    m = re.search(r"=\s*([0-9.]+)", line)
                    if m:
                        tex_val = float(m.group(1))
                elif line.strip() == "N(12CO)":
                    break
                if np.isfinite(b_val) and np.isfinite(tex_val):
                    break
        return b_val, tex_val

    def _header_for_file(self, filename: str) -> tuple[float, float]:
        if filename not in self._header_cache:
            try:
                self._header_cache[filename] = self._parse_header_b_tex(
                    self.data_dir / filename
                )
            except Exception:
                self._header_cache[filename] = (np.nan, np.nan)
        return self._header_cache[filename]

    @staticmethod
    def _parse_co_b_from_file(path: Path) -> float:
        return VisserShielding._parse_header_b_tex(path)[0]

    @staticmethod
    def _parse_co_tex_from_file(path: Path) -> float:
        return VisserShielding._parse_header_b_tex(path)[1]

    @staticmethod
    def _canonical_isotope_family_score(name: str) -> int:
        # The original GOW17 shielding table is Visser Table 5:
        # [12C]/[13C]=69, [16O]/[18O]=557, [18O]/[17O]=3.6.
        return 0 if name.endswith(".69-557-36.dat") else 1

    def _select_nearest_b_file(self, b_kms: float) -> str:
        files = self.available_files()
        if not files:
            raise FileNotFoundError(f"No shield.*.dat files found in {self.data_dir}")

        candidates: list[tuple[float, float, int, str]] = []
        for fname in files:
            b_val, tex_val = self._header_for_file(fname)
            if not np.isfinite(b_val):
                continue
            tex_score = abs(tex_val - 5.0) if np.isfinite(tex_val) else np.inf
            candidates.append(
                (
                    abs(b_val - b_kms),
                    tex_score,
                    self._canonical_isotope_family_score(fname),
                    fname,
                )
            )

        if not candidates:
            raise FileNotFoundError(
                f"No shield.*.dat files with parseable b(CO,H2,H) found in {self.data_dir}"
            )

        candidates.sort()
        return candidates[0][3]

    @staticmethod
    def _table_family(name: str) -> str:
        m = re.match(r"shield\.[^.]+\.(.+)$", name)
        return m.group(1) if m else ""

    def _available_b_family(self) -> tuple[np.ndarray, list[str]]:
        family = self._table_family(self.filepath.name)
        pairs: list[tuple[float, str]] = []
        for fname in self.available_files():
            if self._table_family(fname) != family:
                continue
            b_val, _ = self._header_for_file(fname)
            if np.isfinite(b_val):
                pairs.append((float(b_val), fname))
        pairs.sort(key=lambda item: item[0])
        unique: list[tuple[float, str]] = []
        for b_val, fname in pairs:
            if unique and abs(unique[-1][0] - b_val) <= 1.0e-12:
                continue
            unique.append((b_val, fname))
        if not unique:
            return np.array([], dtype=float), []
        return (
            np.array([item[0] for item in unique], dtype=float),
            [item[1] for item in unique],
        )

    def _grids_for_file(self, filename: str) -> Dict[str, ShieldingGrid2D]:
        if filename not in self._grid_cache:
            self._grid_cache[filename] = self._parse_visser_file(self.data_dir / filename)
        return self._grid_cache[filename]

    def _stacked_b_family(
        self,
        isotop: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return contiguous arrays for the selected isotopologue table family."""
        if isotop in self._b_family_cache:
            return self._b_family_cache[isotop]

        bvals, filenames = self._available_b_family()
        if bvals.size == 0:
            empty = np.empty(0, dtype=np.float64)
            result = (empty, empty, empty, np.empty((0, 0, 0), dtype=np.float64))
            self._b_family_cache[isotop] = result
            return result

        grids = []
        for filename in filenames:
            grids_for_file = self._grids_for_file(filename)
            if isotop not in grids_for_file:
                raise KeyError(
                    f"Isotopologue {isotop} not in {filename}. "
                    f"Available: {list(grids_for_file)}"
                )
            grids.append(grids_for_file[isotop])

        log_nco_axis = np.ascontiguousarray(grids[0].logNco_grid, dtype=np.float64)
        log_nh2_axis = np.ascontiguousarray(grids[0].logNh2_grid, dtype=np.float64)
        if log_nco_axis.size < 2 or log_nh2_axis.size < 2:
            raise ValueError("Visser shielding table axes must each have at least two points")
        for filename, grid in zip(filenames[1:], grids[1:]):
            if not (
                np.array_equal(grid.logNco_grid, log_nco_axis)
                and np.array_equal(grid.logNh2_grid, log_nh2_axis)
            ):
                raise ValueError(
                    "Visser shielding tables in one b family must share column axes; "
                    f"{filename} differs from {filenames[0]}"
                )

        result = (
            np.ascontiguousarray(bvals, dtype=np.float64),
            log_nco_axis,
            log_nh2_axis,
            np.ascontiguousarray(
                np.stack([grid._log_theta for grid in grids], axis=0),
                dtype=np.float64,
            ),
        )
        self._b_family_cache[isotop] = result
        return result

    # --------- parser ----------

    def _parse_visser_file(self, path: Path) -> Dict[str, ShieldingGrid2D]:
        """
        Parse a Visser CO shielding file from Leiden database.

        Actual Leiden format:
          - Header lines: 'n[N(12CO)] = <nNco>', 'n[N(H2)] = <nNh2>'
          - 'N(12CO)' label, then nNco column density values (one per line)
          - 'N(H2)' label, then nNh2 column density values (one per line)
          - Isotopologue blocks: label (e.g. '12C16O'), then theta matrix.
            The Leiden files list one H2 row at a time, with N(CO) varying
            fastest inside each row.
        """
        text = path.read_text()
        lines = text.splitlines()

        # Parse header to get grid sizes
        nNco = None
        nNh2 = None
        for ln in lines:
            if "n[N(12CO)]" in ln and "=" in ln:
                nNco = int(ln.split("=")[1].strip())
            elif "n[N(H2)]" in ln and "=" in ln:
                nNh2 = int(ln.split("=")[1].strip())

        if nNco is None or nNh2 is None:
            raise ValueError(
                f"Could not parse grid dimensions from {path}. "
                f"Expected 'n[N(12CO)] = ...' and 'n[N(H2)] = ...' lines."
            )

        # Find N(12CO) and N(H2) grid sections
        Nco_values = []
        Nh2_values = []
        
        in_nco_section = False
        in_nh2_section = False
        
        for ln in lines:
            stripped = ln.strip()
            
            # Detect section starts
            if stripped == "N(12CO)":
                in_nco_section = True
                in_nh2_section = False
                continue
            elif stripped == "N(H2)":
                in_nco_section = False
                in_nh2_section = True
                continue
            
            # Check if this is an isotopologue label (ends the N(H2) section)
            if in_nh2_section and len(Nh2_values) >= nNh2:
                in_nh2_section = False
            
            # Parse values
            if in_nco_section and len(Nco_values) < nNco:
                try:
                    val = float(stripped)
                    Nco_values.append(val)
                except ValueError:
                    pass
            elif in_nh2_section and len(Nh2_values) < nNh2:
                try:
                    val = float(stripped)
                    Nh2_values.append(val)
                except ValueError:
                    pass

        if len(Nco_values) != nNco or len(Nh2_values) != nNh2:
            raise ValueError(
                f"Grid size mismatch in {path}: expected {nNco} N(CO) and {nNh2} N(H2) "
                f"values, got {len(Nco_values)} and {len(Nh2_values)}"
            )

        # Convert to log10 (Leiden files give actual column densities)
        logNco = np.log10(np.maximum(np.array(Nco_values), 1e-99))
        logNh2 = np.log10(np.maximum(np.array(Nh2_values), 1e-99))

        # Parse isotopologue blocks
        # Isotopologue labels: 12C16O, 13C16O, 12C18O, 12C17O
        isotope_labels = ["12C16O", "13C16O", "12C18O", "12C17O"]
        grids: Dict[str, ShieldingGrid2D] = {}

        for iso_label in isotope_labels:
            # Find the line with this isotopologue
            iso_idx = None
            for i, ln in enumerate(lines):
                if ln.strip() == iso_label:
                    iso_idx = i
                    break
            
            if iso_idx is None:
                continue  # This isotopologue not in file
            
            # Collect all numerical values after the label until we have nNco * nNh2
            all_values = []
            for ln in lines[iso_idx + 1:]:
                stripped = ln.strip()
                # Stop if we hit another isotopologue label or section
                if stripped in isotope_labels or stripped in ["N(12CO)", "N(H2)"]:
                    break
                # Parse all floats on this line
                parts = stripped.split()
                for p in parts:
                    try:
                        all_values.append(float(p))
                    except ValueError:
                        pass
                # Stop if we have enough
                if len(all_values) >= nNco * nNh2:
                    break
            
            if len(all_values) < nNco * nNh2:
                raise ValueError(
                    f"Not enough theta values for {iso_label} in {path}: "
                    f"expected {nNco * nNh2}, got {len(all_values)}"
                )
            
            # Leiden stores the matrix as nNh2 rows of nNco values.  The
            # interpolator expects axes ordered as (Nco, Nh2), so transpose.
            theta_grid = np.array(all_values[:nNco * nNh2]).reshape(nNh2, nNco).T
            
            # Normalize label
            label_norm = (
                iso_label.lower()
                .replace("12c16o", "co")
                .replace("13c16o", "13co")
                .replace("12c18o", "c18o")
                .replace("12c17o", "c17o")
            )
            
            grids[label_norm] = ShieldingGrid2D(logNco, logNh2, theta_grid)

        if not grids:
            raise ValueError(f"No isotopologue blocks parsed from {path}")

        return grids
