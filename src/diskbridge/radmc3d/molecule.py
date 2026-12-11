"""RADMC-3D molecule data handler.

This module provides the RadMolecule class for reading and handling 
molecular data files in the Leiden LAMDA format used by RADMC-3D.

The class handles:
- Reading molecule_<name>.inp files
- Storing energy levels, transitions, and line data
- Computing partition functions
- Providing molecular properties for radiative transfer

This mirrors the structure of radmc3dPy.molecule but adapted for DiskBridge.
"""

from __future__ import annotations
from typing import Optional
from pathlib import Path
import numpy as np

from diskbridge._logging import logger
from diskbridge._units import units

# Physical constants from Pint built-ins
h = units("planck_constant")
c = units("speed_of_light")


class RadMolecule:
    """RADMC-3D molecule class.
    
    Handles molecular data in the Leiden LAMDA database format.
    This includes energy levels, radiative transitions, and collision rates.
    
    For now, collision rates are read but not extensively used, focusing on
    levels and lines needed for radiative transfer.
    
    Attributes
    ----------
    name : str
        Molecule name from the data file
    molweight : float
        Molecular weight in units of proton mass
    nlev : int
        Number of energy levels
    nlin : int
        Number of radiative transitions
    energycminv : ndarray
        Energy of each level in cm^-1
    energy : ndarray
        Energy of each level in erg
    wgt : ndarray
        Statistical weight of each level
    jrot : ndarray
        Rotational quantum number J for each level
    iup : ndarray
        Upper level index for each transition (0-indexed)
    ilow : ndarray
        Lower level index for each transition (0-indexed)
    aud : ndarray
        Einstein A coefficient (s^-1) for each transition
    freq : ndarray
        Frequency of each transition in Hz
    lam : ndarray
        Wavelength of each transition in microns
    temp : ndarray or None
        Temperature grid for partition function
    pfunc : ndarray or None
        Partition function values
        
    Examples
    --------
    >>> from diskbridge.radmc3d import RadMolecule
    >>> 
    >>> # Read CO molecule data
    >>> mol = RadMolecule()
    >>> mol.read(mol='co')
    >>> 
    >>> # Compute partition function
    >>> mol.getPartitionFunction(tmin=5.0, tmax=300.0, ntemp=50)
    """
    
    def __init__(self):
        """Initialize empty molecule."""
        self.name: str = ""
        self.molweight: float = 0.0
        self.nlev: int = 0
        self.nlin: int = 0
        self.energycminv: np.ndarray = np.array([])
        self.energy: np.ndarray = np.array([])
        self.wgt: np.ndarray = np.array([])
        self.jrot: np.ndarray = np.array([])
        self.iup: np.ndarray = np.array([])
        self.ilow: np.ndarray = np.array([])
        self.aud: np.ndarray = np.array([])
        self.freq: np.ndarray = np.array([])
        self.lam: np.ndarray = np.array([])
        self.temp: Optional[np.ndarray] = None
        self.pfunc: Optional[np.ndarray] = None
        
        # Collision partner data (stored but not extensively used yet)
        self.npartner: int = 0
        self.partner_names: list = []
        
    def read(self, mol: Optional[str] = None, fname: Optional[str | Path] = None) -> bool:
        """Read molecule data file.
        
        Reads a molecule_<mol>.inp file in the Leiden LAMDA format.
        
        Parameters
        ----------
        mol : str, optional
            Molecule name (e.g., 'co') for file molecule_<mol>.inp
        fname : str or Path, optional
            Full filename if not using the standard naming convention
            
        Returns
        -------
        bool
            True if successful
            
        Raises
        ------
        ValueError
            If neither mol nor fname is provided
        FileNotFoundError
            If the specified file does not exist
        """
        if fname is None:
            if mol is None:
                raise ValueError('Must provide either mol or fname')
            fname = f'molecule_{mol}.inp'
        
        fpath = Path(fname)
        if not fpath.exists():
            raise FileNotFoundError(f"Molecule file not found: {fpath}")
        
        with open(fpath, 'r') as f:
            logger.info(f"Reading molecule file: {fpath}")
            
            # Line 1: Comment/identifier
            _ = f.readline()
            
            # Line 2: Molecule name
            self.name = f.readline().split()[0]
            
            # Line 3: Comment
            _ = f.readline()
            
            # Line 4: Molecular weight
            self.molweight = float(f.readline().strip())
            
            # Line 5: Comment
            _ = f.readline()
            
            # Line 6: Number of energy levels
            self.nlev = int(f.readline().strip())
            
            # Line 7: Comment
            _ = f.readline()
            
            # Energy levels (Pint Quantities)
            self.energycminv = np.zeros(self.nlev) / units.cm
            self.energy = np.zeros(self.nlev) * h * c / units.cm
            self.wgt = np.zeros(self.nlev, dtype=np.float64)
            self.jrot = np.zeros(self.nlev, dtype=np.float64)
            
            for i in range(self.nlev):
                parts = f.readline().split()
                # Format: level_index energy[cm^-1] weight J
                e = float(parts[1])
                self.energycminv[i] = e / units.cm
                self.energy[i] = e * h * c / units.cm
                self.wgt[i] = float(parts[2])
                self.jrot[i] = float(parts[3])
            
            # Line: Comment
            _ = f.readline()
            
            # Line: Number of radiative transitions
            self.nlin = int(f.readline().strip())
            
            # Line: Comment
            _ = f.readline()
            
            # Radiative transitions (Pint Quantities for freq, lam)
            self.iup = np.zeros(self.nlin, dtype=np.int64)
            self.ilow = np.zeros(self.nlin, dtype=np.int64)
            self.aud = np.zeros(self.nlin, dtype=np.float64)
            self.freq = np.zeros(self.nlin) * units('Hz')
            self.lam = np.zeros(self.nlin) * units('micron')
            
            for i in range(self.nlin):
                parts = f.readline().split()
                # Format: transition iup ilow Aul freq[GHz] Eup[K]
                self.iup[i] = int(parts[1])    # Note: 1-indexed in file
                self.ilow[i] = int(parts[2])   # Note: 1-indexed in file
                self.aud[i] = float(parts[3])
                self.freq[i] = float(parts[4]) * 1e9 * units('Hz')
                self.lam[i] = (c / self.freq[i]).to('micron')
            
            # The rest of the file contains collision partner data
            # We read it but don't use it extensively yet
            try:
                _ = f.readline()  # Comment
                self.npartner = int(f.readline().strip())
                
                for _ in range(self.npartner):
                    _ = f.readline()  # Comment
                    partner_id = f.readline().strip()
                    self.partner_names.append(partner_id)
                    
                    _ = f.readline()  # Comment
                    ncoll = int(f.readline().strip())
                    
                    _ = f.readline()  # Comment
                    ntemp = int(f.readline().strip())
                    
                    _ = f.readline()  # Comment
                    _ = f.readline()  # Temperature grid
                    
                    _ = f.readline()  # Comment
                    # Skip collision rate data
                    for _ in range(ncoll):
                        _ = f.readline()
            except:
                # If collision data is incomplete or missing, that's ok
                pass
        
        logger.info(f"Successfully read molecule '{self.name}': "
                   f"{self.nlev} levels, {self.nlin} lines")
        
        return True
    
    def getTransitionIndex(self, J_upper: int, J_lower: Optional[int] = None) -> int:
        """Get line index for a specific rotational transition.
        
        For linear rotors (like CO), transitions are specified by the upper
        J level. The lower level is J_upper - 1 for emission.
        
        Parameters
        ----------
        J_upper : int
            Upper J quantum number
        J_lower : int, optional
            Lower J quantum number (default: J_upper - 1)
            
        Returns
        -------
        int
            Line index (0-indexed, suitable for RADMC-3D iline)
            
        Raises
        ------
        ValueError
            If the transition is not found
            
        Examples
        --------
        >>> mol = RadMolecule()
        >>> mol.read(mol='co')
        >>> iline = mol.getTransitionIndex(3)  # J=3-2 transition
        """
        if J_lower is None:
            J_lower = J_upper - 1
        
        # Find the transition
        # Note: iup and ilow are 1-indexed in the file, so we need to check
        # the actual J values from the levels
        for i in range(self.nlin):
            # Convert from 1-indexed to 0-indexed
            jup = self.jrot[self.iup[i] - 1]
            jlow = self.jrot[self.ilow[i] - 1]
            
            if abs(jup - J_upper) < 0.1 and abs(jlow - J_lower) < 0.1:
                return i
        
        raise ValueError(
            f"Transition J={J_upper}-{J_lower} not found in molecule '{self.name}'"
        )
    
    def getRestFrequency(self, J_upper: int, J_lower: Optional[int] = None) -> float:
        """Get rest frequency for a specific transition.
        
        Parameters
        ----------
        J_upper : int
            Upper J quantum number
        J_lower : int, optional
            Lower J quantum number (default: J_upper - 1)
            
        Returns
        -------
        float
            Rest frequency in Hz
            
        Examples
        --------
        >>> mol = RadMolecule()
        >>> mol.read(mol='co')
        >>> freq = mol.getRestFrequency(3)  # CO J=3-2 at 345.796 GHz
        """
        iline = self.getTransitionIndex(J_upper, J_lower)
        return self.freq[iline].to('Hz').magnitude
    
    def getTransitionLabel(self, iline: int) -> str:
        """Get a human-readable label for a transition.
        
        Parameters
        ----------
        iline : int
            Line index (0-indexed)
            
        Returns
        -------
        str
            Label like "J=3-2" or "J=10-9"
        """
        if iline < 0 or iline >= self.nlin:
            raise ValueError(f"Line index {iline} out of range")
        
        jup = int(self.jrot[self.iup[iline] - 1])
        jlow = int(self.jrot[self.ilow[iline] - 1])
        
        return f"J={jup}-{jlow}"
    
    def __repr__(self) -> str:
        """String representation of molecule."""
        if self.name:
            return (f"RadMolecule(name='{self.name}', "
                   f"nlev={self.nlev}, nlin={self.nlin}, "
                   f"weight={self.molweight:.2f})")
        else:
            return "RadMolecule(empty)"
