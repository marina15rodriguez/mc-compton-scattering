"""Compton cross-section lookup from NIST tabulated data."""

import numpy as np
from pathlib import Path

# Default location of cross-section data files
DATA_DIR = Path("data")


def get_compton_crosssection(energy_kev, atomic_number, density,
                              data_dir=None):
    """Return the Compton linear attenuation coefficient μ [1/cm].

    Reads the NIST file `CrossSection_Compton_Z<Z>.txt`, interpolates to
    the requested energy, and multiplies by the material density.

    Args:
        energy_kev:    photon energy [keV] (must be ≥ 1 keV)
        atomic_number: Z value of the material
        density:       material density [g/cm³]
        data_dir:      directory containing the cross-section files
                       (defaults to ./data/)

    Returns:
        μ [1/cm]
    """
    if energy_kev < 1:
        raise ValueError("Energy must be ≥ 1 keV")

    data_dir = Path(data_dir) if data_dir else DATA_DIR
    filepath = data_dir / f"CrossSection_Compton_Z{atomic_number}.txt"
    table = np.loadtxt(filepath, skiprows=3)   # columns: E [MeV], μ/ρ [cm²/g]

    energy_mev = energy_kev / 1000.0
    mu_over_rho = np.interp(energy_mev, table[:, 0], table[:, 1])
    return mu_over_rho * density
