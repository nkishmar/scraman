"""Unit conventions of the package.

Conventions
-----------
* All frequencies and energies are stored in GHz, as cyclic frequencies
  f = E / h (the scqubits default).
* All rates are returned in 1/s.

This module is the only place where the factor 2*pi and the powers of ten
between frequency units appear. Other modules convert through it.
"""

import numpy as np

# Number of hertz in one unit of each supported frequency unit.
UNIT_TO_HZ = {"GHz": 1e9, "MHz": 1e6, "kHz": 1e3, "Hz": 1.0}


def ghz_to_rad_per_s(frequency_ghz):
    """Convert a cyclic frequency in GHz into an angular frequency in rad/s.

    omega = 2 * pi * f, with f converted from GHz to Hz.

    Parameters
    ----------
    frequency_ghz : float or array_like
        Frequency (or frequencies) in GHz.

    Returns
    -------
    float or numpy.ndarray
        Angular frequency in rad/s.
    """
    return 2.0 * np.pi * UNIT_TO_HZ["GHz"] * np.asarray(frequency_ghz, dtype=float)
