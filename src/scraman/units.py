"""Unit conventions and physical constants of the package.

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

# Exact SI values (2019 redefinition of the SI).
PLANCK_CONSTANT = 6.62607015e-34  # h, in J s
ELEMENTARY_CHARGE = 1.602176634e-19  # e, in C

# Resistance quantum R_Q = h / e^2 (the von Klitzing constant), in ohms.
# The environment enters the rates through r = Re Z_J / R_Q.
# Note: some papers use h / (2e)^2 = R_Q / 4 instead.
RESISTANCE_QUANTUM = PLANCK_CONSTANT / ELEMENTARY_CHARGE**2


def factor_to_ghz(unit: str) -> float:
    """Return the factor that converts a frequency given in ``unit`` into GHz.

    Parameters
    ----------
    unit : str
        "GHz", "MHz", "kHz" or "Hz".

    Returns
    -------
    float
        For example 1e-3 for "MHz".
    """
    if unit not in UNIT_TO_HZ:
        raise ValueError(
            f"Unknown frequency unit {unit!r}. Supported units: {list(UNIT_TO_HZ)}."
        )
    return UNIT_TO_HZ[unit] / UNIT_TO_HZ["GHz"]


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
