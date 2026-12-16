"""scraman: rates of drive-induced transitions in superconducting qubits.

A drive, such as a readout tone, can make a qubit jump between its levels: the
qubit absorbs drive photons and emits one photon into its environment. scraman
computes the rates of these transitions to leading order in the drive, from
three inputs:

* the qubit: its levels and the matrix elements of the operator through which it
  couples (``QubitSpectrum``, for example from a scqubits object);
* its environment: the impedance seen at the junction, or Lorentzian modes
  (``Environment``);
* the drive: its frequency and strength, calibrated from a measured AC Stark
  shift or photon number (``Drive``).

``rate_table`` gives the rates for one drive, and ``sweep_drive_frequency`` their
dependence on the drive frequency. Frequencies are in GHz and rates in 1/s.
"""

from .drive import Drive, coupling_from_dispersive_shift, stark_coefficients
from .environment import Environment
from .qubit import QubitSpectrum
from .rates import FrequencySweep, RateTable, rate_table, sweep_drive_frequency

__version__ = "0.1.0"

__all__ = [
    "Drive",
    "Environment",
    "FrequencySweep",
    "QubitSpectrum",
    "RateTable",
    "coupling_from_dispersive_shift",
    "rate_table",
    "stark_coefficients",
    "sweep_drive_frequency",
]
