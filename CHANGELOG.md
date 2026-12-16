# Changelog

## 0.1.0 (12/16/2026)

First public release.

* `QubitSpectrum`: levels and coupling matrix elements of a qubit, from a scqubits object or from arrays.
* `Environment`: the qubit's environment, from the admittance or impedance at the junction port (for example from an
  HFSS simulation) or as Lorentzian modes.
* `Drive`: drive strength calibrated from a measured AC Stark shift or from a photon number; the dispersive shift gives
  the coupling to a resonator.
* `rate_table` and `sweep_drive_frequency`: leading-order rates of all processes that absorb or emit up to three drive
  photons and emit one photon into the environment, with the paths behind each amplitude and a check of the
  perturbation parameter. Sweep plots leave out the drive-independent Purcell decay unless `purcell=True`.
