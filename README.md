# scraman

**scraman** is a Python package that calculates the rates of leakage errors in superconducting qubits due to inelastic scattering.

![Rates of transitions out of the first excited state of a transmon as the drive frequency is swept](https://raw.githubusercontent.com/nkishmar/scraman/main/docs/images/transmon_rates_vs_drive.gif)

## Why you should use scraman

Here is why you should use scraman:

- **Bring your scqubits qubit.** Any scqubits qubit becomes a scraman qubit in one line; any other qubit can be given by its levels and matrix elements.
- **Start from what you measure.** The drive is set by its measured AC Stark shift, the resonator by its frequency, linewidth and coupling, or by a circuit simulation.
- **See where a transition comes from.** Every rate comes with the terms behind it: which photons are absorbed, in which order, and through which intermediate levels.

## Getting started

scraman needs three inputs: the qubit (`QubitSpectrum`), its environment (`Environment`: Lorentzian modes, or the admittance at the junction from a circuit simulation such as HFSS) and the drive (`Drive`, calibrated from the measured AC Stark shift or photon number). `rate_table` then gives the rates of all transitions for one drive, and `sweep_drive_frequency` their dependence on the drive frequency. The [demo notebook](https://github.com/nkishmar/scraman/blob/main/notebooks/00_demo.ipynb) walks through all of them, and the theory behind the rates is in the [theory note](https://github.com/nkishmar/scraman/blob/main/docs/inelastic_scattering_theory.pdf).

## Installation

```bash
pip install scraman
```

To build qubits with scqubits, as in the example below, install it alongside:

```bash
pip install "scraman[scqubits]"
```

Requires Python 3.10+.

## Example

Suppose we want to find the transition rates of a transmon qubit with Josephson energy 12.5 GHz and charging energy 250 MHz:

```python
import numpy as np
import scqubits as scq
from scraman import Drive, Environment, QubitSpectrum, sweep_drive_frequency

transmon = scq.Transmon(EJ=12.5, EC=0.25, ng=0, ncut=40)
qubit = QubitSpectrum.from_scqubits(transmon)
qubit.plot(qubit=transmon)
```

![Levels of the transmon in its potential, and the matrix elements of its Cooper-pair number](https://raw.githubusercontent.com/nkishmar/scraman/main/docs/images/demo_qubit.png)

The qubit is read out through a resonator at 7 GHz with linewidth 2 MHz and coupling 75 MHz to the qubit's Cooper-pair number (see Sec. 2.1 of the theory note for this definition of the coupling). The readout tone at 7 GHz shifts the qubit frequency by −30 MHz:

```python
readout = Environment.lorentzian(frequency=7.0, linewidth=0.002, coupling=0.075)
drive = Drive.from_stark_shift(qubit, frequency=7.0, stark_shift=-0.030)
```

The rates out of the first excited state as a function of the drive frequency, with that AC Stark shift held fixed (the plot leaves out the Purcell decay, which does not depend on the drive):

```python
sweep = sweep_drive_frequency(qubit, readout, drive, np.linspace(4.5, 10.5, 6001), initial=1)
sweep.plot(by="final", top=3)
```

![Drive-induced rate out of the first excited state against drive frequency, with the rates into the three final levels with the highest peaks](https://raw.githubusercontent.com/nkishmar/scraman/main/docs/images/demo_sweep.png)

The [demo notebook](https://github.com/nkishmar/scraman/blob/main/notebooks/00_demo.ipynb) continues with the rates at the readout frequency, the processes behind them, and what a spurious mode does to them.

## Citation

If you use scraman in your work, please cite it:

```bibtex
@misc{scraman2026,
  author = {Kishmar, Mykola},
  title = {scraman: rates of leakage errors in superconducting qubits due to inelastic scattering},
  year = {2026},
  url = {https://github.com/nkishmar/scraman}
}
```

Also, please star the project on GitHub if you find it useful!
