"""The example of the README and notebooks/00_demo.ipynb: guards against changes of its numbers."""

import numpy as np
import pytest

from scraman import Drive, Environment, rate_table, sweep_drive_frequency


@pytest.fixture(scope="module")
def drive(transmon):
    _, qubit = transmon
    return Drive.from_stark_shift(qubit, frequency=7.0, stark_shift=-0.030)


def test_rates_at_readout(transmon, drive):
    _, qubit = transmon
    readout = Environment.lorentzian(frequency=7.0, linewidth=0.002, coupling=0.075)
    table = rate_table(qubit, readout, drive, initial=1)
    assert drive.strength == pytest.approx(0.421822, rel=1e-5)
    assert table.perturbation_parameter == pytest.approx(0.246, abs=1e-3)
    assert table.total == pytest.approx(1.6311e4, rel=1e-4)
    assert table.total_by_final()[2] == pytest.approx(0.40209, rel=1e-4)


def test_spurious_mode(transmon, drive):
    _, qubit = transmon
    circuit = Environment.lorentzian(frequency=[7.0, 9.55], linewidth=[0.002, 0.005], coupling=[0.075, 0.040])
    table = rate_table(qubit, circuit, drive, initial=1)
    assert table.total_by_final()[2] == pytest.approx(1.9427e5, rel=1e-4)
    frequencies = np.linspace(6.95, 7.05, 1001)
    sweep = sweep_drive_frequency(qubit, circuit, drive, frequencies, initial=1)
    peak = frequencies[np.argmax(sweep.by_final()[2])]
    f_12 = qubit.energies[2] - qubit.energies[1]
    assert peak == pytest.approx((9.55 + f_12) / 2, abs=2e-4)  # 2 f_d - f_12 = f_s
