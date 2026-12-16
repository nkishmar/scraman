import numpy as np
import pytest

from scraman import QubitSpectrum


def test_energies_measured_from_ground_state():
    spectrum = QubitSpectrum.from_arrays([1.0, 6.0, 10.0], np.zeros((3, 3)))
    assert np.allclose(spectrum.energies, [0.0, 5.0, 9.0])


def test_units(oscillator):
    in_mhz = QubitSpectrum.from_arrays(5000.0 * np.arange(12), oscillator.coupling, units="MHz")
    assert np.allclose(in_mhz.energies, oscillator.energies)


@pytest.mark.parametrize(
    "energies, coupling",
    [
        ([0.0, 1.0], np.zeros((3, 3))),               # shapes do not match
        ([1.0, 0.0], np.zeros((2, 2))),               # not in ascending order
        ([0.0, np.nan], np.zeros((2, 2))),            # not finite
        ([0.0, 1.0], np.array([[0, 1], [0, 0]])),     # not Hermitian
    ],
)
def test_invalid_input(energies, coupling):
    with pytest.raises(ValueError):
        QubitSpectrum.from_arrays(energies, coupling)


def test_from_scqubits_matches_scqubits(transmon):
    qubit, spectrum = transmon
    evals = qubit.eigenvals(evals_count=spectrum.num_levels)
    assert np.allclose(spectrum.energies, evals - evals[0], atol=1e-10)
    table = qubit.matrixelement_table("n_operator", evals_count=10)
    assert np.allclose(np.abs(spectrum.coupling[:10, :10]), np.abs(table), atol=1e-8)


def test_transmon_parity(transmon):
    _, spectrum = transmon
    assert abs(spectrum.coupling[0, 2]) < 1e-8  # at n_g = 0, N connects only levels of opposite parity
    assert spectrum.energies[1] == pytest.approx(4.7355, abs=1e-4)
