"""Shared test fixtures: small qubit spectra built by hand, and the demo transmon."""

import matplotlib

matplotlib.use("Agg")  # draw figures without a display

import numpy as np
import pytest

from scraman import QubitSpectrum


def _ladder_coupling(num_levels):
    """Charge matrix of a harmonic oscillator with N_zpf = 1: N_{m+1,m} = i sqrt(m+1)."""
    coupling = np.zeros((num_levels, num_levels), dtype=complex)
    for m in range(num_levels - 1):
        coupling[m + 1, m] = 1j * np.sqrt(m + 1)
        coupling[m, m + 1] = -1j * np.sqrt(m + 1)
    return coupling


@pytest.fixture
def oscillator():
    """Harmonic oscillator: 12 levels, 5 GHz apart."""
    return QubitSpectrum.from_arrays(5.0 * np.arange(12), _ladder_coupling(12), label="oscillator")


@pytest.fixture
def anharmonic():
    """Weakly anharmonic oscillator, no scqubits needed: E_m = 5 m - 0.15 m (m - 1) / 2 GHz, 8 levels."""
    m = np.arange(8)
    return QubitSpectrum.from_arrays(5.0 * m - 0.075 * m * (m - 1), _ladder_coupling(8), label="anharmonic")


@pytest.fixture(scope="session")
def transmon():
    """The transmon of the demo and the README: E_J/h = 12.5 GHz, E_C/h = 250 MHz, n_g = 0."""
    scq = pytest.importorskip("scqubits")
    scq.set_units("GHz")
    qubit = scq.Transmon(EJ=12.5, EC=0.25, ng=0, ncut=40)
    return qubit, QubitSpectrum.from_scqubits(qubit)
