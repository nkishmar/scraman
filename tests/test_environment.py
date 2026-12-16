import warnings

import numpy as np
import pytest

from scraman import Environment


def test_lorentzian_peak_and_spectral_density():
    f_r, kappa, g = 7.0, 0.002, 0.05
    readout = Environment.lorentzian(frequency=f_r, linewidth=kappa, coupling=g)
    assert readout.r(f_r) == pytest.approx(g**2 / (4 * np.pi * f_r * kappa), rel=1e-12)
    assert readout.spectral_density(f_r) == pytest.approx(8 * 2 * np.pi * f_r * 1e9 * readout.r(f_r), rel=1e-12)


def test_modes_add_up():
    both = Environment.lorentzian(frequency=[7.0, 9.3], linewidth=[0.002, 0.02], coupling=[0.05, 0.01])
    one = Environment.lorentzian(7.0, 0.002, 0.05)
    other = Environment.lorentzian(9.3, 0.02, 0.01)
    f = np.linspace(5.0, 11.0, 1001)
    assert np.allclose(both.r(f), one.r(f) + other.r(f), rtol=1e-12)


def test_lorentzian_units():
    in_ghz = Environment.lorentzian(7.0, 0.002, 0.05)
    in_mhz = Environment.lorentzian(7000.0, 2.0, 50.0, units="MHz")
    f = np.linspace(6.9, 7.1, 101)
    assert np.allclose(in_mhz.r(f), in_ghz.r(f), rtol=1e-12)


def test_impedance_equals_admittance_and_range():
    f = np.linspace(1.0, 10.0, 50)
    admittance = 1e-6 * f + 1j * 1e-3 * f
    from_y = Environment.from_admittance(f, admittance)
    from_z = Environment.from_impedance(f, 1 / admittance)
    test_f = np.linspace(1.0, 10.0, 301)
    assert np.allclose(from_z.r(test_f), from_y.r(test_f), rtol=1e-9)
    assert np.all(np.isnan(from_y.r([0.5, 11.0])))   # outside the data: unknown
    assert np.all(from_y.r([0.0, -1.0]) == 0)        # at zero temperature the qubit only emits
    assert np.isnan(from_y.r(np.nan))


def test_passivity_warning():
    f = np.array([1.0, 2.0, 3.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        active = Environment.from_admittance(f, [1e-6 + 1e-4j, -1e-9 + 2e-4j, 3e-6 + 3e-4j])
    assert len(caught) == 1 and active.r(2.0) < 0


@pytest.mark.parametrize(
    "build",
    [
        lambda: Environment.from_admittance([1.0, 2.0, 3.0], [1j, 1j]),            # shapes do not match
        lambda: Environment.from_admittance([3.0, 2.0, 1.0], [1j, 1j, 1j]),        # not increasing
        lambda: Environment.from_admittance([1.0, 2.0, 3.0], [0, 1j, 1j]),         # zero admittance
        lambda: Environment.lorentzian([7.0, 8.0], [0.1, 0.1, 0.1], 0.05),        # lengths do not match
        lambda: Environment.lorentzian(7.0, -0.002, 0.05),                         # negative linewidth
    ],
)
def test_invalid_input(build):
    with pytest.raises(ValueError):
        build()
