import warnings

import numpy as np
import pytest

from scraman import Drive, coupling_from_dispersive_shift, stark_coefficients


def test_oscillator_stark_coefficients(oscillator):
    f_d = 7.0
    K = stark_coefficients(oscillator, f_d)
    # N_zpf = 1, f_osc = 5 GHz; the highest level lacks its upper neighbour.
    assert np.allclose(K[:-1], -5.0 / (5.0**2 - f_d**2), rtol=1e-12)


def test_calibration_reproduces_the_shift(anharmonic):
    drive = Drive.from_stark_shift(anharmonic, frequency=7.0, stark_shift=-0.010)
    shifts = drive.stark_shifts(anharmonic)
    assert shifts[1] - shifts[0] == pytest.approx(-0.010, rel=1e-12)


def test_photon_number_and_dispersive_shift(anharmonic):
    f_r, g = 7.0, 0.05
    K = stark_coefficients(anharmonic, f_r)
    chi = 2 * g**2 * (K[1] - K[0])
    assert coupling_from_dispersive_shift(anharmonic, chi, f_r) == pytest.approx(g, rel=1e-12)
    n_bar = -0.010 / chi
    from_n = Drive.from_photon_number(frequency=f_r, photon_number=n_bar, coupling=g)
    from_shift = Drive.from_stark_shift(anharmonic, frequency=f_r, stark_shift=-0.010)
    assert from_n.strength_squared == pytest.approx(from_shift.strength_squared, rel=1e-12)


def test_harmonic_oscillator_has_no_shift(oscillator):
    with pytest.raises(ValueError):
        Drive.from_stark_shift(oscillator, 7.0, -0.010)


def test_wrong_sign_raises(anharmonic):
    with pytest.raises(ValueError):
        Drive.from_stark_shift(anharmonic, 7.0, +0.010)


def test_strong_drive_warns(anharmonic):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        drive = Drive.from_stark_shift(anharmonic, 7.0, -0.5)
    assert drive.perturbation_parameter(anharmonic, levels=2)[0] > 0.3
    assert len(caught) == 1
