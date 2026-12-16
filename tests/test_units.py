import numpy as np
import pytest

from scraman.units import RESISTANCE_QUANTUM, factor_to_ghz, ghz_to_rad_per_s


def test_resistance_quantum():
    assert RESISTANCE_QUANTUM == pytest.approx(25812.80745, rel=1e-9)  # h / e^2 in ohms


def test_unit_factors():
    assert factor_to_ghz("GHz") == 1.0
    assert factor_to_ghz("MHz") == pytest.approx(1e-3)
    assert factor_to_ghz("Hz") == pytest.approx(1e-9)
    with pytest.raises(ValueError):
        factor_to_ghz("THz")


def test_angular_frequency():
    assert ghz_to_rad_per_s(1.0) == pytest.approx(2 * np.pi * 1e9)
