import matplotlib.pyplot as plt
import numpy as np
import pytest

from scraman import Drive, Environment, rate_table, sweep_drive_frequency

READOUT = Environment.lorentzian(frequency=7.0, linewidth=0.002, coupling=0.05)
FLAT = Environment(reduced_impedance=lambda f: np.full(f.shape, 1e-3), frequency_range=(0.0, np.inf))


def test_purcell_rate(anharmonic):
    table = rate_table(anharmonic, READOUT, Drive(7.0, 0.01), initial=2)
    for f, rate in zip(table.final[table.photons == 0], table.rate[table.photons == 0]):
        f_if = anharmonic.energies[2] - anharmonic.energies[f]
        expected = 2 * np.pi * READOUT.spectral_density(f_if) * abs(anharmonic.coupling[f, 2]) ** 2
        assert rate == pytest.approx(expected, rel=1e-12)


def test_harmonic_oscillator_does_not_scatter(oscillator):
    # A linear system cannot scatter inelastically: every amplitude with p != 0 cancels.
    table = rate_table(oscillator, FLAT, Drive(12.0, 0.01), initial=2)
    assert np.abs(table.amplitude[table.photons != 0]).max() < 1e-12


def test_path_terms_add_up(anharmonic):
    table = rate_table(anharmonic, READOUT, Drive(7.0, 0.01), initial=1, max_photons=2)
    for f, p, amplitude in zip(table.final, table.photons, table.amplitude):
        if p == 0 or abs(amplitude) == 0:
            continue
        terms = table.paths(f, p, top=10**6)
        assert abs(sum(row["term"] for row in terms) - amplitude) <= 1e-9 * abs(amplitude)
        assert sum(row["share"] for row in terms) == pytest.approx(1.0, abs=1e-9)


def test_totals_are_consistent(anharmonic):
    table = rate_table(anharmonic, READOUT, Drive(7.0, 0.01), initial=1)
    assert sum(table.total_by_final().values()) == pytest.approx(table.total, rel=1e-12)
    assert sum(table.total_by_photons().values()) == pytest.approx(table.total, rel=1e-12)


@pytest.mark.parametrize("hold", ["stark_shift", "strength"])
def test_sweep_matches_table_at_reference(anharmonic, hold):
    drive = Drive.from_stark_shift(anharmonic, frequency=7.0, stark_shift=-0.002)
    frequencies = np.linspace(6.5, 7.5, 101)  # contains 7.0
    sweep = sweep_drive_frequency(anharmonic, READOUT, drive, frequencies, hold=hold, initial=1)
    k = np.argmin(abs(frequencies - 7.0))
    assert sweep.total[k] == pytest.approx(rate_table(anharmonic, READOUT, drive, initial=1).total, rel=1e-9)


def test_sweep_plot_leaves_out_purcell_decay(anharmonic):
    drive = Drive.from_stark_shift(anharmonic, frequency=7.0, stark_shift=-0.002)
    sweep = sweep_drive_frequency(anharmonic, READOUT, drive, np.linspace(6.0, 8.0, 201), initial=1)
    drive_induced = sweep.total - sweep.by_photons()[0]
    for purcell, expected in ((False, drive_induced), (True, sweep.total)):
        ax = sweep.plot(purcell=purcell)
        line = next(line for line in ax.get_lines() if line.get_label().startswith("total"))
        assert np.allclose(line.get_ydata(), expected, rtol=1e-12, equal_nan=True)
    plt.close("all")


def test_plots_draw(anharmonic):
    drive = Drive.from_stark_shift(anharmonic, frequency=7.0, stark_shift=-0.002)
    table = rate_table(anharmonic, READOUT, drive, initial=1)
    sweep = sweep_drive_frequency(anharmonic, READOUT, drive, np.linspace(6.0, 8.0, 201), initial=1)
    anharmonic.plot()
    READOUT.plot()
    drive.plot(anharmonic)
    table.plot()
    table.plot(by_photons=True)
    for by in ("total", "final", "photons"):
        sweep.plot(by=by)
    plt.close("all")
