"""The drive: a coherent tone that the qubit sees through its charge N.

A drive at angular frequency omega_d = 2 pi f_d, in a mode that holds n_d photons
on average and couples to the qubit's Cooper-pair number N with strength
lambda_d, enters every rate through the drive strength

    Lambda^2 = n_d |lambda_d|^2,

or equivalently through the classical term 2 Lambda N cos(omega_d t) in the qubit
Hamiltonian. A ``Drive`` stores f_d and (Lambda / 2 pi)^2, in GHz and GHz^2.

To second order in Lambda, the drive shifts the level |m>, of energy E_m, by the
AC Stark shift

    delta E_m = 2 Lambda^2 K_m(omega_d),
    K_m(omega) = sum_{n != m} E_mn |N_mn|^2 / (E_mn^2 - omega^2),

with E_mn = E_m - E_n and N_mn = <m|N|n>. The AC Stark shift of the transition
a -> b, delta omega_ba = 2 Lambda^2 Delta K_ba(omega_d) with Delta K_ba = K_b - K_a,
calibrates Lambda from a measured value (Sec. 2.4 of the theory note). These formulas keep their form when every frequency is in GHz (that is,
divided by 2 pi), which is how they are evaluated here.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .units import factor_to_ghz

# from_stark_shift and from_photon_number warn when the perturbation parameter
# (see Drive.perturbation_parameter) exceeds this value.
PERTURBATION_WARNING_THRESHOLD = 0.3


def stark_coefficients(spectrum, frequency):
    """Return K_m(f) = sum_{n != m} E_mn |N_mn|^2 / (E_mn^2 - f^2) for every level m.

    Parameters
    ----------
    spectrum : QubitSpectrum
        The sum runs over all of its levels.
    frequency : float or array_like
        Drive frequency (or frequencies) f = omega / 2 pi, in GHz.

    Returns
    -------
    numpy.ndarray
        K_m in 1/GHz, with shape (num_levels,) for a single frequency and
        (num_levels, len(frequency)) for a one-dimensional array of frequencies.
        Infinite where f equals a transition frequency |E_mn| with N_mn != 0.
    """
    frequency = np.asarray(frequency, dtype=float)
    return _stark_coefficients_rows(spectrum, np.arange(spectrum.num_levels), frequency)


def _stark_coefficients_rows(spectrum, rows, frequency):
    """K_m(f) for the levels m in ``rows`` only (same conventions as above)."""
    energies = spectrum.energies
    gaps = energies[rows, np.newaxis] - energies[np.newaxis, :]  # E_mn, shape (rows, d)
    weights = gaps * np.abs(spectrum.coupling[rows, :]) ** 2     # E_mn |N_mn|^2
    weights[gaps == 0] = 0.0                                      # n = m (and degenerate n)
    squared = frequency.reshape(-1) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = weights[:, :, np.newaxis] / (gaps[:, :, np.newaxis] ** 2 - squared)
    terms[np.broadcast_to(weights[:, :, np.newaxis] == 0, terms.shape)] = 0.0
    values = terms.sum(axis=1)
    return values[:, 0] if frequency.ndim == 0 else values.reshape((len(rows),) + frequency.shape)


def coupling_from_dispersive_shift(spectrum, dispersive_shift, resonator_frequency,
                                   transition=(0, 1), units="GHz"):
    """Coupling g / 2 pi of N to a resonator, from its measured dispersive shift.

    The resonator frequency changes by chi_ba = 2 g^2 (K_b - K_a)(omega_r) when the
    qubit goes from |a> to |b>; hence g^2 = chi_ba / (2 Delta K_ba(omega_r)).

    Parameters
    ----------
    spectrum : QubitSpectrum
    dispersive_shift : float
        chi_ba / 2 pi, in ``units``, with its sign.
    resonator_frequency : float
        omega_r / 2 pi, in ``units``.
    transition : (int, int), default (0, 1)
        The levels (a, b).
    units : str, default "GHz"
        Unit of the two frequencies: "GHz", "MHz", "kHz" or "Hz".

    Returns
    -------
    float
        g / 2 pi in GHz.
    """
    to_ghz = factor_to_ghz(units)
    a, b = _check_transition(spectrum, transition)
    delta_k = _delta_k(spectrum, a, b, float(resonator_frequency) * to_ghz)
    g_squared = float(dispersive_shift) * to_ghz / (2.0 * delta_k)
    if g_squared < 0:
        raise ValueError(
            f"The dispersive shift ({dispersive_shift} {units}) and Delta K_{b}{a} at the "
            f"resonator frequency ({delta_k:.4g} 1/GHz) have opposite signs, so no real "
            f"coupling reproduces it. Check the transition and the qubit parameters."
        )
    return float(np.sqrt(g_squared))


# frozen=True: the fields cannot be reassigned after creation.
# eq=False:    comparing drives with == is not needed.
# repr=False:  a short custom __repr__ is defined below.
@dataclass(frozen=True, eq=False, repr=False)
class Drive:
    """A coherent drive of frequency f_d and strength Lambda.

    Create it with ``Drive.from_stark_shift(...)``, ``Drive.from_photon_number(...)``,
    or directly as ``Drive(frequency, strength_squared)``.

    Attributes
    ----------
    frequency : float
        Drive frequency f_d = omega_d / 2 pi, in GHz.
    strength_squared : float
        (Lambda / 2 pi)^2 in GHz^2, where Lambda^2 = n_d |lambda_d|^2.
    label : str
        Free-text description of how the drive was calibrated.
    """

    frequency: float
    strength_squared: float
    label: str = ""

    def __post_init__(self):
        frequency = float(self.frequency)
        strength_squared = float(self.strength_squared)
        if not (np.isfinite(frequency) and frequency > 0):
            raise ValueError("frequency must be a positive number (GHz).")
        if not (np.isfinite(strength_squared) and strength_squared >= 0):
            raise ValueError("strength_squared must be a non-negative number (GHz^2).")
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "strength_squared", strength_squared)

    @property
    def strength(self) -> float:
        """Lambda / 2 pi, in GHz."""
        return float(np.sqrt(self.strength_squared))

    def __repr__(self) -> str:
        return (f"Drive(label={self.label!r}, f_d={self.frequency:.6g} GHz, "
                f"Lambda/2pi={self.strength:.6g} GHz)")

    @classmethod
    def from_stark_shift(cls, spectrum, frequency, stark_shift, transition=(0, 1),
                         units: str = "GHz", label: str = "") -> Drive:
        """Calibrate the drive strength from a measured AC Stark shift.

        Lambda^2 = delta omega_ba / (2 Delta K_ba(omega_d)), the leading order of
        perturbation theory in Lambda.

        Parameters
        ----------
        spectrum : QubitSpectrum
        frequency : float
            Drive frequency f_d, in ``units``.
        stark_shift : float
            Measured shift delta omega_ba / 2 pi of the transition a -> b, i.e. of
            (E_b - E_a) / h, in ``units``, with its sign.
        transition : (int, int), default (0, 1)
            The levels (a, b).
        units : str, default "GHz"
            Unit of ``frequency`` and ``stark_shift``.
        label : str, optional

        Returns
        -------
        Drive

        Warns if the perturbation parameter of the lowest max(a, b) + 1 levels
        exceeds 0.3, i.e. where the leading-order calibration becomes unreliable.
        """
        to_ghz = factor_to_ghz(units)
        a, b = _check_transition(spectrum, transition)
        frequency_ghz = float(frequency) * to_ghz
        delta_k = _delta_k(spectrum, a, b, frequency_ghz)
        strength_squared = float(stark_shift) * to_ghz / (2.0 * delta_k)
        if strength_squared < 0:
            raise ValueError(
                f"The measured AC Stark shift ({stark_shift} {units}) and Delta K_{b}{a} at "
                f"the drive frequency ({delta_k:.4g} 1/GHz) have opposite signs: the "
                f"qubit model predicts a shift of the other sign. Check the transition "
                f"and the qubit parameters."
            )
        if not label:
            label = f"AC Stark shift of {a}->{b}"
        drive = cls(frequency_ghz, strength_squared, label)
        drive._warn_if_strong(spectrum, levels=max(a, b) + 1)
        return drive

    @classmethod
    def from_photon_number(cls, frequency, photon_number, coupling, units: str = "GHz",
                           label: str = "", spectrum=None) -> Drive:
        """Drive strength from the mean photon number of the driven mode.

        Lambda^2 = g^2 n_bar, where g is the coupling of N to the mode (for example
        from ``coupling_from_dispersive_shift``, or a Lorentzian Environment's mode).

        Parameters
        ----------
        frequency : float
            Drive frequency f_d, in ``units``.
        photon_number : float
            Mean photon number n_bar of the driven mode (non-negative).
        coupling : float
            g / 2 pi, in ``units``.
        units : str, default "GHz"
            Unit of ``frequency`` and ``coupling``.
        label : str, optional
        spectrum : QubitSpectrum, optional
            If given, warns when the perturbation parameter of the levels |0> and
            |1> exceeds 0.3.

        Returns
        -------
        Drive
        """
        to_ghz = factor_to_ghz(units)
        photon_number = float(photon_number)
        if not (np.isfinite(photon_number) and photon_number >= 0):
            raise ValueError("photon_number must be a non-negative number.")
        coupling_ghz = float(coupling) * to_ghz
        if not np.isfinite(coupling_ghz):
            raise ValueError("coupling must be a finite number.")
        if not label:
            label = f"n_bar = {photon_number:g}"
        drive = cls(float(frequency) * to_ghz, coupling_ghz**2 * photon_number, label)
        if spectrum is not None:
            drive._warn_if_strong(spectrum, levels=2)
        return drive

    def stark_shifts(self, spectrum):
        """Leading-order AC Stark shifts delta E_m / h = 2 (Lambda/2pi)^2 K_m(f_d) of all levels, in GHz."""
        return 2.0 * self.strength_squared * stark_coefficients(spectrum, self.frequency)

    def perturbation_parameter(self, spectrum, levels: int = 10):
        """Largest expansion parameter of the drive among the lowest levels.

        The perturbation series in the drive is an expansion in
        Lambda |N_mn| / |E_mn +- omega_d|. This returns its largest value over the
        levels m = 0 ... levels - 1 and all n != m of the spectrum. Leading-order
        results (the AC-Stark-shift calibration and the rates) are reliable only when it
        is small; their relative corrections are of order its square.

        Parameters
        ----------
        spectrum : QubitSpectrum
        levels : int, default 10
            Number of lowest levels m to check.

        Returns
        -------
        (float, (int, int))
            The largest ratio, and the pair (m, n) at which it occurs.
        """
        levels = max(1, min(int(levels), spectrum.num_levels))
        energies = spectrum.energies
        gaps = energies[:levels, np.newaxis] - energies[np.newaxis, :]
        detuning = np.minimum(np.abs(gaps - self.frequency), np.abs(gaps + self.frequency))
        couplings = np.abs(spectrum.coupling[:levels, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = self.strength * couplings / detuning
        ratio[couplings == 0] = 0.0
        ratio[np.arange(levels), np.arange(levels)] = 0.0  # n = m is not a transition
        m, n = np.unravel_index(np.argmax(ratio), ratio.shape)
        return float(ratio[m, n]), (int(m), int(n))

    def plot(self, spectrum, transition=(0, 1), frequencies=None, ax=None,
             figsize=(6.0, 2.8), title=None):
        """Plot Delta K_ba(f) = K_b(f) - K_a(f) against the drive frequency f.

        The poles, at the transition frequencies |E_an| and |E_bn|, are marked by
        dashed lines and labelled with the pair of levels; the drive's own frequency
        f_d is marked by a point. Near a pole, the calibration Lambda^2 =
        delta omega_ba / (2 Delta K_ba) is sensitive to the qubit model.

        Parameters
        ----------
        spectrum : QubitSpectrum
        transition : (int, int), default (0, 1)
            The levels (a, b).
        frequencies : array_like, optional
            Drive frequencies (GHz) to plot. By default f_d / 2 ... 3 f_d / 2.
        ax : matplotlib Axes, optional
        figsize : tuple of float, default (6.0, 2.8)
        title : str, optional

        Returns
        -------
        matplotlib.axes.Axes
        """
        from .plotting import plot_drive  # matplotlib is imported only here

        return plot_drive(self, spectrum, transition=transition, frequencies=frequencies,
                          ax=ax, figsize=figsize, title=title)

    def _warn_if_strong(self, spectrum, levels):
        value, (m, n) = self.perturbation_parameter(spectrum, levels=levels)
        if value > PERTURBATION_WARNING_THRESHOLD:
            warnings.warn(
                f"The drive is strong for the leading order of perturbation theory: "
                f"Lambda |N_mn| / |E_mn +- omega_d| = {value:.2f} for (m, n) = ({m}, {n}), "
                f"above {PERTURBATION_WARNING_THRESHOLD}. Leading-order results are "
                f"unreliable at this strength.",
                stacklevel=3,
            )


def _check_transition(spectrum, transition):
    """Validate a pair of level indices (a, b) and return them as ints."""
    try:
        a, b = (int(k) for k in transition)
    except (TypeError, ValueError):
        raise ValueError("transition must be a pair of level indices (a, b).") from None
    if a == b or min(a, b) < 0 or max(a, b) >= spectrum.num_levels:
        raise ValueError(
            f"transition must be two different levels between 0 and "
            f"{spectrum.num_levels - 1}; got {transition}."
        )
    return a, b


def _delta_k(spectrum, a, b, frequency_ghz):
    """Delta K_ba = K_b - K_a at one frequency, with checks."""
    if not (np.isfinite(frequency_ghz) and frequency_ghz > 0):
        raise ValueError("The frequency must be a positive number.")
    k_a, k_b = _stark_coefficients_rows(spectrum, np.array([a, b]), np.asarray(frequency_ghz))
    if not (np.isfinite(k_a) and np.isfinite(k_b)):
        raise ValueError(
            f"The frequency {frequency_ghz:.6g} GHz coincides with a transition of level "
            f"{a} or {b}: the leading-order AC Stark shift diverges there."
        )
    delta_k = k_b - k_a
    if abs(delta_k) <= 1e-12 * max(abs(k_a), abs(k_b), 1e-300):
        raise ValueError(
            f"Delta K_{b}{a} vanishes at {frequency_ghz:.6g} GHz: the model predicts no "
            f"AC Stark shift of this transition (as for a harmonic oscillator), so the "
            f"shift cannot calibrate the drive."
        )
    return float(delta_k)
