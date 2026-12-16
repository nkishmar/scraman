"""The dissipative environment that the qubit emits photons into.

The qubit couples to its environment through its Cooper-pair number N. At zero
temperature the environment enters every rate through one dimensionless
function of frequency,

    r(f) = Re Z_J(2 pi f) / R_Q,        R_Q = h / e^2,

where Z_J is the impedance seen at the junction port when all elements of the
qubit potential U(phi) (phi is the junction phase) are removed (for a fluxonium:
the junction and the superinductance) and every linear element, capacitances
included, is kept, and h is Planck's constant and e the elementary charge. The
spectral density is rho(omega) = 8 omega r(omega) (Sec. 2.3 of the theory note),
and a process that takes the qubit from level |i> to level |f>, absorbs p drive
photons and emits one photon into the environment at frequency f_out has the rate

    Gamma = 2 pi rho(2 pi f_out) Lambda^(2|p|) |F_P|^2,

where Lambda is the drive strength (an angular frequency) and F_P the reduced
amplitude of the process (in units of 1 / angular frequency^|p|). For p = 0 this
is the Purcell decay i -> f, with F_P = <f|N|i>.

Consistency with the qubit model: its charging energy must belong to the
high-frequency capacitance of the same port, E_C = e^2 / (2 C_inf), with
C_inf = lim_{omega -> infinity} Im Y_J(omega) / omega and Y_J = 1 / Z_J the
admittance at the port.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .units import RESISTANCE_QUANTUM, factor_to_ghz, ghz_to_rad_per_s


# frozen=True: the fields cannot be reassigned after creation.
# eq=False:    comparing two environments with == is not meaningful.
# repr=False:  a short custom __repr__ is defined below.
@dataclass(frozen=True, eq=False, repr=False)
class Environment:
    """Zero-temperature environment coupled to the qubit's charge N.

    Create it with ``Environment.from_admittance(...)``,
    ``Environment.from_impedance(...)`` or ``Environment.lorentzian(...)``.

    Attributes
    ----------
    reduced_impedance : callable
        Function that takes a one-dimensional array of positive frequencies in
        GHz and returns r(f) = Re Z_J / R_Q (dimensionless), with NaN where r is
        not known. Use the method ``r`` instead of calling it directly.
    frequency_range : tuple of float
        (f_min, f_max) in GHz: the range in which r is known.
    label : str
        Free-text description of where the environment came from.
    data : tuple of numpy.ndarray or None
        For ``from_admittance`` and ``from_impedance``: the frequency grid (GHz)
        and the admittance Y_J (siemens) on it, as read-only arrays. Else None.
    modes : tuple of numpy.ndarray or None
        For ``lorentzian``: the mode frequencies f_s, linewidths kappa_s / 2 pi and
        couplings g_s / 2 pi, all in GHz, as read-only arrays. Else None.
    """

    reduced_impedance: Callable[[np.ndarray], np.ndarray]
    frequency_range: tuple
    label: str = ""
    data: tuple | None = None
    modes: tuple | None = None

    def __repr__(self) -> str:
        f_min, f_max = self.frequency_range
        return (
            f"Environment(label={self.label!r}, "
            f"frequency_range=({f_min:.6g}, {f_max:.6g}) GHz)"
        )

    def r(self, frequency_ghz):
        """Return r(f) = Re Z_J(2 pi f) / R_Q, dimensionless.

        Parameters
        ----------
        frequency_ghz : float or array_like
            Frequency (or frequencies) f in GHz.

        Returns
        -------
        float or numpy.ndarray
            Zero for f <= 0 (at zero temperature the qubit can only emit into
            the environment), NaN outside ``frequency_range`` and for NaN input.
        """
        frequency = np.asarray(frequency_ghz, dtype=float)
        flat = frequency.reshape(-1)
        values = np.zeros(flat.shape)
        positive = flat > 0
        if np.any(positive):
            values[positive] = self.reduced_impedance(flat[positive])
        values[np.isnan(flat)] = np.nan
        values = values.reshape(frequency.shape)
        return float(values) if values.ndim == 0 else values

    def spectral_density(self, frequency_ghz):
        """Return rho(omega) = 8 omega r(omega) in rad/s, at f = omega / 2 pi.

        Parameters
        ----------
        frequency_ghz : float or array_like
            Frequency (or frequencies) f in GHz.

        Returns
        -------
        float or numpy.ndarray
            Spectral density in rad/s. The rate of a process that emits one
            photon at f is 2 pi rho Lambda^(2|p|) |F_P|^2, in 1/s.
        """
        values = 8.0 * ghz_to_rad_per_s(frequency_ghz) * self.r(frequency_ghz)
        return float(values) if np.ndim(values) == 0 else values

    def plot(self, frequencies=None, ax=None, show_data=True, show_labels=True,
             logy=True, figsize=(6.0, 2.8), title=None, **line_kwargs):
        """Plot Re Z_J(f) = R_Q r(f), in ohms, against the frequency f in GHz.

        Parameters
        ----------
        frequencies : array_like, optional
            Frequencies (GHz) at which to plot. By default: the whole data grid
            (``from_admittance``, ``from_impedance``), or a range around all modes
            sampled densely near each peak (``lorentzian``). An environment made
            directly from a function needs this argument, unless its
            ``frequency_range`` is finite.
        ax : matplotlib Axes, optional
            Axes to draw on, for example to overlay several environments. By
            default a new figure is made.
        show_data : bool, default True
            For ``from_admittance`` and ``from_impedance``: mark the data points,
            on the curve, or as ticks along the frequency axis when more than 300
            are in view.
        show_labels : bool, default True
            For ``lorentzian``: write the parameters of each mode above its peak,
            as f_k, kappa_k / 2 pi and g_k / 2 pi, with the modes numbered
            k = 1, 2, ... in the order they were given.
        logy : bool, default True
            Logarithmic vertical axis.
        figsize : tuple of float, default (6.0, 2.8)
            Width and height in inches of the new figure (ignored when ``ax`` is given).
        title : str, optional
            Panel title. By default the environment's label, for a new figure.
        **line_kwargs
            Passed to matplotlib's ``plot`` for the curve, e.g. ``label``,
            ``color``, ``linestyle``. A legend is drawn when ``label`` is given.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from .plotting import plot_environment  # matplotlib is imported only here

        return plot_environment(self, frequencies=frequencies, ax=ax,
                                show_data=show_data, show_labels=show_labels,
                                logy=logy, figsize=figsize, title=title, **line_kwargs)

    @classmethod
    def from_admittance(
        cls, frequencies, admittance, units: str = "GHz", label: str = ""
    ) -> Environment:
        """Build the environment from the complex admittance at the junction port.

        Parameters
        ----------
        frequencies : array_like, shape (k,)
            Positive, strictly increasing frequencies, in ``units``.
        admittance : array_like, shape (k,), complex
            Y_J at these frequencies, in siemens. Both parts are needed, because
            Re Z_J = Re Y_J / |Y_J|^2.
        units : str, default "GHz"
            Unit of ``frequencies``: "GHz", "MHz", "kHz" or "Hz".
        label : str, optional
            Free-text description.

        Returns
        -------
        Environment

        Notes
        -----
        Between grid points the real and imaginary parts of Y_J are interpolated
        linearly, and r = Re(1 / Y_J) / R_Q is computed from the interpolated
        value. Near a mode of angular frequency omega_s, Re Z_J is a Lorentzian whose
        width is the mode's energy decay rate kappa_s, while Y_J is approximately
        G_s + 2i C_s (omega - omega_s), with G_s = Re Y_J(omega_s), C_s half the slope
        of Im Y_J at omega_s, and kappa_s = G_s / C_s. Y_J stays close to linear up to
        the nearest pole of Y_J: for a capacitively coupled resonator about
        eta^2 omega_s / 2 below the mode, with eta^2 = C_c^2 / [(C_q + C_c)(C_r + C_c)]
        in the notation of the theory note (Appendix A), usually several linewidths
        away. Interpolating Y_J therefore needs fewer grid points than
        interpolating Z_J would, but the grid must still resolve that distance.
        Check convergence by repeating the calculation on a thinned grid.
        Outside the grid, r is NaN. A passive network has Re Y_J >= 0; a warning
        is issued where the data violate this (r is negative there).
        """
        frequencies = np.array(frequencies, dtype=float) * factor_to_ghz(units)
        admittance = np.array(admittance, dtype=complex)
        _check_grid(frequencies, admittance, "admittance")
        if np.any(admittance == 0):
            raise ValueError(
                "admittance must not be zero at any frequency (Z_J would be infinite)."
            )
        num_negative = np.count_nonzero(admittance.real < 0)
        if num_negative:
            warnings.warn(
                f"Re Y_J < 0 at {num_negative} of {admittance.size} frequencies. "
                f"A passive network has Re Y_J >= 0; r(f) is negative there.",
                stacklevel=2,
            )
        frequencies.setflags(write=False)
        admittance.setflags(write=False)

        def reduced_impedance(f):
            real = np.interp(f, frequencies, admittance.real, left=np.nan, right=np.nan)
            imag = np.interp(f, frequencies, admittance.imag, left=np.nan, right=np.nan)
            result = np.full(real.shape, np.nan)  # NaN outside the grid
            inside = ~np.isnan(real)
            result[inside] = (
                (1.0 / (real[inside] + 1j * imag[inside])).real / RESISTANCE_QUANTUM
            )
            return result

        frequency_range = (float(frequencies[0]), float(frequencies[-1]))
        return cls(reduced_impedance, frequency_range, label,
                   data=(frequencies, admittance))

    @classmethod
    def from_impedance(
        cls, frequencies, impedance, units: str = "GHz", label: str = ""
    ) -> Environment:
        """Build the environment from the complex impedance at the junction port.

        The impedance Z_J (in ohms) is converted into Y_J = 1 / Z_J, which is then
        interpolated as in ``from_admittance``; see there for the parameters.
        """
        impedance = np.array(impedance, dtype=complex)
        if np.any(impedance == 0):
            raise ValueError(
                "impedance must not be zero at any frequency (Y_J would be infinite)."
            )
        return cls.from_admittance(frequencies, 1.0 / impedance, units=units, label=label)

    @classmethod
    def lorentzian(
        cls, frequency, linewidth, coupling, units: str = "GHz", label: str = ""
    ) -> Environment:
        """Build an environment of one or several modes with Lorentzian line shapes.

        rho(omega) = sum_s (g_s^2 / pi) (kappa_s / 2) / ((omega - omega_s)^2 + kappa_s^2 / 4),
        which in cyclic frequencies (GHz) reads

            r(f) = sum_s g_s^2 kappa_s / [16 pi f ((f - f_s)^2 + kappa_s^2 / 4)].

        Parameters
        ----------
        frequency : float or array_like
            Mode frequencies f_s = omega_s / 2 pi, in ``units``.
        linewidth : float or array_like
            Energy decay rates kappa_s / 2 pi (full width at half maximum of the
            Lorentzian), in ``units``.
        coupling : float or array_like
            Couplings g_s / 2 pi between the qubit's N and each mode, in ``units``.
            The three arguments must have the same length, or be single numbers.
        units : str, default "GHz"
            Unit of all three arguments: "GHz", "MHz", "kHz" or "Hz".
        label : str, optional
            Free-text description.

        Returns
        -------
        Environment
            Defined for all positive frequencies.

        Notes
        -----
        A Lorentzian describes the environment well near its modes. Far from them
        its tails differ from those of a real circuit; for strongly detuned
        processes an environment built from the admittance is more reliable.
        """
        to_ghz = factor_to_ghz(units)
        arrays = [np.atleast_1d(np.asarray(x, dtype=float)) * to_ghz
                  for x in (frequency, linewidth, coupling)]
        if any(a.ndim != 1 for a in arrays):
            raise ValueError("frequency, linewidth and coupling must be numbers or 1-D arrays.")
        try:
            mode_frequency, mode_linewidth, mode_coupling = (
                np.array(a) for a in np.broadcast_arrays(*arrays)
            )
        except ValueError:
            raise ValueError(
                "frequency, linewidth and coupling must have the same length "
                "(or be single numbers)."
            ) from None
        for name, values in (("frequency", mode_frequency),
                             ("linewidth", mode_linewidth),
                             ("coupling", mode_coupling)):
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain only finite numbers.")
        if np.any(mode_frequency <= 0):
            raise ValueError("Mode frequencies must be positive.")
        if np.any(mode_linewidth <= 0):
            raise ValueError("Linewidths must be positive.")

        for values in (mode_frequency, mode_linewidth, mode_coupling):
            values.setflags(write=False)

        def reduced_impedance(f):
            column = f[:, np.newaxis]
            terms = mode_coupling**2 * mode_linewidth / (
                (column - mode_frequency) ** 2 + mode_linewidth**2 / 4
            )
            return terms.sum(axis=1) / (16.0 * np.pi * f)

        return cls(reduced_impedance, (0.0, np.inf), label,
                   modes=(mode_frequency, mode_linewidth, mode_coupling))


def _check_grid(frequencies, values, name):
    """Validate a frequency grid and the data given on it."""
    if frequencies.ndim != 1 or frequencies.size < 2:
        raise ValueError(
            "frequencies must be a one-dimensional array with at least two points."
        )
    if values.shape != frequencies.shape:
        raise ValueError(
            f"{name} must have the same shape as frequencies {frequencies.shape}, "
            f"but it has shape {values.shape}."
        )
    if not (np.all(np.isfinite(frequencies)) and np.all(np.isfinite(values))):
        raise ValueError(f"frequencies and {name} must contain only finite numbers.")
    if frequencies[0] <= 0:
        raise ValueError("frequencies must be positive.")
    if np.any(np.diff(frequencies) <= 0):
        raise ValueError("frequencies must be strictly increasing.")
