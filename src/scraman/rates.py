"""Rates of drive-induced transitions that emit one photon into the environment.

A process P = (i -> f, p) takes the qubit from level |i> to level |f> != |i>,
absorbs p drive photons (p < 0: emits |p| photons into the drive mode) and emits
one photon into the environment at the angular frequency

    omega_out = E_i - E_f + p omega_d > 0.

To leading order in the drive strength Lambda its rate is (Fermi's golden rule)

    Gamma_P = 2 pi rho(omega_out) Lambda^(2|p|) |F_P|^2,

with rho the spectral density of the environment, N_mn = <m|N|n> the matrix
elements of the Cooper-pair number N, and the reduced amplitude (Sec. 3.4 of the
theory note)

    F_P = sum_words sum_{m_1..m_|p|} N_{f m_|p|} ... N_{m_1 i} / (D_1 ... D_|p|),
    D_k = E_i - E_{m_k} + a_k omega_d - Omega_k.

A "word" is one ordering of the |p| drive vertices and the one emission vertex;
a_k is the number of drive photons absorbed after k vertices (negative for p < 0),
and Omega_k is omega_out once the emission vertex has occurred, 0 before. For
p = 0 this is the Purcell decay, F_P = <f|N|i>.

All frequencies are in GHz (divided by 2 pi); then Lambda^(2|p|) |F_P|^2 is
dimensionless, and rates are returned in 1/s. Energies are the bare ones (no
AC Stark dressing); the amplitude diverges where a denominator D_k vanishes, at a
multiphoton resonance, where leading-order perturbation theory fails.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .drive import (
    PERTURBATION_WARNING_THRESHOLD,
    Drive,
    _check_transition,
    _stark_coefficients_rows,
)

_VALID_HOLDS = ("stark_shift", "strength")


# --------------------------------------------------------------------------
# Amplitudes
# --------------------------------------------------------------------------

def _amplitudes(energies, coupling, initial, finals, photons, drive_frequency):
    """F_P for the processes (initial -> f, photons), for every f in ``finals``.

    Returns a complex array of the same length as ``finals``, in GHz^-|p|. The
    caller makes sure that omega_out > 0 for every final state.
    """
    size, count = energies.size, abs(photons) + 1  # count: number of vertices
    step = int(np.sign(photons))  # drive photons absorbed at each drive vertex
    frequency_out = energies[initial] - energies[finals] + photons * drive_frequency
    columns = np.arange(finals.size)
    total = np.zeros(finals.size, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        for emission in range(count):  # position of the emission vertex in the word
            # One column per final state; the columns differ only after the emission.
            state = np.zeros((size, finals.size), dtype=complex)
            state[initial, :] = 1.0
            absorbed, emitted = 0, False
            for vertex in range(count):
                state = coupling @ state
                if vertex == emission:
                    emitted = True
                else:
                    absorbed += step
                if vertex < count - 1:  # propagate in the intermediate state
                    denominator = (energies[initial] - energies[:, np.newaxis]
                                   + absorbed * drive_frequency
                                   - (frequency_out[np.newaxis, :] if emitted else 0.0))
                    state = _divide(state, denominator)
            total += state[finals, columns]
    return total


def _divide(numerator, denominator):
    """numerator / denominator, with 0 where the numerator is 0.

    A path whose coupling factor vanishes does not exist, even where its energy
    denominator vanishes too; a nonzero numerator over a zero denominator (a true
    resonance) still gives infinity.
    """
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    result = np.zeros(numerator.shape, dtype=complex)
    np.divide(numerator, denominator, out=result, where=numerator != 0)
    return result


def _path_terms(energies, coupling, initial, final, photons, drive_frequency):
    """All terms of F_P, word by word: [(labels, terms, denominators), ...].

    ``terms`` has one axis per intermediate state (m_1, ..., m_|p|); entry k of
    ``denominators`` holds D_k as a function of m_k.
    """
    count = abs(photons) + 1
    step = int(np.sign(photons))
    frequency_out = energies[initial] - energies[final] + photons * drive_frequency
    drive_label = "+d" if step > 0 else "-d"
    words = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for emission in range(count):
            labels = tuple("out" if v == emission else drive_label for v in range(count))
            terms = coupling[:, initial].astype(complex)  # after the first vertex, over m_1
            denominators = []
            absorbed, emitted = 0, False
            for vertex in range(count):
                if vertex > 0:
                    if vertex == count - 1:  # last vertex: go to the final state
                        terms = terms * coupling[final, :]
                    else:  # terms[..., m_prev, m_new] = terms[..., m_prev] N[m_new, m_prev]
                        terms = terms[..., :, np.newaxis] * coupling.T
                if vertex == emission:
                    emitted = True
                else:
                    absorbed += step
                if vertex < count - 1:
                    denominator = (energies[initial] - energies + absorbed * drive_frequency
                                   - (frequency_out if emitted else 0.0))
                    terms = _divide(terms, denominator)
                    denominators.append(denominator)
            if count == 1:  # p = 0: the single term <f|N|i>
                terms = np.asarray(coupling[final, initial], dtype=complex)
            words.append((labels, terms, denominators))
    return words


# --------------------------------------------------------------------------
# Rate table: all processes from one initial state, for one drive
# --------------------------------------------------------------------------

# frozen=True: the fields cannot be reassigned after creation.
# eq=False:    comparing tables with == is not meaningful.
# repr=False:  a short custom __repr__ is defined below.
@dataclass(frozen=True, eq=False, repr=False)
class RateTable:
    """Rates of all processes (initial -> f, p) for one drive.

    Create it with ``rate_table(...)``. The per-process arrays have one entry per
    process with omega_out > 0, sorted by p and then by f.

    Attributes
    ----------
    spectrum, environment, drive :
        The inputs.
    initial : int
        The initial level i.
    max_photons : int
        Processes with |p| <= max_photons are included.
    final : numpy.ndarray of int
        Final level f of each process.
    photons : numpy.ndarray of int
        Number p of drive photons absorbed (negative: emitted into the drive).
    frequency_out : numpy.ndarray
        omega_out / 2 pi of the emitted photon, in GHz.
    amplitude : numpy.ndarray of complex
        F_P, in GHz^-|p|.
    rate : numpy.ndarray
        Gamma_P in 1/s; NaN where omega_out lies outside the environment's range.
    perturbation_parameter : float
        Drive.perturbation_parameter for the levels 0 ... max(initial, 1).
    """

    spectrum: object
    environment: object
    drive: Drive
    initial: int
    max_photons: int
    final: np.ndarray
    photons: np.ndarray
    frequency_out: np.ndarray
    amplitude: np.ndarray
    rate: np.ndarray
    perturbation_parameter: float

    def __repr__(self) -> str:
        return (f"RateTable(initial={self.initial}, f_d={self.drive.frequency:.6g} GHz, "
                f"Lambda/2pi={self.drive.strength:.6g} GHz, processes={self.final.size}, "
                f"total={self.total:.4g} 1/s)")

    @property
    def total(self) -> float:
        """Total rate out of the initial level, in 1/s (processes of unknown rate excluded)."""
        return float(np.nansum(self.rate))

    def total_by_photons(self) -> dict:
        """{p: total rate of the processes with p drive photons} in 1/s."""
        return {int(p): float(np.nansum(self.rate[self.photons == p]))
                for p in np.unique(self.photons)}

    def total_by_final(self) -> dict:
        """{f: total rate into the final level f} in 1/s."""
        return {int(f): float(np.nansum(self.rate[self.final == f]))
                for f in np.unique(self.final)}

    def top(self, k: int = 10) -> list:
        """The k processes with the largest rates, largest first, as a list of dicts.

        Each dict has the keys "final", "photons", "frequency_out" (GHz),
        "rate" (1/s) and "fraction" (of the total rate).
        """
        known = np.where(np.isnan(self.rate), -np.inf, self.rate)
        order = np.argsort(known)[::-1][: int(k)]
        total = self.total
        return [
            {"final": int(self.final[j]), "photons": int(self.photons[j]),
             "frequency_out": float(self.frequency_out[j]), "rate": float(self.rate[j]),
             "fraction": float(self.rate[j] / total) if total > 0 else np.nan}
            for j in order if np.isfinite(known[j])
        ]

    def summary(self, k: int = 10) -> str:
        """Text table of the k largest processes, with the total rate."""
        lines = [
            f"Rates out of |{self.initial}>: f_d = {self.drive.frequency:.6g} GHz, "
            f"Lambda/2pi = {self.drive.strength:.6g} GHz, perturbation parameter "
            f"{self.perturbation_parameter:.3f}",
            f"total rate: {self.total:.4e} 1/s",
            "   final   p   f_out (GHz)     rate (1/s)    fraction",
        ]
        for row in self.top(k):
            lines.append(f"   |{row['final']:>2}>  {row['photons']:+d}   {row['frequency_out']:10.4f}"
                         f"   {row['rate']:12.4e}   {row['fraction']:9.3%}")
        unknown = int(np.count_nonzero(np.isnan(self.rate)))
        if unknown:
            lines.append(f"({unknown} processes emit outside the environment's frequency range; "
                         f"their rates are unknown and not included)")
        return "\n".join(lines)

    def paths(self, final: int, photons: int, top: int = 5) -> list:
        """The largest terms of the amplitude F_P of one process.

        Every term belongs to one word (ordering of the vertices) and one sequence
        of intermediate states. Its share of the amplitude is
        s = Re(t F_P^*) / |F_P|^2: the shares of all terms add up to 1, and a
        negative share means destructive interference with the total.

        Parameters
        ----------
        final : int
            Final level f.
        photons : int
            Number p of drive photons absorbed.
        top : int, default 5
            Number of terms to return, largest |t| first.

        Returns
        -------
        list of dict
            Keys: "word" (vertices in order: "+d" absorbs a drive photon, "-d"
            emits one into the drive, "out" emits the photon into the
            environment), "states" (i, m_1, ..., f), "denominators" (D_k in GHz),
            "term" (complex, GHz^-|p|) and "share" (NaN when the terms cancel, so
            that F_P vanishes to rounding error).
        """
        final, photons = int(final), int(photons)
        selected = np.nonzero((self.final == final) & (self.photons == photons))[0]
        if selected.size == 0:
            raise ValueError(
                f"No process |{self.initial}> -> |{final}> with p = {photons} in this table "
                f"(it is forbidden by energy conservation, has f = i, or |p| > max_photons)."
            )
        words = _path_terms(self.spectrum.energies, self.spectrum.coupling, self.initial,
                            final, photons, self.drive.frequency)
        flat_terms, word_index, flat_index = [], [], []
        for w, (_, terms, _) in enumerate(words):
            flat = np.ravel(terms)
            flat_terms.append(flat)
            word_index.append(np.full(flat.size, w))
            flat_index.append(np.arange(flat.size))
        flat_terms = np.concatenate(flat_terms)
        word_index = np.concatenate(word_index)
        flat_index = np.concatenate(flat_index)
        total = flat_terms.sum()
        magnitude = np.abs(flat_terms)
        # Shares are undefined when the terms cancel (|F_P| at rounding level).
        cancelled = abs(total) <= 1e-12 * max(float(np.nanmax(magnitude, initial=0.0)), 1e-300)
        order = np.argsort(np.nan_to_num(magnitude, nan=-1.0))[::-1][: int(top)]
        rows = []
        for j in order:
            labels, terms, denominators = words[word_index[j]]
            states = np.unravel_index(flat_index[j], np.shape(terms)) if np.ndim(terms) else ()
            states = tuple(int(m) for m in states)
            share = np.nan if cancelled else float((flat_terms[j] * np.conj(total)).real / abs(total) ** 2)
            rows.append({
                "word": " ".join(labels),
                "states": (self.initial, *states, final),
                "denominators": tuple(float(denominators[k][m]) for k, m in enumerate(states)),
                "term": complex(flat_terms[j]),
                "share": share,
            })
        return rows

    def paths_summary(self, final: int, photons: int, top: int = 5) -> str:
        """Text table of the largest terms of F_P; see ``paths``."""
        rows = self.paths(final, photons, top)
        amplitude = self.amplitude[(self.final == int(final)) & (self.photons == int(photons))][0]
        lines = [f"Largest terms of F_P for |{self.initial}> -> |{final}>, p = {photons:+d}; "
                 f"|F_P| = {abs(amplitude):.3e} (shares of all terms add up to 1):",
                 "   word            states               share      |term|"]
        for row in rows:
            states = " -> ".join(str(m) for m in row["states"])
            lines.append(f"   {row['word']:<15} {states:<20} {row['share']:+8.3f}   {abs(row['term']):.3e}")
        if rows and abs(rows[0]["term"]) == 0:
            lines.append("   every term vanishes: the matrix elements forbid this process")
        elif rows and np.isnan(rows[0]["share"]):
            lines.append("   the terms cancel: F_P vanishes to rounding error, so shares are undefined")
        else:
            lines.append(f"   these {len(rows)} terms: total share {sum(r['share'] for r in rows):+.3f}")
        return "\n".join(lines)

    def plot(self, by_photons=False, ax=None, figsize=(7.2, 3.0), title=None):
        """Bar chart of the rates into each final state, on a logarithmic scale.

        Parameters
        ----------
        by_photons : bool, default False
            False: one bar per final state, its total rate (summed over p).
            True: a group of bars per final state, one bar and colour per p.
        ax, figsize, title :
            Axes to draw on (default: a new figure of size ``figsize``); title
            (default: the initial state, drive and total rate).

        Returns
        -------
        matplotlib.axes.Axes
        """
        from .plotting import plot_rate_table  # matplotlib is imported only here

        return plot_rate_table(self, by_photons=by_photons, ax=ax, figsize=figsize, title=title)


def rate_table(spectrum, environment, drive, initial: int = 0, max_photons: int = 3) -> RateTable:
    """Rates of all processes (initial -> f, p) with |p| <= max_photons, for one drive.

    Parameters
    ----------
    spectrum : QubitSpectrum
        Its levels are both the final states and the intermediate states.
    environment : Environment
    drive : Drive
    initial : int, default 0
        Initial level i.
    max_photons : int, default 3
        Largest number |p| of drive photons absorbed or emitted.

    Returns
    -------
    RateTable

    Warns if the drive's perturbation parameter for the levels 0 ... max(initial, 1)
    exceeds 0.3.
    """
    initial, max_photons = _check_initial(spectrum, initial), _check_max_photons(max_photons)
    levels = max(initial, 1) + 1
    drive._warn_if_strong(spectrum, levels=levels)
    final, photons, frequency_out, amplitude, rate = _processes(
        spectrum, environment, initial, max_photons, drive.frequency, drive.strength_squared)
    for array in (final, photons, frequency_out, amplitude, rate):
        array.setflags(write=False)
    return RateTable(spectrum, environment, drive, initial, max_photons, final, photons,
                     frequency_out, amplitude, rate,
                     drive.perturbation_parameter(spectrum, levels=levels)[0])


def _processes(spectrum, environment, initial, max_photons, drive_frequency, strength_squared):
    """All allowed processes from ``initial``: arrays final, photons, f_out, F_P, rate."""
    energies, coupling = spectrum.energies, spectrum.coupling
    candidates = np.array([f for f in range(spectrum.num_levels) if f != initial])
    columns = {name: [] for name in ("final", "photons", "frequency_out", "amplitude", "rate")}
    for photons in range(-max_photons, max_photons + 1):
        frequency_out = energies[initial] - energies[candidates] + photons * drive_frequency
        allowed = frequency_out > 0
        if not np.any(allowed):
            continue
        finals = candidates[allowed]
        amplitude = _amplitudes(energies, coupling, initial, finals, photons, drive_frequency)
        rate = (2 * np.pi * environment.spectral_density(frequency_out[allowed])
                * strength_squared ** abs(photons) * np.abs(amplitude) ** 2)
        columns["final"].append(finals)
        columns["photons"].append(np.full(finals.size, photons))
        columns["frequency_out"].append(frequency_out[allowed])
        columns["amplitude"].append(amplitude)
        columns["rate"].append(np.atleast_1d(rate))
    if not columns["final"]:
        empty = np.array([], dtype=float)
        return (np.array([], dtype=int), np.array([], dtype=int), empty,
                np.array([], dtype=complex), empty)
    return tuple(np.concatenate(columns[name]) for name in columns)


# --------------------------------------------------------------------------
# Frequency sweep
# --------------------------------------------------------------------------

@dataclass(frozen=True, eq=False, repr=False)
class FrequencySweep:
    """Rates from one initial level as functions of the drive frequency.

    Create it with ``sweep_drive_frequency(...)``.

    Attributes
    ----------
    spectrum, environment :
        The inputs.
    drive : Drive
        The reference drive: its AC Stark shift or its strength is held fixed.
    hold : str
        "stark_shift" or "strength".
    transition : (int, int)
        Levels (a, b) whose AC Stark shift is held fixed (hold="stark_shift").
    stark_shift : float or None
        The held shift delta omega_ba / 2 pi in GHz (hold="stark_shift").
    initial, max_photons : int
        As for ``rate_table``.
    frequencies : numpy.ndarray
        Drive frequencies f_d in GHz, increasing.
    strength_squared : numpy.ndarray
        (Lambda / 2 pi)^2 in GHz^2 at each frequency; NaN where no strength
        reproduces the held AC Stark shift.
    perturbation_parameter : numpy.ndarray
        Drive.perturbation_parameter for the levels 0 ... max(initial, a, b), at
        each frequency (NaN where the strength is undefined).
    computed : numpy.ndarray of bool
        Where the rates were computed. With hold="stark_shift", only where the
        held shift is reproduced with a perturbation parameter <= 0.3; with
        hold="strength", everywhere.
    finals : numpy.ndarray of int
        The final levels, all levels except the initial one.
    photons : numpy.ndarray of int
        The values of p, from -max_photons to max_photons.
    rates : numpy.ndarray
        Rates in 1/s, shape (frequencies, finals, photons): 0 for processes
        forbidden by energy conservation, NaN where not computed or where the
        photon is emitted outside the environment's frequency range.
    """

    spectrum: object
    environment: object
    drive: Drive
    hold: str
    transition: tuple
    stark_shift: float | None
    initial: int
    max_photons: int
    frequencies: np.ndarray
    strength_squared: np.ndarray
    perturbation_parameter: np.ndarray
    computed: np.ndarray
    finals: np.ndarray
    photons: np.ndarray
    rates: np.ndarray

    def __repr__(self) -> str:
        return (f"FrequencySweep(initial={self.initial}, hold={self.hold!r}, "
                f"f_d from {self.frequencies[0]:.6g} to {self.frequencies[-1]:.6g} GHz, "
                f"{self.frequencies.size} points, {int(self.computed.sum())} computed)")

    @property
    def total(self) -> np.ndarray:
        """Total rate out of the initial level at each frequency, 1/s (NaN where not computed)."""
        return self._masked(np.nansum(self.rates, axis=(1, 2)))

    def by_photons(self) -> dict:
        """{p: total rate of the processes with p drive photons, at each frequency}."""
        return {int(p): self._masked(np.nansum(self.rates[:, :, k], axis=1))
                for k, p in enumerate(self.photons)}

    def by_final(self) -> dict:
        """{f: total rate into the final level f, at each frequency}."""
        return {int(f): self._masked(np.nansum(self.rates[:, j, :], axis=1))
                for j, f in enumerate(self.finals)}

    def table_at(self, frequency: float) -> RateTable:
        """The RateTable at one drive frequency (GHz), with this sweep's drive strength rule."""
        strength_squared = self._strength_squared(np.array([float(frequency)]))[0]
        if not np.isfinite(strength_squared):
            raise ValueError(
                f"At {frequency} GHz no drive strength reproduces the held AC Stark shift "
                f"({1e3 * self.stark_shift:.4g} MHz of the {self.transition[0]}->"
                f"{self.transition[1]} transition)."
            )
        drive = Drive(float(frequency), strength_squared, label=f"sweep, hold={self.hold}")
        return rate_table(self.spectrum, self.environment, drive, self.initial, self.max_photons)

    def plot(self, by="total", top=5, ax=None, figsize=(7.2, 3.0), title=None, purcell=False):
        """Plot the rates against the drive frequency, on a logarithmic scale.

        Parameters
        ----------
        by : {"total", "photons", "final"}, default "total"
            Show the total rate only, or also its split by p, or by final level
            (the ``top`` levels with the highest peaks, listed in order of level).
            Each level has a fixed colour, the same in every plot.
        top : int, default 5
            Number of final levels shown with by="final".
        ax, figsize, title :
            As for the other plot methods.
        purcell : bool, default False
            Include the Purcell decay (the processes with p = 0). It does not depend
            on the drive frequency, so by default it is left out and every curve,
            the total included, shows only the drive-induced rates. The data
            (``total``, ``by_photons``, ``by_final``) always include it.

        Regions where the perturbation parameter exceeds 0.3 are shaded; with
        hold="stark_shift", so are the frequencies where no drive strength
        reproduces the held AC Stark shift.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from .plotting import plot_sweep  # matplotlib is imported only here

        return plot_sweep(self, by=by, top=top, ax=ax, figsize=figsize, title=title, purcell=purcell)

    def _masked(self, values):
        return np.where(self.computed, values, np.nan)

    def _strength_squared(self, frequencies):
        return _held_strength(self.spectrum, self.drive, self.hold, self.transition,
                              self.stark_shift, frequencies)


def sweep_drive_frequency(spectrum, environment, drive, frequencies, hold: str = "stark_shift",
                          transition=(0, 1), initial: int = 0, max_photons: int = 3) -> FrequencySweep:
    """Rates from one initial level for a range of drive frequencies.

    Parameters
    ----------
    spectrum : QubitSpectrum
    environment : Environment
    drive : Drive
        The reference drive, for example calibrated with ``Drive.from_stark_shift``.
    frequencies : array_like
        Drive frequencies f_d in GHz.
    hold : {"stark_shift", "strength"}, default "stark_shift"
        What stays fixed as f_d changes:

        * "stark_shift": the AC Stark shift delta omega_ba that the reference drive
          produces on the transition a -> b. The strength is recalibrated at every
          frequency, Lambda^2 = delta omega_ba / (2 Delta K_ba(omega_d)), and rates are
          computed only where this has a solution with perturbation parameter
          <= 0.3, i.e. where the leading-order AC Stark shift is valid.
        * "strength": Lambda itself; rates are computed at every frequency.
    transition : (int, int), default (0, 1)
        The levels (a, b) whose AC Stark shift is held fixed.
    initial : int, default 0
    max_photons : int, default 3

    Returns
    -------
    FrequencySweep
    """
    if hold not in _VALID_HOLDS:
        raise ValueError(f"hold must be one of {_VALID_HOLDS}; got {hold!r}.")
    a, b = _check_transition(spectrum, transition)
    initial, max_photons = _check_initial(spectrum, initial), _check_max_photons(max_photons)
    frequencies = np.sort(np.asarray(frequencies, dtype=float).ravel())
    if frequencies.size == 0 or not np.all(np.isfinite(frequencies)) or frequencies[0] <= 0:
        raise ValueError("frequencies must be positive, finite drive frequencies in GHz.")

    stark_shift = None
    if hold == "stark_shift":
        k_ref = _stark_coefficients_rows(spectrum, np.array([a, b]), np.asarray(drive.frequency))
        stark_shift = float(2.0 * drive.strength_squared * (k_ref[1] - k_ref[0]))
    strength_squared = _held_strength(spectrum, drive, hold, (a, b), stark_shift, frequencies)
    levels = max(initial, a, b) + 1
    parameter = _perturbation_parameters(spectrum, frequencies, strength_squared, levels)
    computed = np.isfinite(strength_squared)
    if hold == "stark_shift":
        computed &= parameter <= PERTURBATION_WARNING_THRESHOLD

    finals = np.array([f for f in range(spectrum.num_levels) if f != initial])
    photons = np.arange(-max_photons, max_photons + 1)
    rates = np.full((frequencies.size, finals.size, photons.size), np.nan)
    position = {int(f): j for j, f in enumerate(finals)}
    for index in np.nonzero(computed)[0]:
        rates[index] = 0.0  # forbidden processes have rate 0
        final, p, _, _, rate = _processes(spectrum, environment, initial, max_photons,
                                          frequencies[index], strength_squared[index])
        rates[index, [position[int(f)] for f in final], p + max_photons] = rate

    for array in (frequencies, strength_squared, parameter, computed, finals, photons, rates):
        array.setflags(write=False)
    return FrequencySweep(spectrum, environment, drive, hold, (a, b), stark_shift, initial,
                          max_photons, frequencies, strength_squared, parameter, computed,
                          finals, photons, rates)


def _held_strength(spectrum, drive, hold, transition, stark_shift, frequencies):
    """(Lambda / 2 pi)^2 at each frequency under the given rule (NaN where undefined)."""
    if hold == "strength":
        return np.full(frequencies.size, drive.strength_squared)
    a, b = transition
    k = _stark_coefficients_rows(spectrum, np.array([a, b]), frequencies)
    delta_k = k[1] - k[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        strength_squared = stark_shift / (2.0 * delta_k)
    undefined = ~np.isfinite(delta_k) | (delta_k == 0) | ~np.isfinite(strength_squared) | (strength_squared < 0)
    return np.where(undefined, np.nan, strength_squared)


def _perturbation_parameters(spectrum, frequencies, strength_squared, levels):
    """Drive.perturbation_parameter at each frequency, vectorized (NaN where Lambda is undefined)."""
    levels = min(levels, spectrum.num_levels)
    energies = spectrum.energies
    gaps = energies[:levels, np.newaxis] - energies[np.newaxis, :]  # (levels, d)
    couplings = np.abs(spectrum.coupling[:levels, :]).copy()
    couplings[np.arange(levels), np.arange(levels)] = 0.0  # n = m is not a transition
    f = frequencies[:, np.newaxis, np.newaxis]
    detuning = np.minimum(np.abs(gaps - f), np.abs(gaps + f))  # (frequencies, levels, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = couplings / detuning
    ratio[np.broadcast_to(couplings == 0, ratio.shape)] = 0.0
    return np.sqrt(strength_squared) * ratio.reshape(frequencies.size, -1).max(axis=1)


def _check_initial(spectrum, initial):
    initial = int(initial)
    if not 0 <= initial < spectrum.num_levels:
        raise ValueError(f"initial must be a level between 0 and {spectrum.num_levels - 1}; got {initial}.")
    return initial


def _check_max_photons(max_photons):
    max_photons = int(max_photons)
    if max_photons < 0:
        raise ValueError("max_photons must be a non-negative integer.")
    return max_photons
