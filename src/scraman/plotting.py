"""Plotting functions behind the ``plot`` methods of the package's classes.

matplotlib is imported only when a plot is made, so the rest of the package
works without it. Every function returns the matplotlib Axes it drew on and
never calls ``plt.show()``: in Jupyter the figure appears by itself; in a script,
call ``matplotlib.pyplot.show()`` once at the end.
"""

from __future__ import annotations

import numpy as np

from .units import RESISTANCE_QUANTUM, factor_to_ghz

# Colours: the potential in red; |0> and |1> in black; higher levels in slightly
# dimmer greys.
_POTENTIAL_COLOR = "#EE3B26"
_LOW_LEVEL_COLOR = "black"
_LABEL_GREY = "0.35"  # labels of the higher levels: dark enough to read on white

# Resolution of the figures that these functions create, in dots per inch.
_DPI = 200

# Font sizes (points): axis labels and titles, annotations, tick labels.
_SIZE_LABEL, _SIZE_NOTE, _SIZE_TICK = 10, 9, 8

# Above this many data points in view, Environment.plot marks the data grid with
# ticks along the frequency axis instead of markers on the curve.
_MAX_MARKERS = 300


# --------------------------------------------------------------------------
# QubitSpectrum
# --------------------------------------------------------------------------

def plot_spectrum(spectrum, levels=3, qubit=None, axes=None):
    """Plot the lowest levels of a spectrum and their coupling matrix elements.

    See ``QubitSpectrum.plot`` for the parameters. Returns the two Axes.
    """
    import matplotlib.pyplot as plt

    levels = int(levels)
    if not 1 <= levels <= spectrum.num_levels:
        raise ValueError(
            f"levels must be between 1 and the number of stored levels, "
            f"{spectrum.num_levels}; got {levels}."
        )
    if qubit is not None:  # check before any figure is made
        _check_qubit(spectrum, qubit, levels)

    created = axes is None
    if created:
        fig, axes = plt.subplots(
            1, 2, figsize=(7.2, 3.0), dpi=_DPI, gridspec_kw={"width_ratios": [1.5, 1.0]}
        )
    ax_levels, ax_matrix = axes

    energies = spectrum.energies[:levels]
    colors = _level_colors(levels)
    if qubit is None:
        _draw_ladder(ax_levels, energies, colors)
    else:
        _draw_potential(ax_levels, qubit, levels, colors)
    _label_levels(ax_levels, energies, colors)
    _draw_matrix(ax_matrix, spectrum.coupling[:levels, :levels])

    if created:
        ax_levels.figure.tight_layout()
    return ax_levels, ax_matrix


def _level_colors(levels):
    colors = []
    for m in range(levels):
        if m < 2:
            colors.append(_LOW_LEVEL_COLOR)
        else:  # greys from 0.45 (|2>) to 0.65 (highest level shown)
            fraction = (m - 2) / max(1, levels - 3)
            colors.append(f"{0.45 + 0.2 * fraction:.3f}")
    return colors


def _draw_ladder(ax, energies, colors):
    """Levels as horizontal lines, without a potential."""
    ax.hlines(energies, 0.1, 0.9, colors=colors, linewidth=2.0)
    span = max(energies[-1] - energies[0], 1e-9)
    ax.set_xlim(0, 1)
    ax.set_ylim(energies[0] - 0.08 * span, energies[-1] + 0.12 * span)
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel(r"$(E_m - E_0)/h$ (GHz)", fontsize=_SIZE_LABEL)
    ax.tick_params(labelsize=_SIZE_TICK)
    ax.set_title("Energy levels", loc="left", fontsize=_SIZE_LABEL)


def _check_qubit(spectrum, qubit, levels):
    """Check that ``qubit`` has a one-variable potential and matches the spectrum."""
    import scqubits as scq

    message = (f"{type(qubit).__name__} has no potential(phi) of one phase variable; "
               f"plotting the potential needs a qubit such as Transmon or Fluxonium.")
    if not callable(getattr(qubit, "potential", None)):
        raise ValueError(message)
    try:
        values = np.asarray(qubit.potential(np.zeros(3)), dtype=float)
    except TypeError:
        raise ValueError(message) from None
    if values.shape != (3,):
        raise ValueError(message)

    to_ghz = factor_to_ghz(scq.get_units())
    evals = np.asarray(qubit.eigenvals(evals_count=levels), dtype=float) * to_ghz
    shifted = evals - evals[0]
    tolerance = 1e-6 * max(1.0, float(np.max(np.abs(shifted))))
    if np.max(np.abs(shifted - spectrum.energies[:levels])) > tolerance:
        raise ValueError(
            "The energies of this qubit do not match the spectrum. Pass the qubit "
            "the spectrum was built from, with the same parameters."
        )


def _draw_potential(ax, qubit, levels, colors):
    """Potential U(phi) with each level drawn where E_m > U(phi)."""
    import scqubits as scq
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    to_ghz = factor_to_ghz(scq.get_units())
    evals = np.asarray(qubit.eigenvals(evals_count=levels), dtype=float) * to_ghz
    shifted = evals - evals[0]

    # Potential relative to E_0, on a wide grid first, to find the region below
    # the highest level shown (plus a margin).
    search = np.linspace(-8 * np.pi, 8 * np.pi, 16001)
    potential = np.asarray(qubit.potential(search), dtype=float) * to_ghz - evals[0]
    top = shifted[-1]
    bottom = float(np.min(potential))
    margin = 0.25 * max(top - bottom, 1e-9)
    below = np.nonzero(potential <= top + margin)[0]
    if below[0] == 0 or below[-1] == search.size - 1:
        phi_min, phi_max = -np.pi, np.pi  # the levels reach the edge: periodic potential
    else:
        phi_min, phi_max = search[below[0]], search[below[-1]]
        pad = 0.05 * (phi_max - phi_min)
        phi_min, phi_max = phi_min - pad, phi_max + pad

    phi = np.linspace(phi_min, phi_max, 4001)
    potential = np.asarray(qubit.potential(phi), dtype=float) * to_ghz - evals[0]
    ax.plot(phi, potential, color=_POTENTIAL_COLOR, linewidth=1.8, zorder=1)
    for m in range(levels):
        segment = np.where(potential <= shifted[m], shifted[m], np.nan)
        ax.plot(phi, segment, color=colors[m], linewidth=1.8, zorder=2)

    ax.set_xlim(phi_min, phi_max)
    ax.set_ylim(bottom - 0.06 * (top + margin - bottom), top + margin)
    step = np.pi if phi_max - phi_min <= 6 * np.pi else 2 * np.pi
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(_pi_ticks))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(r"Phase $\varphi$", fontsize=_SIZE_LABEL)
    ax.set_ylabel(r"$(E - E_0)/h$ (GHz)", fontsize=_SIZE_LABEL)
    ax.tick_params(labelsize=_SIZE_TICK)
    ax.set_title(
        rf"{type(qubit).__name__}: potential $U(\varphi)$ and levels",
        loc="left", fontsize=_SIZE_LABEL,
    )
    # Identify the red curve directly: label its right branch near the top,
    # just inside the well.
    label_height = top + 0.75 * margin
    crossing = phi[np.nonzero(potential <= label_height)[0][-1]]
    ax.annotate(
        r"$U(\varphi)$", xy=(crossing, label_height), xytext=(-6, 0),
        textcoords="offset points", ha="right", va="center",
        color=_POTENTIAL_COLOR, fontsize=_SIZE_NOTE,
    )


def _pi_ticks(x, _position):
    k = int(round(x / np.pi))
    if abs(x - k * np.pi) > 1e-9:
        return ""
    return {0: "0", 1: r"$\pi$", -1: r"$-\pi$"}.get(k, rf"${k}\pi$")


def _label_levels(ax, energies, colors):
    """Label each level, outside the right edge, with |m> and (E_m - E_0)/h."""
    y_min, y_max = ax.get_ylim()
    gap = 0.075 * (y_max - y_min)  # minimum vertical distance between labels
    positions = _spread(energies, gap)
    transform = ax.get_yaxis_transform()  # x in axes fraction, y in data
    for m, (energy, position) in enumerate(zip(energies, positions)):
        text_color = colors[m] if m < 2 else _LABEL_GREY
        ax.annotate(
            rf"$|{m}\rangle$  {_format_ghz(energy)}",
            xy=(1.0, energy), xycoords=transform,
            xytext=(1.04, position), textcoords=transform,
            va="center", ha="left", fontsize=_SIZE_NOTE, color=text_color,
            arrowprops=dict(arrowstyle="-", color=text_color, linewidth=0.6,
                            shrinkA=0, shrinkB=0),
            annotation_clip=False,
        )


def _spread(values, gap):
    """Move label positions upward, in order, until neighbours are >= gap apart."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    spread = values[order].copy()
    for k in range(1, spread.size):
        spread[k] = max(spread[k], spread[k - 1] + gap)
    result = np.empty_like(spread)
    result[order] = spread
    return result


def _format_ghz(value):
    """Format an energy in GHz with at most three digits after the decimal point."""
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{'0' if text in ('', '-0') else text} GHz"


def _draw_matrix(ax, matrix):
    """Table of |<m|O|n>| with the values printed in the cells."""
    values = np.abs(matrix)
    size = values.shape[0]
    largest = float(values.max()) if values.max() > 0 else 1.0
    ax.imshow(values, cmap="Blues", vmin=0.0, vmax=largest)
    if size <= 8:
        for m in range(size):
            for n in range(size):
                value = values[m, n]
                text = "0" if value < 1e-10 * largest else f"{value:.2g}"
                color = "white" if value > 0.6 * largest else "black"
                ax.text(n, m, text, ha="center", va="center", fontsize=_SIZE_TICK, color=color)
    kets = [rf"$|{m}\rangle$" for m in range(size)]
    ax.set_xticks(range(size), kets)
    ax.set_yticks(range(size), kets)
    ax.tick_params(labelsize=_SIZE_TICK, length=0)
    ax.set_title(r"Coupling $|\langle m|O|n\rangle|$", loc="left", fontsize=_SIZE_LABEL)


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

def plot_environment(environment, frequencies=None, ax=None, show_data=True,
                     show_labels=True, logy=True, figsize=(6.0, 2.8), title=None,
                     **line_kwargs):
    """Plot Re Z_J(f) of an environment. See ``Environment.plot``. Returns the Axes."""
    import matplotlib.pyplot as plt

    if frequencies is None:  # decided before any figure is made
        frequencies = _default_frequencies(environment)
    else:
        frequencies = np.sort(np.asarray(frequencies, dtype=float).ravel())
    impedance = RESISTANCE_QUANTUM * environment.r(frequencies)

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=figsize, dpi=_DPI)

    line_kwargs.setdefault("color", "black")
    line_kwargs.setdefault("linewidth", 1.2)
    (line,) = ax.plot(frequencies, impedance, **line_kwargs)

    if show_data and environment.data is not None:
        grid = environment.data[0]
        in_view = grid[(grid >= frequencies[0]) & (grid <= frequencies[-1])]
        if in_view.size <= _MAX_MARKERS:  # the data points, on the curve
            ax.plot(in_view, RESISTANCE_QUANTUM * environment.r(in_view), "o",
                    markersize=2.5, markerfacecolor="white", markeredgewidth=0.7,
                    markeredgecolor=line.get_color(), zorder=line.get_zorder() + 1)
        else:  # too many to show on the curve: short ticks along the bottom
            ax.plot(in_view, np.zeros(in_view.size), "|", markersize=5,
                    markeredgewidth=0.5, color=line.get_color(), alpha=0.4,
                    transform=ax.get_xaxis_transform(), clip_on=False)

    if logy:
        ax.set_yscale("log")
    if show_labels and environment.modes is not None:
        _annotate_modes(ax, environment, frequencies, logy)

    ax.set_xlabel("Frequency $f$ (GHz)", fontsize=_SIZE_LABEL)
    ax.set_ylabel(r"$\mathrm{Re}\,Z_J$ ($\Omega$)", fontsize=_SIZE_LABEL)
    ax.tick_params(labelsize=_SIZE_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title is None and created:
        title = environment.label
    if title:
        ax.set_title(title, loc="left", fontsize=_SIZE_LABEL)
    if "label" in line_kwargs:
        ax.legend(frameon=False, fontsize=_SIZE_NOTE)
    if created:
        ax.figure.tight_layout()
    return ax


def _default_frequencies(environment):
    """Frequencies (GHz) that show everything the environment was built from."""
    if environment.data is not None:
        # The data grid, with a few points inside each interval to show the interpolation.
        grid = environment.data[0]
        per_interval = int(np.clip(200_000 // grid.size, 1, 8))
        index = np.linspace(0, grid.size - 1, (grid.size - 1) * per_interval + 1)
        return np.interp(index, np.arange(grid.size), grid)
    if environment.modes is not None:
        # All modes with some room around them, sampled densely near each peak.
        mode_frequency, mode_linewidth, _ = environment.modes
        low = min(0.8 * mode_frequency.min(), np.min(mode_frequency - 10 * mode_linewidth))
        high = max(1.2 * mode_frequency.max(), np.max(mode_frequency + 10 * mode_linewidth))
        low = max(low, 0.01 * mode_frequency.min())
        samples = [np.linspace(low, high, 4001)]
        for f_s, kappa_s in zip(mode_frequency, mode_linewidth):
            samples.append(np.linspace(f_s - 20 * kappa_s, f_s + 20 * kappa_s, 801))
        samples = np.concatenate(samples)
        return np.unique(samples[(samples >= low) & (samples <= high)])
    f_min, f_max = environment.frequency_range
    if np.isfinite(f_min) and np.isfinite(f_max):
        return np.linspace(max(f_min, 1e-9), f_max, 4001)
    raise ValueError(
        "This environment has neither data nor modes to choose a frequency range "
        "from; pass the frequencies to plot, e.g. frequencies=np.linspace(1, 12, 2001)."
    )


def _annotate_modes(ax, environment, frequencies, logy):
    """Write f_k, kappa_k and g_k above each Lorentzian peak in view.

    The modes are numbered k = 1, 2, ... in the order given to ``lorentzian``.
    """
    mode_frequency, mode_linewidth, mode_coupling = environment.modes
    peaks = []
    for k, (f_k, kappa_k, g_k) in enumerate(
        zip(mode_frequency, mode_linewidth, mode_coupling), start=1
    ):
        if not frequencies[0] <= f_k <= frequencies[-1]:
            continue
        peak = RESISTANCE_QUANTUM * environment.r(f_k)
        peaks.append(peak)
        ax.annotate(
            rf"$f_{{{k}}}$ = {_format_frequency(f_k)}" "\n"
            rf"$\kappa_{{{k}}}/2\pi$ = {_format_frequency(kappa_k)}, "
            rf"$g_{{{k}}}/2\pi$ = {_format_frequency(g_k)}",
            xy=(f_k, peak), xytext=(5, 2), textcoords="offset points",
            ha="left", va="bottom", fontsize=_SIZE_TICK,
        )
    if peaks:  # make room above the highest peak for its text
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, max(y_max, max(peaks) * (30 if logy else 1.35)))


# --------------------------------------------------------------------------
# Drive
# --------------------------------------------------------------------------

def plot_drive(drive, spectrum, transition=(0, 1), frequencies=None, ax=None,
               figsize=(6.0, 2.8), title=None):
    """Plot Delta K_ba(f) around the drive frequency. See ``Drive.plot``. Returns the Axes."""
    import matplotlib.pyplot as plt

    from .drive import _check_transition, _stark_coefficients_rows

    a, b = _check_transition(spectrum, transition)
    f_d = drive.frequency
    if frequencies is None:
        frequencies = np.linspace(0.5 * f_d, 1.5 * f_d, 6001)
    else:
        frequencies = np.sort(np.asarray(frequencies, dtype=float).ravel())
    f_low, f_high = frequencies[0], frequencies[-1]

    # Poles of Delta K_ba: transition frequencies |E_an|, |E_bn| with N_an, N_bn != 0.
    energies, coupling = spectrum.energies, np.abs(spectrum.coupling)
    threshold = 1e-10 * max(float(coupling.max()), 1e-300)
    poles = {}
    for level in (a, b):
        for n in range(spectrum.num_levels):
            if n != level and coupling[level, n] > threshold:
                f_pole = abs(energies[level] - energies[n])
                if f_low < f_pole < f_high:
                    poles[(min(level, n), max(level, n))] = f_pole

    values = _stark_coefficients_rows(spectrum, np.array([a, b]), frequencies)
    delta = values[1] - values[0]
    k_d = _stark_coefficients_rows(spectrum, np.array([a, b]), np.asarray(f_d))
    delta_d = float(k_d[1] - k_d[0])

    # Vertical range: a few times the typical value, so that the poles do not hide it.
    finite = np.abs(delta[np.isfinite(delta)])
    scale = max(abs(delta_d) if np.isfinite(delta_d) else 0.0,
                float(np.median(finite)) if finite.size else 1.0)
    limit = 4.0 * scale
    shown = np.where(np.abs(delta) > 20 * limit, np.nan, delta)
    for f_pole in poles.values():  # break the curve where it jumps across a pole
        index = np.searchsorted(frequencies, f_pole)
        if 0 < index < frequencies.size:
            shown[index] = np.nan

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=figsize, dpi=_DPI)

    ax.axhline(0.0, color="0.6", linewidth=0.6)
    step = 1e-3 * (f_high - f_low)
    for (m, n), f_pole in poles.items():
        ax.axvline(f_pole, color="0.6", linestyle="--", linewidth=0.7)
        # Put the label on the side where the curve goes to -infinity, so that the
        # top of that side is empty.
        k_left = _stark_coefficients_rows(spectrum, np.array([a, b]), np.asarray(f_pole - step))
        left_goes_up = (k_left[1] - k_left[0]) > 0
        ax.annotate(
            rf"${m}\leftrightarrow{n}$", xy=(f_pole, 0.97), xycoords=ax.get_xaxis_transform(),
            xytext=(3 if left_goes_up else -3, 0), textcoords="offset points",
            rotation=90, ha="left" if left_goes_up else "right", va="top",
            fontsize=_SIZE_TICK, color=_LABEL_GREY,
        )
    ax.plot(frequencies, shown, color="black", linewidth=1.2)
    if np.isfinite(delta_d):
        ax.plot([f_d], [delta_d], "o", color=_POTENTIAL_COLOR, markersize=5, zorder=3)
        # Label below and to the right of the point, away from the curve when it
        # rises, above and to the right when it falls.
        rising = (_stark_coefficients_rows(spectrum, np.array([a, b]), np.asarray(f_d + step))
                  @ np.array([-1.0, 1.0])) > delta_d
        ax.annotate(
            rf"$f_d$ = {_format_frequency(f_d)}, $\Lambda/2\pi$ = {_format_frequency(drive.strength)}",
            xy=(f_d, delta_d), xytext=(8, -8 if rising else 8), textcoords="offset points",
            va="top" if rising else "bottom", fontsize=_SIZE_NOTE, color=_POTENTIAL_COLOR,
        )

    ax.set_xlim(f_low, f_high)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("Drive frequency $f$ (GHz)", fontsize=_SIZE_LABEL)
    ax.set_ylabel(rf"$\Delta K_{{{b}{a}}}$ (GHz$^{{-1}}$)", fontsize=_SIZE_LABEL)
    ax.tick_params(labelsize=_SIZE_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title is None and created:
        title = rf"AC Stark coefficient $\Delta K_{{{b}{a}}} = K_{b} - K_{a}$ of the {a}$\to${b} transition"
    if title:
        ax.set_title(title, loc="left", fontsize=_SIZE_LABEL)
    if created:
        ax.figure.tight_layout()
    return ax


# --------------------------------------------------------------------------
# Rates
# --------------------------------------------------------------------------

# One colour per number p of drive photons (colour-blind-safe palette); p = 0,
# the Purcell decay, in grey.
_PHOTON_COLORS = {0: "0.45", 1: "#0072B2", 2: "#009E73", 3: "#CC79A7",
                  -1: "#E69F00", -2: "#D55E00", -3: "#8C564B"}
_FINAL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#8C564B", "0.45"]
_TOTAL_COLOR = "0.25"       # bars of total rates (the total line of a sweep is black)
_SHADE_STRONG = "#EE3B26"  # perturbation parameter above the threshold
_SHADE_UNDEFINED = "0.5"   # no drive strength reproduces the held AC Stark shift


def _photon_label(p):
    return "$p=0$ (Purcell)" if p == 0 else rf"$p={p:+d}$"


def plot_rate_table(table, by_photons=False, ax=None, figsize=(7.2, 3.0), title=None):
    """Bar chart of the rates into each final level. See ``RateTable.plot``."""
    import matplotlib.pyplot as plt

    rate = table.rate
    known = np.isfinite(rate) & (rate > 0)
    if not np.any(known):
        raise ValueError("The table has no process with a positive, known rate to plot.")
    largest = float(rate[known].max())
    shown = known & (rate >= 1e-12 * largest)  # drop rates that only cancellation leaves
    finals = np.unique(table.final[shown])
    totals = np.array([rate[shown & (table.final == f)].sum() for f in finals])
    width = 0.6

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    if by_photons:
        # Side by side, one bar per p, in a group per final level. (Stacking the
        # contributions would mislead on the logarithmic scale.)
        photon_values = np.unique(table.photons[shown])
        position = {int(f): k for k, f in enumerate(finals)}
        group_width = 0.8 / photon_values.size
        for group, p in enumerate(photon_values):
            select = shown & (table.photons == p)
            offset = (group - (photon_values.size - 1) / 2) * group_width
            x = [position[int(f)] + offset for f in table.final[select]]
            ax.bar(x, rate[select], width=0.92 * group_width, color=_PHOTON_COLORS.get(int(p), "0.6"),
                   label=_photon_label(int(p)))
        ax.legend(title="drive photons", loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                  fontsize=_SIZE_NOTE, title_fontsize=_SIZE_NOTE)
        lowest, highest = float(rate[shown].min()), largest
    else:
        ax.bar(np.arange(finals.size), totals, width=width, color=_TOTAL_COLOR)
        lowest, highest = float(totals.min()), float(totals.max())

    ax.set_yscale("log")
    ax.set_ylim(lowest / 3, highest * 3)
    ax.set_xticks(range(finals.size), [rf"$|{f}\rangle$" for f in finals])
    ax.set_xlabel("Final level", fontsize=_SIZE_LABEL)
    ax.set_ylabel(r"Rate $\Gamma$ (s$^{-1}$)", fontsize=_SIZE_LABEL)
    ax.tick_params(labelsize=_SIZE_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title is None and created:
        title = (rf"Rates out of $|{table.initial}\rangle$: $f_d$ = {_format_frequency(table.drive.frequency)}, "
                 rf"$\Lambda/2\pi$ = {_format_frequency(table.drive.strength)}, "
                 rf"total {table.total:.3g} s$^{{-1}}$")
    if title:
        ax.set_title(title, loc="left", fontsize=_SIZE_LABEL)
    if created:
        ax.figure.tight_layout()
    return ax


def plot_sweep(sweep, by="total", top=5, ax=None, figsize=(7.2, 3.0), title=None, purcell=False):
    """Rates against the drive frequency. See ``FrequencySweep.plot``."""
    import matplotlib.pyplot as plt

    from .drive import PERTURBATION_WARNING_THRESHOLD

    if by not in ("photons", "final", "total"):
        raise ValueError(f'by must be "photons", "final" or "total"; got {by!r}.')
    frequencies = sweep.frequencies
    # The Purcell decay (p = 0) does not depend on the drive; leave it out unless asked for.
    keep = np.ones(sweep.photons.shape, dtype=bool) if purcell else sweep.photons != 0
    rates = sweep.rates[:, :, keep]
    curves = []  # (values, label, color)
    if by == "photons":
        for k, p in enumerate(sweep.photons[keep]):
            values = sweep._masked(np.nansum(rates[:, :, k], axis=1))
            if np.nanmax(values, initial=0.0) > 0:
                curves.append((values, _photon_label(int(p)), _PHOTON_COLORS.get(int(p), "0.6")))
    elif by == "final":
        data = {int(f): sweep._masked(np.nansum(rates[:, j, :], axis=1)) for j, f in enumerate(sweep.finals)}
        peaks = {f: np.nanmax(values, initial=0.0) for f, values in data.items()}
        ranked = [f for f in sorted(peaks, key=peaks.get, reverse=True) if peaks[f] > 0][: int(top)]
        for f in sorted(ranked):  # colour fixed by the level, so it is the same in every plot
            curves.append((data[f], rf"to $|{f}\rangle$", _FINAL_COLORS[f % len(_FINAL_COLORS)]))
    total = sweep._masked(np.nansum(rates, axis=(1, 2)))

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    for values, label, color in curves:
        ax.plot(frequencies, values, color=color, linewidth=1.0, label=label)
    ax.plot(frequencies, total, color="black", linewidth=1.6,
            label="total" if purcell else "total without Purcell decay")

    # Shaded regions: drive too strong for leading order; held AC Stark shift not reproducible.
    parameter = sweep.perturbation_parameter
    _shade(ax, frequencies, np.isfinite(parameter) & (parameter > PERTURBATION_WARNING_THRESHOLD),
           _SHADE_STRONG, 0.12, f"perturbation parameter > {PERTURBATION_WARNING_THRESHOLD}")
    if sweep.hold == "stark_shift":
        _shade(ax, frequencies, ~np.isfinite(sweep.strength_squared), _SHADE_UNDEFINED, 0.25,
               "held AC Stark shift not reproducible")
    ax.axvline(sweep.drive.frequency, color="0.3", linestyle=":", linewidth=0.9, label="reference drive")

    # Vertical range: from the smallest rate shown up to a few decades above the
    # typical total, so that the divergent spikes at multiphoton resonances run off
    # the top instead of compressing everything else.
    values = np.concatenate([total] + [c[0] for c in curves])
    positive = values[np.isfinite(values) & (values > 0)]
    total_positive = total[np.isfinite(total) & (total > 0)]
    ax.set_yscale("log")
    if positive.size:
        top_value = positive.max()
        if total_positive.size:
            top_value = min(top_value, 1e3 * np.percentile(total_positive, 99))
        ax.set_ylim(max(positive.min(), 1e-12 * top_value) / 3, top_value * 3)
    ax.set_xlim(frequencies[0], frequencies[-1])
    ax.set_xlabel("Drive frequency $f_d$ (GHz)", fontsize=_SIZE_LABEL)
    ax.set_ylabel(r"Rate (s$^{-1}$)", fontsize=_SIZE_LABEL)
    ax.tick_params(labelsize=_SIZE_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=_SIZE_NOTE)
    if title is None and created:
        a, b = sweep.transition
        held = (rf"AC Stark shift of {a}$\to${b} held at {1e3 * sweep.stark_shift:.3g} MHz"
                if sweep.hold == "stark_shift"
                else rf"$\Lambda/2\pi$ held at {_format_frequency(sweep.drive.strength)}")
        title = rf"Rates out of $|{sweep.initial}\rangle$; {held}"
    if title:
        ax.set_title(title, loc="left", fontsize=_SIZE_LABEL)
    if created:
        ax.figure.tight_layout()
    return ax


def _shade(ax, x, mask, color, alpha, label):
    """Shade the runs of consecutive points where ``mask`` is True."""
    if not np.any(mask):
        return
    edges = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])  # cell boundaries
    change = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, stops = np.nonzero(change == 1)[0], np.nonzero(change == -1)[0]
    for k, (start, stop) in enumerate(zip(starts, stops)):
        ax.axvspan(edges[start], edges[stop], color=color, alpha=alpha, linewidth=0,
                   label=label if k == 0 else None)


def _format_frequency(value_ghz):
    """Format a frequency given in GHz with a suitable unit."""
    value_ghz = float(value_ghz)
    if abs(value_ghz) >= 1:
        return f"{value_ghz:.4g} GHz"
    if abs(value_ghz) >= 1e-3:
        return f"{1e3 * value_ghz:.3g} MHz"
    return f"{1e6 * value_ghz:.3g} kHz"
