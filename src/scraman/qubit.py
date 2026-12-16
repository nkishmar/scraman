"""Wrapper that turns a qubit into the two arrays the rate calculations need.

A ``QubitSpectrum`` holds

* the eigenenergies E_m / h of the qubit, in GHz, shifted so that E_0 = 0, and
* the matrix <m|O|n> of the operator O through which the qubit couples to the
  drive and to the environment, in the same eigenbasis. By default O is the
  Cooper-pair number N, which is scqubits' ``n_operator``.

It describes the bare qubit only. Coupling strengths do not appear here: they
enter through the environment (the spectral density) and through the drive
(the AC-Stark-shift calibration).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .units import factor_to_ghz

# Relative tolerance for the check that the coupling matrix is Hermitian.
_HERMITICITY_TOL = 1e-8


# frozen=True: the fields cannot be reassigned after creation.
# eq=False:    comparing two spectra with == is not meaningful for arrays.
# repr=False:  a short custom __repr__ is defined below instead of printing arrays.
@dataclass(frozen=True, eq=False, repr=False)
class QubitSpectrum:
    """Eigenenergies and coupling-operator matrix elements of a qubit.

    Create it with ``QubitSpectrum.from_scqubits(...)`` or
    ``QubitSpectrum.from_arrays(...)``.

    Attributes
    ----------
    energies : numpy.ndarray, shape (d,)
        Eigenenergies E_m / h in GHz, in ascending order, with energies[0] = 0.
    coupling : numpy.ndarray, shape (d, d), complex
        Matrix elements of the coupling operator in the same eigenbasis:
        ``coupling[m, n]`` is <m|O|n>. Dimensionless.
    label : str
        Free-text description of where the spectrum came from.

    Both arrays are read-only copies of the input.
    """

    energies: np.ndarray
    coupling: np.ndarray
    label: str = ""

    def __post_init__(self):
        # Work on copies, so later changes to the caller's arrays cannot leak in.
        energies = np.array(self.energies, dtype=float)
        coupling = np.array(self.coupling, dtype=complex)

        # --- Validation -----------------------------------------------------
        if energies.ndim != 1 or energies.size < 2:
            raise ValueError(
                "energies must be a one-dimensional array with at least two levels."
            )
        num_levels = energies.size
        if coupling.shape != (num_levels, num_levels):
            raise ValueError(
                f"coupling must have shape ({num_levels}, {num_levels}) to match "
                f"energies, but it has shape {coupling.shape}."
            )
        if not (np.all(np.isfinite(energies)) and np.all(np.isfinite(coupling))):
            raise ValueError("energies and coupling must contain only finite numbers.")
        if np.any(np.diff(energies) < 0):
            raise ValueError("energies must be sorted in ascending order.")
        deviation = np.max(np.abs(coupling - coupling.conj().T))
        scale = max(1.0, np.max(np.abs(coupling)))
        if deviation > _HERMITICITY_TOL * scale:
            raise ValueError(
                f"coupling must be Hermitian, but max |O - O^dagger| = {deviation:.3e}."
            )

        # --- Normalization: measure energies from the ground state -----------
        energies = energies - energies[0]

        # Make the stored arrays read-only and store them on the frozen instance.
        energies.setflags(write=False)
        coupling.setflags(write=False)
        object.__setattr__(self, "energies", energies)
        object.__setattr__(self, "coupling", coupling)

    @property
    def num_levels(self) -> int:
        """Number of eigenstates kept, d."""
        return self.energies.size

    def __repr__(self) -> str:
        return (
            f"QubitSpectrum(label={self.label!r}, num_levels={self.num_levels}, "
            f"E1-E0={self.energies[1]:.6g} GHz)"
        )

    def plot(self, levels: int = 3, qubit=None, axes=None):
        """Plot the lowest levels and the matrix elements of the coupling operator.

        Left panel: the levels |m>, labelled with (E_m - E_0)/h. If ``qubit`` is
        given, also its potential U(phi) as a function of the phase phi, with each level
        drawn where it lies above the potential. Right panel: |<m|O|n>| for the levels shown.

        Parameters
        ----------
        levels : int, default 3
            Number of levels to show, |0> ... |levels - 1>.
        qubit : scqubits qubit object, optional
            The qubit this spectrum was built from, to draw its potential. It must
            have a ``potential(phi)`` method of one phase variable (for example
            Transmon or Fluxonium), and its energies must match the spectrum.
        axes : pair of matplotlib Axes, optional
            Axes to draw on. By default a new figure with two panels is made.

        Returns
        -------
        tuple of two matplotlib.axes.Axes
        """
        from .plotting import plot_spectrum  # matplotlib is imported only here

        return plot_spectrum(self, levels=levels, qubit=qubit, axes=axes)

    @classmethod
    def from_scqubits(
        cls, qubit, num_levels: int = 50, operator: str = "n_operator"
    ) -> QubitSpectrum:
        """Build a spectrum from a scqubits qubit object.

        Parameters
        ----------
        qubit : scqubits qubit object
            For example ``scqubits.Transmon(...)`` or ``scqubits.Fluxonium(...)``.
            Its parameters are interpreted in the scqubits units that are active
            when this method is called (``scqubits.get_units()``).
        num_levels : int, default 50
            Number of eigenstates d to keep. It sets how many intermediate states
            the perturbative sums run over. It cannot exceed the dimension of the
            qubit's own basis, ``qubit.hilbertdim()``.
        operator : str, default "n_operator"
            Name of the qubit's operator method through which it couples, for
            example "n_operator" (charge coupling) or "phi_operator".

        Returns
        -------
        QubitSpectrum
        """
        # Imported here so that the rest of the package works without scqubits.
        import scqubits as scq

        num_levels = int(num_levels)
        if num_levels < 2:
            raise ValueError("num_levels must be at least 2.")
        hilbert_dim = qubit.hilbertdim()
        if num_levels > hilbert_dim:
            raise ValueError(
                f"num_levels={num_levels} exceeds the dimension {hilbert_dim} of the "
                f"qubit's basis. Lower num_levels, or enlarge the qubit's basis "
                f"(for example 'cutoff' for a fluxonium, 'ncut' for a transmon)."
            )
        if not callable(getattr(qubit, operator, None)):
            raise ValueError(
                f"{type(qubit).__name__} has no operator method {operator!r}."
            )

        # Diagonalize. The columns of evecs are the eigenvectors in the qubit's
        # own (native) basis.
        evals, evecs = qubit.eigensys(evals_count=num_levels)

        # Operator in the native basis, then transformed to the eigenbasis:
        # <m|O|n> = (evecs^dagger . O_native . evecs)[m, n].
        # This is the same formula scqubits uses in matrixelement_table. We do not
        # pass energy_esys=(evals, evecs) to the operator method, because in
        # scqubits 5.0 that route truncates the result to the qubit's
        # truncated_dim (6 by default) regardless of how many eigenvectors are given.
        native = getattr(qubit, operator)()
        if hasattr(native, "toarray"):  # some operators come back as sparse matrices
            native = native.toarray()
        matrix = evecs.conj().T @ native @ evecs

        # Convert from the active scqubits units to GHz.
        to_ghz = factor_to_ghz(scq.get_units())
        label = f"{type(qubit).__name__}, operator={operator}"
        return cls(energies=np.asarray(evals) * to_ghz, coupling=matrix, label=label)

    @classmethod
    def from_arrays(
        cls, energies, coupling, units: str = "GHz", label: str = ""
    ) -> QubitSpectrum:
        """Build a spectrum from arrays given by hand.

        Parameters
        ----------
        energies : array_like, shape (d,)
            Eigenenergies E_m / h in ``units``, in ascending order.
        coupling : array_like, shape (d, d)
            Hermitian matrix <m|O|n> in the same eigenbasis (dimensionless).
        units : str, default "GHz"
            Unit of ``energies``: "GHz", "MHz", "kHz" or "Hz".
        label : str, optional
            Free-text description.

        Returns
        -------
        QubitSpectrum
        """
        to_ghz = factor_to_ghz(units)
        return cls(
            energies=np.asarray(energies, dtype=float) * to_ghz,
            coupling=coupling,
            label=label,
        )
