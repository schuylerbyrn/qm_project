"""Conversions between reduced units and physical units.

The simulation runs with ``hbar = t = 1``: energies in units of the
coupling ``t`` and times in units of ``hbar / t``. This module converts
results afterwards, and converts literature barrier heights (usually
quoted in kcal/mol) into the reduced height ``delta / t``.
"""

import numbers

import numpy as np

HBAR_MEV_PS = 0.6582119569509067
"""Reduced Planck constant in meV*ps.

CODATA 2018 exact value ``hbar = 6.582119569...e-16 eV*s`` (the defining
SI constants fix it exactly), rescaled to meV and ps. Matches the
``hbar ~ 0.658 meV*ps`` quoted in the project README.
"""

MEV_PER_KCAL_PER_MOL = 43.36410424180093
"""Energy of 1 kcal/mol per molecule, in meV.

From the thermochemical calorie ``1 kcal = 4184 J`` exactly, divided by
the Avogadro constant ``6.02214076e23 /mol`` and the elementary charge
``1.602176634e-19 C``, all exact SI defining values.
"""


def time_unit_ps(coupling_mev: float) -> float:
    """Convert the reduced time unit ``hbar / t`` into picoseconds.

    One unit of reduced time equals ``hbar / t`` in physical units, so a
    reduced time ``tau`` corresponds to ``tau * time_unit_ps(t)``
    picoseconds.

    Parameters
    ----------
    coupling_mev : float
        The hopping integral ``t`` in meV. Must be an instance of
        ``numbers.Real``, finite and strictly positive.

    Returns
    -------
    float
        The duration of one reduced time unit, in ps, equal to
        ``HBAR_MEV_PS / coupling_mev``. Always positive.

    Raises
    ------
    ValueError
        If ``coupling_mev`` is zero, negative, or not finite.
    TypeError
        If ``coupling_mev`` is not an instance of ``numbers.Real``.

    Notes
    -----
    Invariants: the result is inversely proportional to the coupling, so
    ``time_unit_ps(2 * t) == time_unit_ps(t) / 2`` to round-off, and
    ``time_unit_ps(HBAR_MEV_PS) == 1.0``. A coupling of 1 meV gives about
    ``0.658`` ps; a coupling of 10 meV gives about ``65.8`` fs.
    """
    return HBAR_MEV_PS / _positive_real(coupling_mev, "coupling_mev")


def kcal_per_mol_to_mev(energy: np.ndarray | float) -> np.ndarray | float:
    """Convert an energy from kcal/mol to meV.

    Parameters
    ----------
    energy : numpy.ndarray or float
        Energy in kcal/mol, any shape, any sign, real. Any dtype NumPy can
        convert to ``float64`` is accepted, including integer arrays.

    Returns
    -------
    numpy.ndarray or float
        The same energy in meV, equal to ``energy * MEV_PER_KCAL_PER_MOL``
        elementwise. A scalar input returns a ``numpy.float64`` scalar
        (``shape == ()``); an array input returns a ``float64`` array of
        the same shape.

    Raises
    ------
    ValueError
        If ``energy`` contains ``nan`` or ``inf``, or holds entries NumPy
        cannot parse as numbers, such as the string ``"a"`` (NumPy parses
        strings, so a numeric string such as ``"1.5"`` is accepted as its
        value). This matches ``sim.hamiltonian.chain_hamiltonian``.
    TypeError
        If ``energy`` is complex, or holds an object NumPy refuses to
        convert to ``float`` at all.

    Notes
    -----
    Invariants: the map is exactly linear, so ``f(0) == 0.0`` and
    ``f(a + b) == f(a) + f(b)`` to round-off; it is monotonically
    increasing; and ``f(1.0) == MEV_PER_KCAL_PER_MOL``. Dividing the
    result by ``MEV_PER_KCAL_PER_MOL`` recovers the input to round-off.
    For orientation, the 6-30 kcal/mol literature range for the aquaporin
    barrier is about 260-1300 meV.
    """
    return _finite_real_array(energy, "energy") * MEV_PER_KCAL_PER_MOL


def reduced_barrier_height(
    energy_kcal_per_mol: float, coupling_mev: float
) -> float:
    """Express a literature barrier height as the reduced height ``delta / t``.

    This is the sweep parameter of the barrier experiment: the peak site
    energy in units of the coupling, obtained by converting the barrier to
    meV and dividing by ``t``.

    Parameters
    ----------
    energy_kcal_per_mol : float
        Barrier height in kcal/mol. Must be an instance of
        ``numbers.Real`` and finite; any sign is allowed, though physical
        barriers are positive.
    coupling_mev : float
        The hopping integral ``t`` in meV; must be finite and strictly
        positive.

    Returns
    -------
    float
        The dimensionless ratio
        ``kcal_per_mol_to_mev(energy_kcal_per_mol) / coupling_mev``,
        suitable as the ``delta`` multiplying
        ``sim.barrier.dipole_barrier_profile``. A Python ``float``.

    Raises
    ------
    ValueError
        If either argument is not finite, or if ``coupling_mev <= 0``.
    TypeError
        If either argument is not an instance of ``numbers.Real``.

    Notes
    -----
    Invariants: the result is linear in the barrier and inversely
    proportional to the coupling, so doubling the barrier doubles it and
    doubling the coupling halves it; ``reduced_barrier_height(0, t)`` is
    ``0.0``; and the result equals
    ``float(kcal_per_mol_to_mev(e)) / t`` to round-off. Scalars only --
    sweep by calling it in a comprehension, or scale a reduced height
    directly.
    """
    coupling = _positive_real(coupling_mev, "coupling_mev")
    if not isinstance(energy_kcal_per_mol, numbers.Real):
        raise TypeError("energy_kcal_per_mol must be an instance of numbers.Real")
    energy = float(energy_kcal_per_mol)
    if not np.isfinite(energy):
        raise ValueError(f"energy_kcal_per_mol must be finite, got {energy}")
    return energy * MEV_PER_KCAL_PER_MOL / coupling


def _positive_real(value: float, name: str) -> float:
    """Return value as a float, raising unless it is finite and positive."""
    if not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be an instance of numbers.Real")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value}")
    return number


def _finite_real_array(values: np.ndarray | float, name: str) -> np.ndarray:
    """Return values as a finite real float array (0-d for a scalar)."""
    if np.iscomplexobj(np.asarray(values)):
        raise TypeError(f"{name} must be real, got complex")
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array
