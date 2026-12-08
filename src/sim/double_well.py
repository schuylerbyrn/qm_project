"""Quartic double well for the O-H-O proton, solved by finite differences.

This fixes the chain coupling ``t`` of the Hueckel model: a proton shared
between two oxygens sees a symmetric double well, its two lowest levels
form a tunnelling doublet, and ``t = (E_1 - E_0) / 2`` by the two-level
correspondence.

Units here are physical, not reduced: lengths in Angstrom and energies in
meV. Every literature-dependent quantity (``R_OO``, ``r_OH``, the barrier
height) is an argument, so no literature value is baked into this module.
"""

import numbers

import numpy as np
from scipy.linalg import eigh_tridiagonal

HBAR2_OVER_2M_PROTON = 2.08
"""``hbar^2 / (2 m_p)`` for the proton, in meV*Angstrom^2.

The value quoted in the project README. It sets the kinetic scale of the
finite-difference Hamiltonian and is exposed as the ``hbar2_over_2m``
argument so a different mass (a deuteron, say) can be substituted.
"""


def well_half_separation(r_oo: float, r_oh: float) -> float:
    """Half the distance between the two minima of the proton double well.

    With the oxygens fixed at separation ``R_OO`` and each O-H bond of
    length ``r_OH``, the two equivalent proton positions sit at
    ``+/- x0`` about the midpoint, where

    ``x0 = (R_OO - 2 r_OH) / 2``.

    Parameters
    ----------
    r_oo : float
        Oxygen-oxygen distance in Angstrom. Must be an instance of
        ``numbers.Real``, finite and strictly positive.
    r_oh : float
        Covalent O-H bond length in Angstrom. Must be an instance of
        ``numbers.Real``, finite and strictly positive.

    Returns
    -------
    float
        The half separation ``x0`` in Angstrom, strictly positive.

    Raises
    ------
    ValueError
        If either argument is not finite or not positive, or if
        ``r_oo <= 2 * r_oh``, in which case ``x0 <= 0``: the two minima
        have merged and the double well has collapsed to a single well.
    TypeError
        If either argument is not an instance of ``numbers.Real``.

    Notes
    -----
    Invariants: ``x0`` grows linearly with ``r_oo`` at fixed ``r_oh``
    (slope ``1/2``) and shrinks linearly with ``r_oh`` (slope ``-1``).
    For ``R_OO = 2.75`` and ``r_OH = 1.0`` Angstrom it is ``0.375``
    Angstrom.
    """
    separation = _positive_real(r_oo, "r_oo")
    bond = _positive_real(r_oh, "r_oh")
    half = (separation - 2.0 * bond) / 2.0
    if half <= 0.0:
        raise ValueError(
            f"r_oo must exceed 2 * r_oh for a double well, got {r_oo} and {r_oh}"
        )
    return half


def quartic_double_well(
    x: np.ndarray, barrier_height: float, half_separation: float
) -> np.ndarray:
    """Symmetric quartic double-well potential along the O-O axis.

    ``V(x) = V_b [ (x / x0)^2 - 1 ]^2``

    with the origin at the midpoint between the oxygens.

    Parameters
    ----------
    x : numpy.ndarray
        Proton displacement from the O-O midpoint, in Angstrom, any shape
        and any real dtype (integer arrays accepted).
    barrier_height : float
        ``V_b``, the height of the central maximum above the minima, in
        meV. Must be real, finite and non-negative; ``0`` gives the free
        (flat) limit used to check the particle-in-a-box behaviour.
    half_separation : float
        ``x0`` in Angstrom, typically from :func:`well_half_separation`.
        Must be real, finite and strictly positive.

    Returns
    -------
    numpy.ndarray
        The potential in meV, ``float64``, with the same shape as ``x``
        (0-dimensional for a scalar ``x``).

    Raises
    ------
    ValueError
        If ``x`` contains ``nan`` or ``inf``, if ``barrier_height`` is
        negative or not finite, or if ``half_separation`` is not finite
        or not positive.
    TypeError
        If any argument is complex, or the scalars are not instances of
        ``numbers.Real``.

    Notes
    -----
    Invariants: ``V`` is non-negative everywhere; even,
    ``V(-x) == V(x)``; exactly zero at the two minima,
    ``V(+/- x0) == 0``; equal to ``barrier_height`` at the central
    maximum, ``V(0) == V_b``; strictly increasing for ``x > x0`` and
    unbounded; and for ``V_b > 0`` it has exactly two minima (at
    ``+/- x0``) and one interior maximum (at ``0``). For
    ``barrier_height == 0`` it is identically zero.
    """
    positions = _finite_real_array(x, "x")
    height = _nonnegative_real(barrier_height, "barrier_height")
    half = _positive_real(half_separation, "half_separation")
    return height * ((positions / half) ** 2 - 1.0) ** 2


def double_well_spectrum(
    barrier_height: float,
    half_separation: float,
    domain_half_width: float,
    n_points: int,
    n_states: int = 4,
    hbar2_over_2m: float = HBAR2_OVER_2M_PROTON,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lowest eigenstates of the quartic double well by finite differences.

    The one-dimensional time-independent Schroedinger equation is
    discretized on ``n_points`` interior points of ``[-L, L]`` with
    Dirichlet walls at ``+/- L``, so the grid is
    ``x_i = -L + i dx`` for ``i = 1, ..., M`` with ``dx = 2L / (M + 1)``.
    The kinetic term uses the three-point second difference, making the
    matrix symmetric tridiagonal with diagonal
    ``2 kappa / dx^2 + V(x_i)`` and off-diagonal ``-kappa / dx^2``, where
    ``kappa = hbar2_over_2m``. The discretization error on the levels is
    ``O(dx^2)``.

    Parameters
    ----------
    barrier_height : float
        ``V_b`` in meV; real, finite, non-negative.
    half_separation : float
        ``x0`` in Angstrom; real, finite, strictly positive.
    domain_half_width : float
        ``L`` in Angstrom, the position of the Dirichlet walls; real,
        finite, strictly positive. It must comfortably exceed ``x0`` or
        the walls distort the doublet.
    n_points : int
        Number of interior grid points ``M``; an instance of
        ``numbers.Integral`` with ``M >= n_states`` (and ``M >= 1``).
    n_states : int, optional
        Number of lowest states to return; an instance of
        ``numbers.Integral`` with ``1 <= n_states <= M``. Default 4.
    hbar2_over_2m : float, optional
        ``kappa = hbar^2 / 2m`` in meV*Angstrom^2; real, finite, strictly
        positive. Default :data:`HBAR2_OVER_2M_PROTON`.

    Returns
    -------
    x : numpy.ndarray
        Interior grid points, shape ``(M,)``, Angstrom, strictly
        ascending, symmetric about zero and excluding the walls.
    energies : numpy.ndarray
        The ``n_states`` lowest eigenvalues, shape ``(n_states,)``, meV,
        in ascending order, measured on the same zero as
        :func:`quartic_double_well` (so the minima sit at ``V = 0``).
    wavefunctions : numpy.ndarray
        Shape ``(M, n_states)``, ``float64``. Column ``n`` is the
        eigenfunction of ``energies[n]`` sampled on ``x``, normalized so
        that ``numpy.sum(wavefunctions[:, n] ** 2) * dx == 1``, with the
        sign fixed by requiring the entry of largest magnitude to be
        positive.

    Raises
    ------
    ValueError
        If any float argument is not finite, if ``barrier_height`` is
        negative, if ``half_separation``, ``domain_half_width`` or
        ``hbar2_over_2m`` is not positive, or if ``n_points`` or
        ``n_states`` is out of range (``1 <= n_states <= n_points``).
    TypeError
        If the float arguments are not instances of ``numbers.Real``, or
        the integer arguments not instances of ``numbers.Integral``.

    Notes
    -----
    This routine uses ``scipy.linalg.eigh_tridiagonal`` with
    ``select='i'``, not ``numpy.linalg.eigh``. The finite-difference
    matrix is tridiagonal and has thousands of rows, and only the few
    lowest states are wanted, so the dense solver would be orders of
    magnitude slower for no gain in accuracy. This is the one place in
    the project where that deviation applies.

    Invariants, for a resolved double well (``V_b`` well above the
    doublet, ``L`` several times ``x0``):

    - Parity: the ground state is even and the first excited state odd
      about ``x = 0``, up to the sign convention. Concretely
      ``psi_0[::-1]`` equals ``psi_0`` and ``psi_1[::-1]`` equals
      ``-psi_1``, because the grid is symmetric. The agreement is
      limited by the near-degeneracy of the doublet, not by the grid:
      measured max absolute deviation about ``1e-10`` for the reference
      case below, so test with an absolute tolerance near ``1e-8``.
    - Localization: ``(psi_0 +/- psi_1) / sqrt(2)`` are localized in
      opposite wells; their position centroids ``sum x |psi|^2 dx`` are
      equal and opposite, and of magnitude somewhat below ``x0``
      (``0.3465`` against ``x0 = 0.375`` Angstrom for the reference
      case), since the states spread toward the barrier.
    - The doublet lies below the barrier top, ``E_0 < E_1 < V_b``, and
      is well separated from the next level,
      ``E_2 - E_1 >> E_1 - E_0``. Reference case, used for every number
      quoted here: ``V_b = 500`` meV, ``x0 = 0.375`` Angstrom,
      ``L = 2.0`` Angstrom, ``M = 4000``, proton mass. It gives
      ``E_0 = 163.164``, ``E_1 = 164.141``, ``E_2 = 428.729`` meV, so
      the ratio ``(E_2 - E_1) / (E_1 - E_0)`` is about ``271``.
    - Grid convergence of the splitting ``Delta = E_1 - E_0`` for that
      case, converged value ``0.97660`` meV: ``M = 1000`` gives
      ``0.976690``, ``M = 2000`` ``0.976619``, ``M = 4000``
      ``0.976601``, ``M = 8000`` ``0.976597``. The error falls by about
      ``4x`` per doubling of ``M``, as expected for ``O(dx^2)``. A
      tester can assert that ``Delta`` moves by less than ``0.05``
      percent between ``M = 1000`` and ``M = 4000``, and that the error
      ratio between successive doublings is ``4`` to within 20 percent.
    - Domain convergence: at fixed ``dx = 1e-3`` Angstrom, enlarging the
      domain from ``L = 1.5`` to ``2.0`` to ``3.0`` Angstrom changes
      ``Delta`` by less than ``1e-8`` meV (measured ``0.976601152`` then
      ``0.976601153`` twice), so ``L = 2.0`` Angstrom is already
      converged for ``x0 = 0.375`` Angstrom.
    - Free limit: for ``barrier_height = 0`` the problem is a particle
      in a box of width ``2L``, so ``energies[n]`` approaches
      ``(n + 1)^2 pi^2 kappa / (2 L)^2``. At ``L = 2.0`` Angstrom and
      ``M = 4000`` the four lowest levels match that formula to better
      than ``1e-6`` relative (measured ``5e-8`` to ``8e-7``, growing
      with ``n``), the finite-difference levels lying slightly below the
      exact ones.

    Numerical limit to respect: ``Delta`` is the difference of two
    nearly equal eigenvalues sitting on the kinetic scale
    ``2 kappa / dx^2``, so it is lost to round-off once it falls below
    roughly ``1e-16`` times that scale -- about ``4e-10`` meV for
    ``M = 4000`` and ``L = 2.0`` Angstrom, where the scale is
    ``4.2e6`` meV. Tall barriers push ``Delta`` down exponentially: at
    ``x0 = 0.375`` Angstrom and ``L = 2.0`` Angstrom it is ``9.8e-1``
    meV at ``V_b = 500``, ``7.0e-2`` at ``V_b = 1000``, ``5.4e-5`` at
    ``V_b = 3000``, ``3.2e-7`` at ``V_b = 5000`` (already varying by
    about 1.5 percent between ``M = 2000`` and ``M = 8000``, so only
    one or two digits are meaningful).

    Beyond that the returned splitting is pure numerical noise. Nothing
    in the rest of this paragraph is a contract: the figures are
    illustrations of the noise, not promised values, and none of them
    should be asserted on. The one contractual statement is the negative
    one -- in this regime the result is not reproducible and depends on
    the solver's internal path. By way of illustration, at
    ``V_b = 8000`` meV and ``M = 4000`` one run gave ``3.18e-9`` meV for
    ``n_states = 2``, ``1.83e-9`` for ``n_states = 3`` and ``0.0`` for
    ``n_states = 4``, purely because the eigensolver's bisection takes a
    different path for a different number of requested states; around
    ``V_b = 10000`` meV it tends to vanish for every ``n_states``. When
    it does collapse to zero,
    :func:`coupling_from_splitting` raises ``ValueError`` rather than
    returning zero, so the failure is loud. Treat ``V_b`` above roughly
    ``3000`` meV on this grid as unresolved. Refining the grid *raises*
    the round-off floor, so use the coarsest grid that is converged.
    """
    grid, step = _dirichlet_grid(domain_half_width, n_points)
    kinetic = _positive_real(hbar2_over_2m, "hbar2_over_2m") / step**2
    diagonal = 2.0 * kinetic + quartic_double_well(
        grid, barrier_height, half_separation
    )
    states = _validated_state_count(n_states, grid.size)
    energies, vectors = eigh_tridiagonal(
        diagonal,
        -kinetic * np.ones(grid.size - 1),
        select="i",
        select_range=(0, states - 1),
    )
    return grid, energies, _normalized_columns(vectors, step)


def coupling_from_splitting(energies: np.ndarray) -> float:
    """Hueckel coupling ``t`` from the tunnelling doublet.

    A symmetric double well whose lowest two states are split by
    ``Delta = E_1 - E_0`` is the two-level system of the chain model with
    off-diagonal ``-t``, whose eigenvalues are ``+/- t``. Hence

    ``t = (E_1 - E_0) / 2``.

    Parameters
    ----------
    energies : numpy.ndarray
        Ascending eigenvalues in meV, shape ``(n,)`` with ``n >= 2``, as
        returned by :func:`double_well_spectrum`. Only the first two
        entries are used. Must be real and finite.

    Returns
    -------
    float
        The coupling ``t`` in meV, a positive Python ``float``.

    Raises
    ------
    ValueError
        If ``energies`` is not one-dimensional, has fewer than two
        entries, contains ``nan`` or ``inf``, or has
        ``energies[1] <= energies[0]`` (not ascending, or a degenerate
        doublet that the grid has failed to resolve).
    TypeError
        If ``energies`` is complex.

    Notes
    -----
    Invariants: the result is exactly half the first gap and is
    unaffected by adding a constant to every level, since only the
    difference enters. Feeding it back into
    ``sim.hamiltonian.chain_hamiltonian([0, 0]) * t`` reproduces a
    two-level system with eigenvalues ``-t`` and ``+t``, i.e. the same
    splitting. Combined with ``sim.units.time_unit_ps``, a coupling of
    ``t`` meV sets the reduced time unit at ``0.658 / t`` ps.
    """
    levels = _finite_real_array(energies, "energies")
    if levels.ndim != 1 or levels.size < 2:
        raise ValueError(f"energies must be 1-D with 2 or more entries, got {levels.shape}")
    splitting = float(levels[1] - levels[0])
    if splitting <= 0.0:
        raise ValueError(f"energies must be ascending with a resolved gap, got {splitting}")
    return splitting / 2.0


def _dirichlet_grid(domain_half_width: float, n_points: int) -> tuple[np.ndarray, float]:
    """Return the interior grid of [-L, L] with Dirichlet walls, and its step."""
    half_width = _positive_real(domain_half_width, "domain_half_width")
    count = _validated_state_count(n_points, None, name="n_points")
    step = 2.0 * half_width / (count + 1)
    return -half_width + step * np.arange(1, count + 1), step


def _normalized_columns(vectors: np.ndarray, step: float) -> np.ndarray:
    """Normalize each column to unit integral and fix its sign to a positive peak."""
    normalized = vectors / np.sqrt(np.sum(vectors**2, axis=0) * step)
    peak_sign = np.sign(normalized[np.argmax(np.abs(normalized), axis=0), np.arange(normalized.shape[1])])
    return normalized * peak_sign


def _validated_state_count(value: int, maximum: int | None, name: str = "n_states") -> int:
    """Return value as an int in [1, maximum], raising otherwise."""
    if not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an instance of numbers.Integral")
    count = int(value)
    if count < 1 or (maximum is not None and count > maximum):
        raise ValueError(f"{name} must lie in [1, {maximum}], got {value}")
    return count


def _positive_real(value: float, name: str) -> float:
    """Return value as a float, raising unless it is finite and positive."""
    if not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be an instance of numbers.Real")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value}")
    return number


def _nonnegative_real(value: float, name: str) -> float:
    """Return value as a float, raising unless it is finite and non-negative."""
    if not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be an instance of numbers.Real")
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")
    return number


def _finite_real_array(values: np.ndarray, name: str) -> np.ndarray:
    """Return values as a finite real float array (0-d for a scalar)."""
    if np.iscomplexobj(np.asarray(values)):
        raise TypeError(f"{name} must be real, got complex")
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array
