"""Exact eigenbasis propagation of a state on the water wire.

The time evolution is computed in closed form from the eigendecomposition
of the Hamiltonian, not by time stepping, so any requested time is reached
with the same accuracy. Reduced units throughout (``hbar = t = 1``): the
Hamiltonian is in units of the coupling ``t`` and times in units of
``hbar / t``.
"""

import numbers

import numpy as np

SYMMETRY_TOLERANCE = 1e-10
NORM_TOLERANCE = 1e-10


def localized_state(n_sites: int, site: int) -> np.ndarray:
    """Build the site-basis state with the excess proton on one site.

    This is the ket ``|site>``: amplitude one on the given site and zero
    everywhere else. The README's initial condition is the proton entering
    at one end, ``localized_state(N, 0)``.

    Parameters
    ----------
    n_sites : int
        Number of sites ``N`` in the wire; must satisfy ``N >= 1``. Python
        ``int``, NumPy integer scalars, and ``bool`` are accepted (any
        instance of ``numbers.Integral``); other types are rejected.
    site : int
        0-indexed site carrying the proton; must satisfy
        ``0 <= site <= N - 1``. Negative values are rejected rather than
        wrapped around as Python indices. Same accepted types as
        ``n_sites``.

    Returns
    -------
    numpy.ndarray
        State vector, shape ``(N,)``, dtype ``complex128``, dimensionless.
        ``result[site] == 1.0 + 0.0j`` and every other entry is exactly
        ``0.0 + 0.0j``.

    Raises
    ------
    ValueError
        If ``n_sites < 1``, or if ``site`` is outside ``[0, n_sites - 1]``.
    TypeError
        If ``n_sites`` or ``site`` is not an instance of
        ``numbers.Integral`` (for example a whole-valued ``float``).

    Notes
    -----
    Invariants: the result has unit norm, and ``site_populations`` of it is
    one on ``site`` and zero elsewhere. The ``N`` states for
    ``site = 0, ..., N - 1`` form the orthonormal site basis.
    """
    length = _validated_count(n_sites, "n_sites", minimum=1)
    index = _validated_count(site, "site", minimum=0)
    if index >= length:
        raise ValueError(f"site must be at most n_sites - 1, got {site}")
    state = np.zeros(length, dtype=complex)
    state[index] = 1.0
    return state


def propagate(
    hamiltonian: np.ndarray, initial_state: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """Evolve a state under a time-independent Hamiltonian, exactly.

    With ``H = V diag(E) V^T`` from a Hermitian eigensolver, the state at
    time ``t`` is

    ``psi(t) = V exp(-i E t) V^T psi_0``.

    The phase convention is ``exp(-i E t)`` with ``hbar = 1``: an
    eigenstate of energy ``E`` acquires the factor ``exp(-i E t)``, so for
    positive ``E`` and positive ``t`` its phase rotates clockwise in the
    complex plane. The formula fixes the global phase completely; no
    arbitrary phase is introduced.

    Parameters
    ----------
    hamiltonian : numpy.ndarray
        Real symmetric matrix, shape ``(N, N)``, in units of ``t``, with
        ``N >= 1``. Any real dtype convertible to ``float64`` is accepted,
        including integer arrays. Symmetry is checked, because the eigensolver reads only
        one triangle: the matrix is rejected unless
        ``max |H - H.T| <= 1e-10``. It need not be tridiagonal.
    initial_state : numpy.ndarray
        State vector at ``t = 0``, shape ``(N,)``, dimensionless. Any
        dtype NumPy can convert to ``complex128`` is accepted, including
        integer arrays such as ``numpy.array([1, 0, 0])``, float arrays,
        and complex arrays; the conversion happens before any arithmetic,
        so integer input gives the same result as its float equivalent. It
        must already be normalized: the call is rejected
        unless ``|sum_j |psi_j|^2 - 1| <= 1e-10``. The state is never
        renormalized silently.
    times : numpy.ndarray
        Times at which to evaluate the state, shape ``(M,)``, real, in
        units of ``hbar / t``, with ``M >= 1``. Any real dtype NumPy can
        convert to ``float64`` is accepted, including integer arrays such
        as ``numpy.arange(100)``, which are converted before any
        arithmetic and so suffer no integer-division or dtype-propagation
        surprise. Any sign is allowed, and
        the values need be neither sorted nor uniformly spaced. Repeated
        values give identical rows.

    Returns
    -------
    numpy.ndarray
        Evolved states, shape ``(M, N)``, dtype ``complex128``,
        dimensionless. Row ``k`` is ``psi(times[k])`` and column ``j`` is
        the amplitude on 0-indexed site ``j``, matching the row and column
        ordering of ``hamiltonian``.

    Raises
    ------
    ValueError
        If ``hamiltonian`` is not two-dimensional or not square; if it is
        not symmetric to ``1e-10``; if ``initial_state`` is not
        one-dimensional or its length differs from ``N``; if its norm
        differs from one by more than ``1e-10``; if ``times`` is not
        one-dimensional or is empty; or if any input contains ``nan`` or
        ``inf``.
    TypeError
        If ``hamiltonian`` or ``times`` is complex, or if any input holds
        entries NumPy cannot convert to the required dtype.

    Notes
    -----
    Invariants:

    - Norm conservation: every row has norm one to about ``1e-12``, at
      arbitrary times and for any valid Hamiltonian.
    - ``propagate(H, psi_0, np.array([0.0]))`` reproduces ``psi_0`` itself,
      not merely up to a phase, to floating-point round-off (a few times
      ``1e-16`` per component for the matrices used here).
    - Time reversal: for real ``H`` and real ``psi_0``,
      ``psi(-t) == conj(psi(t))`` to round-off.
    - Linearity: propagating ``a psi + b phi`` gives
      ``a psi(t) + b phi(t)``, for normalized inputs.
    - Group property: evolving to ``t1`` and then propagating that state by
      ``t2`` gives ``psi(t1 + t2)``.
    - An eigenstate of ``H`` with energy ``E`` stays put up to its phase:
      ``psi(t) == exp(-i E t) psi_0``, so its site populations are
      constant.
    - Closed form for the ``N = 2`` uniform chain, ``H = [[0, -1],
      [-1, 0]]`` and ``psi_0 = |0> = (1, 0)``: exactly
      ``psi(t) = (cos t, i sin t)``, the Rabi oscillation with populations
      ``(cos^2 t, sin^2 t)`` and period ``pi``. Note the sign: the
      amplitude on site 1 is ``+i sin t``, positive imaginary for small
      positive ``t``.
    """
    matrix = _validated_hamiltonian(hamiltonian)
    state = _validated_initial_state(initial_state, matrix.shape[0])
    sample_times = _validated_times(times)
    energies, eigenvectors = np.linalg.eigh(matrix)
    coefficients = eigenvectors.T @ state
    phases = np.exp(-1j * np.outer(sample_times, energies))
    return (phases * coefficients) @ eigenvectors.T


def site_populations(states: np.ndarray) -> np.ndarray:
    """Site occupation probabilities ``P_j = |psi_j|^2`` of a state.

    Parameters
    ----------
    states : numpy.ndarray
        A single state of shape ``(N,)`` or a stack of states of shape
        ``(M, N)``, real or complex, dimensionless, as returned by
        :func:`propagate`. Entries must be finite.

    Returns
    -------
    numpy.ndarray
        Populations, same shape as ``states``, dtype ``float64``,
        dimensionless and non-negative. For a ``(M, N)`` input, entry
        ``[k, j]`` is the population of site ``j`` at the ``k``-th time.

    Raises
    ------
    ValueError
        If ``states`` is not one- or two-dimensional, has a zero-length
        axis, or contains ``nan`` or ``inf``.

    Notes
    -----
    Invariants: populations are real and non-negative; for normalized
    states each row sums to one to about ``1e-12``; the result is invariant
    under a global phase, ``site_populations(exp(i a) psi) ==
    site_populations(psi)``; and it depends only on magnitudes, so
    ``site_populations(conj(psi)) == site_populations(psi)``.
    """
    amplitudes = np.asarray(states, dtype=complex)
    if amplitudes.ndim not in (1, 2):
        raise ValueError(f"states must be 1-D or 2-D, got shape {amplitudes.shape}")
    if amplitudes.size == 0:
        raise ValueError("states must not be empty")
    if not np.all(np.isfinite(amplitudes)):
        raise ValueError("states must be finite")
    return np.abs(amplitudes) ** 2


def _validated_count(value: int, name: str, minimum: int) -> int:
    """Return ``value`` as an int, raising unless it is an integer >= minimum."""
    if not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def _validated_hamiltonian(hamiltonian: np.ndarray) -> np.ndarray:
    """Return the Hamiltonian as a finite real symmetric square float array."""
    if np.iscomplexobj(np.asarray(hamiltonian)):
        raise TypeError("hamiltonian must be real, got complex entries")
    matrix = np.asarray(hamiltonian, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0:
        raise ValueError(f"hamiltonian must be square 2-D, got shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("hamiltonian must be finite")
    if np.max(np.abs(matrix - matrix.T)) > SYMMETRY_TOLERANCE:
        raise ValueError(f"hamiltonian must be symmetric to {SYMMETRY_TOLERANCE}")
    return matrix


def _validated_initial_state(initial_state: np.ndarray, n_sites: int) -> np.ndarray:
    """Return the initial state as a finite normalized complex vector of length n_sites."""
    state = np.asarray(initial_state, dtype=complex)
    if state.shape != (n_sites,):
        raise ValueError(f"initial_state must have shape ({n_sites},), got {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError("initial_state must be finite")
    if abs(np.vdot(state, state).real - 1.0) > NORM_TOLERANCE:
        raise ValueError(f"initial_state must be normalized to {NORM_TOLERANCE}")
    return state


def _validated_times(times: np.ndarray) -> np.ndarray:
    """Return the requested times as a finite real 1-D float array."""
    if np.iscomplexobj(np.asarray(times)):
        raise TypeError("times must be real, got complex entries")
    sample_times = np.asarray(times, dtype=float)
    if sample_times.ndim != 1 or sample_times.size == 0:
        raise ValueError(f"times must be a non-empty 1-D array, got shape {sample_times.shape}")
    if not np.all(np.isfinite(sample_times)):
        raise ValueError("times must be finite")
    return sample_times
