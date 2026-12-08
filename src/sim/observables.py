"""Observables derived from the site populations of the water wire.

All times are in units of ``hbar / t`` and all energies in units of the
coupling ``t`` (reduced units, ``hbar = t = 1``). Populations are
dimensionless probabilities.
"""

import numbers

import numpy as np

from sim.barrier import barrier_center
from sim.propagate import _validated_hamiltonian, _validated_initial_state

DEGENERACY_TOLERANCE = 1e-12
UNIFORM_SPACING_RTOL = 1e-9


def far_side_probability(populations: np.ndarray) -> np.ndarray:
    """Total population on the far side of the chain centre.

    The far side is the set of sites strictly beyond the barrier centre
    ``c = barrier_center(N) = (N - 1) / 2``, i.e. 0-indexed sites ``j > c``
    (the same centre used to build the barrier profile). For even ``N``
    these are the upper ``N / 2`` sites; for ``N = 8``, sites 4 to 7.

    Parameters
    ----------
    populations : numpy.ndarray
        Site populations, shape ``(..., N)`` with ``N >= 2``, real,
        non-negative, dimensionless. The last axis runs over 0-indexed
        sites. A single snapshot ``(N,)``, a trajectory ``(M, N)`` as
        returned by ``site_populations``, and the ``(N,)`` infinite-time
        average are all accepted. Integer dtype is accepted.

    Returns
    -------
    numpy.ndarray
        Far-side probability, dtype ``float64``, dimensionless, with shape
        ``populations.shape[:-1]``. For a ``(N,)`` input the result is a
        0-dimensional array (``result.shape == ()``, usable with
        ``float()``); for an ``(M, N)`` input it has shape ``(M,)``.

    Raises
    ------
    ValueError
        If ``populations`` has fewer than one axis, if its last axis is
        shorter than 2, or if it contains ``nan`` or ``inf``.
    TypeError
        If ``populations`` is complex or holds entries NumPy cannot
        convert to ``float``.

    Notes
    -----
    Invariants:

    - For even ``N`` the near side (``j < c``) and the far side partition
      the chain, so the two sums add to the total population.
    - For odd ``N`` the central site ``j = c`` belongs to neither side, so
      the near and far sums do **not** add to one even for a normalized
      state. The missing part is exactly the central site's population.
    - The result is bounded by the total population along the last axis,
      hence by one for normalized states.
    - Applied to :func:`time_averaged_populations` for any mirror-
      symmetric chain (uniform or any barrier height ``delta``) with the
      proton started at site 0, this is exactly ``1 / 2`` for even ``N``
      and ``(1 - P_bar_centre) / 2`` for odd ``N``. See the Notes of
      :func:`time_averaged_populations`: the infinite-time average cannot
      resolve the barrier.
    """
    values = _validated_populations(populations)
    far_side = np.arange(values.shape[-1]) > barrier_center(values.shape[-1])
    return np.asarray(np.sum(values[..., far_side], axis=-1))


def first_peak_time(
    times: np.ndarray, population: np.ndarray, min_relative_height: float = 1e-6
) -> float:
    """Time of the first significant interior local maximum of a population trace.

    The first index ``k`` with ``1 <= k <= M - 2`` satisfying all three
    of

    - ``population[k] > population[k - 1]``,
    - ``population[k] > population[k + 1]``,
    - ``population[k] >= min_relative_height * max(population)``

    is located, then refined by fitting a parabola through those three
    samples:

    ``t_peak = times[k] + (dt / 2) * (p[k-1] - p[k+1]) /
    (p[k-1] - 2 p[k] + p[k+1])``.

    The refinement removes the grid bias, so the returned time converges
    to the true peak as ``O(dt^2)`` rather than ``O(dt)``.

    Parameters
    ----------
    times : numpy.ndarray
        Sample times, shape ``(M,)`` with ``M >= 3``, real, finite, in
        units of ``hbar / t``. Must be strictly increasing and uniformly
        spaced: every successive difference must match their mean to a
        relative tolerance of ``1e-9``. Integer dtype is accepted.
    population : numpy.ndarray
        Population trace sampled at ``times``, shape ``(M,)``, real,
        finite, dimensionless; typically one column of
        ``site_populations`` or a ``far_side_probability`` trace. It is
        expected to be non-negative, as a probability is.
    min_relative_height : float, optional
        Height threshold for a maximum to count, as a fraction of the
        largest value in ``population``. A candidate must reach at least
        ``min_relative_height * max(population)``, a non-strict
        inequality. Must be an instance of ``numbers.Real`` with
        ``0 <= min_relative_height <= 1``. Default ``1e-6``; passing
        ``0`` accepts any interior local maximum.

        This threshold exists because the far-site population of an
        ``N``-site chain starting at site 0 grows as ``t^(2(N-1))`` at
        short times -- ``t^14`` for ``N = 8`` -- which underflows the
        double-precision cancellation floor. The opening stretch of such
        a trace is then round-off noise at the ``1e-33`` level, and that
        noise has local maxima of its own. Without a height threshold
        the reported time depends on the grid, since a fine grid places
        enough samples in the noise to form a maximum there while a
        coarse one does not. A *relative* threshold is used so that it
        also works for the heavily suppressed traces at large barrier
        height, whose true peak may itself be only ``1e-9``: the noise
        floor is absolute, so it stays about 23 orders of magnitude
        below the peak even there.

    Returns
    -------
    float
        The refined peak time, a Python ``float`` in units of
        ``hbar / t``. It lies strictly inside
        ``(times[k - 1], times[k + 1])``, and within half a grid step of
        ``times[k]``.

    Raises
    ------
    ValueError
        If ``times`` or ``population`` is not one-dimensional, if their
        lengths differ, if ``M < 3``, if either contains ``nan`` or
        ``inf``, if ``times`` is not strictly increasing or not uniformly
        spaced, if ``min_relative_height`` is outside ``[0, 1]`` or not
        finite, or if the trace has no interior local maximum reaching
        the threshold. The last case raises with a message asking the
        caller to extend the time window or lower the threshold; it
        happens for a monotonic trace, and for a trace whose only
        maxima are below ``min_relative_height * max(population)``.
    TypeError
        If either array input is complex, or if
        ``min_relative_height`` is not an instance of ``numbers.Real``.

    Notes
    -----
    Endpoints are never reported: a maximum at ``times[0]`` or
    ``times[M - 1]`` is not an interior local maximum and is skipped.
    Only the *first* qualifying interior maximum is returned, even when
    later maxima are higher. Plateaus are not peaks, since the two
    neighbour comparisons are strict.

    Invariants:

    - **Grid independence.** With the default threshold the answer is
      stable under refinement of the sampling grid: for the uniform
      ``N = 8`` chain over ``[0, 60]`` the result is ``5.0406`` at
      ``M = 1001`` (``dt = 6e-2``) and ``5.0409`` at ``M = 200001``
      (``dt = 3e-4``), agreeing to better than ``1e-3`` across more
      than two decades of ``dt``. This is the property the threshold
      exists to protect.
    - Lowering ``min_relative_height`` can only move the answer earlier
      or leave it unchanged, since it can only admit extra candidates.
    - For the ``N = 2`` uniform chain started on site 0, the population
      of site 1 is ``sin^2 t`` and the first peak time is ``pi / 2``;
      the threshold is irrelevant there, because that trace has no
      underflow region.
    """
    sample_times, trace = _validated_trace(times, population)
    step = _uniform_step(sample_times)
    index = _first_interior_maximum(trace, _validated_fraction(min_relative_height))
    left, center, right = trace[index - 1], trace[index], trace[index + 1]
    offset = 0.5 * (left - right) / (left - 2.0 * center + right)
    return float(sample_times[index] + step * offset)


def time_averaged_populations(
    hamiltonian: np.ndarray, initial_state: np.ndarray
) -> np.ndarray:
    """Infinite-time average of the site populations.

    For a non-degenerate spectrum the cross terms in ``|psi_j(t)|^2``
    oscillate and average to zero, leaving

    ``P_bar_j = sum_n |c_n|^2 |v_n(j)|^2``,  ``c = V^T psi_0``,

    with ``V`` the eigenvector matrix of ``hamiltonian`` (columns are
    eigenvectors) and no dependence on time.

    Parameters
    ----------
    hamiltonian : numpy.ndarray
        Real symmetric matrix, shape ``(N, N)``, units of ``t``, symmetric
        to ``1e-10``, as for ``sim.propagate.propagate``.
    initial_state : numpy.ndarray
        State at ``t = 0``, shape ``(N,)``, normalized to ``1e-10``, any
        dtype convertible to ``complex128``.

    Returns
    -------
    numpy.ndarray
        Time-averaged populations, shape ``(N,)``, dtype ``float64``,
        dimensionless and non-negative, indexed by 0-indexed site. They
        sum to one to about ``1e-12``. For ``N = 1`` the result is
        ``[1.0]``: the degeneracy check is vacuous with a single
        eigenvalue, so a one-site chain is accepted.

    Raises
    ------
    ValueError
        For the same shape, finiteness, symmetry and normalization
        failures as ``sim.propagate.propagate``, and additionally if the
        spectrum is degenerate: if any two eigenvalues are closer than
        ``1e-12`` (in units of ``t``), since the formula is then no longer
        the infinite-time average. That threshold sits two decades above
        the eigensolver's round-off for these matrices and below the
        genuine tunnelling splittings of even the tallest barriers of
        interest (about ``4e-10`` at ``N = 8``, ``b = 1.5``,
        ``delta = 100``).
    TypeError
        If ``hamiltonian`` is complex, or if the inputs hold entries NumPy
        cannot convert.

    Notes
    -----
    A real symmetric tridiagonal matrix with non-zero off-diagonals has a
    simple spectrum, so every chain Hamiltonian built by
    ``sim.hamiltonian.chain_hamiltonian`` passes the degeneracy check.

    Invariants:

    - Agreement with a long numerical time average: averaging
      ``site_populations(propagate(H, psi_0, times))`` over
      ``times = numpy.linspace(0, 20000, 400001)`` reproduces this result
      to better than ``1e-4`` per site for the uniform chain and for
      barrier chains with ``N <= 8`` and ``delta <= 2``, whose smallest
      spectral gap stays above about ``0.03``. The residual scales as
      ``O(1 / (gap_min * T))``, so the agreement degrades sharply once the
      barrier closes a gap: the same window gives about ``7e-4`` at
      ``delta = 4`` and about ``2e-2`` at ``delta = 8`` for ``N = 8``.
      A test of this invariant should stay in the small-``delta`` regime
      or lengthen ``T`` accordingly.
    - If ``initial_state`` is an eigenvector, the average equals its
      instantaneous populations ``|v_n(j)|^2``.
    - **The infinite-time average is blind to the barrier.** The barrier
      profile is mirror-symmetric, so ``H`` commutes with the reflection
      ``j -> N - 1 - j``; with the proton started at an end site this
      forces ``P_bar_j == P_bar_{N-1-j}``, for every ``delta``. Hence
      ``far_side_probability`` of the result is ``1 / 2`` for even ``N``
      at every barrier height, and the ratio
      ``P_bar_R(delta) / P_bar_R(0)`` is identically one. For odd ``N``
      the far side is ``(1 - P_bar_centre) / 2``, which *increases*
      toward ``1 / 2`` with ``delta`` as the barrier empties the central
      site. The barrier shows up in the time-resolved dynamics, through
      :func:`slow_oscillation_period`, not in this average.

      These two statements ("``1 / 2``" and "mirror-symmetric") are exact
      in exact arithmetic but only round-off-exact in floating point:
      measured deviations are of order ``1e-16``, so compare with an
      absolute tolerance of about ``1e-12`` rather than bitwise.
    """
    matrix = _validated_hamiltonian(hamiltonian)
    state = _validated_initial_state(initial_state, matrix.shape[0])
    energies, eigenvectors = _nondegenerate_spectrum(matrix)
    weights = np.abs(eigenvectors.T @ state) ** 2
    return np.abs(eigenvectors) ** 2 @ weights


def slow_oscillation_period(
    hamiltonian: np.ndarray, initial_state: np.ndarray, weight_tol: float = 1e-3
) -> float:
    """Period of the slowest populated beat of the population dynamics.

    The populations are a sum of cosines at the Bohr frequencies
    ``|E_n - E_m|`` of the eigenstate pairs the initial state actually
    populates. The slowest of those sets the effective crossing time
    across the barrier, so this returns

    ``T_slow = 2 pi / min |E_n - E_m|``,

    minimized over pairs ``n != m`` that both carry weight.

    Parameters
    ----------
    hamiltonian : numpy.ndarray
        Real symmetric matrix, shape ``(N, N)``, units of ``t``, as for
        :func:`time_averaged_populations`.
    initial_state : numpy.ndarray
        State at ``t = 0``, shape ``(N,)``, normalized to ``1e-10``. A
        one-site chain (``N = 1``) always fails, since no pair of
        eigenstates exists; see Raises.
    weight_tol : float, optional
        Threshold on the eigenstate weights ``|c_n|^2``, where
        ``c = V^T psi_0``. Eigenstate ``n`` counts as populated when
        ``|c_n|^2 > weight_tol``, a strict inequality; only populated
        states enter the minimization. Must be a real number with
        ``0 <= weight_tol < 1``. Default ``1e-3``. Since the weights sum
        to one, a larger value keeps fewer states and so reports a
        shorter, more strongly populated beat.

    Returns
    -------
    float
        The slow period, a positive Python ``float`` in units of
        ``hbar / t``.

    Raises
    ------
    ValueError
        For the same input failures as
        :func:`time_averaged_populations`, including the ``1e-12``
        degeneracy check; if ``weight_tol`` is outside ``[0, 1)`` or is
        not finite; or if fewer than two eigenstates exceed
        ``weight_tol``, in which case no beat exists. The latter always
        happens for ``N = 1``, and also whenever the initial state is a
        single eigenstate.
    TypeError
        If ``hamiltonian`` is complex, or ``weight_tol`` is not an
        instance of ``numbers.Real``.

    Notes
    -----
    Invariants:

    - This is a **full** period, not a one-way transfer time: it is the
      cycle of the slowest populated beat, so a crossing from one end of
      the chain to the other takes about ``T_slow / 2``. Do not read the
      returned value itself as a crossing time.

      Only the *slow component* of the populations is periodic with
      ``T_slow``. The full population vector returns to its initial value
      after ``T_slow`` only when a single Bohr frequency is populated,
      exactly at ``N = 2`` (to ``1e-14``) and approximately for a strongly
      suppressed barrier. On a general chain the faster modes are not
      commensurate with the slow beat and it does not return: for
      ``N = 8``, ``b = 1.5``, the largest site-population error after one
      ``T_slow`` is ``0.78`` at ``delta = 0``, ``0.72`` at
      ``delta / t = 5`` and ``0.037`` at ``delta / t = 44.7``.

    - How close the crossing is to ``T_slow / 2``, stated as the
      dimensionless ratio ``r = arrival / T_slow``, which is free of any
      normalization ambiguity (the crossing is at ``r = 1 / 2`` exactly
      in the two-level limit). Taking the arrival as the time at which
      the far-side probability is largest within one period, for
      ``N = 8``, ``b = 1.5``:

      The arrival is an ``argmax`` over a rippled plateau, so the last
      digit moves with the sampling; three significant figures is all it
      is worth.

      =============  ========  ===============
      ``delta / t``  ``r``     ``|r - 0.5|``
      =============  ========  ===============
      1              0.539     0.0386
      2              0.518     0.0180
      5              0.521     0.0205
      10             0.475     0.0252
      20             0.512     0.0118
      44.7           0.496     0.00357
      100            0.500     0.000133
      =============  ========  ===============

      Those seven points are **illustrative only**. They are too sparse
      to bound anything: a dense scan of 21 points per band (100001
      samples per period) shows the deviation is far larger between
      ``delta / t`` of 1 and 5 than any of them suggests.

      =================  ==================  ==========  ========
      ``delta / t``      ``max |r - 0.5|``   worst at    mean
      =================  ==================  ==========  ========
      1 to 2             0.161               1.15        0.0789
      2 to 3             0.112               2.15        0.0512
      3 to 5             0.0748              3.00        0.0362
      5 to 10            0.0323              8.00        0.0148
      10 to 20           0.0252              10.0        0.0112
      20 to 40           0.0118              20.0        0.0047
      40 to 100          0.0022              49.0        0.0008
      =================  ==================  ==========  ========

      So the arrival is within ``0.17`` of ``0.5`` for
      ``delta / t >= 1``, within ``0.04`` only from about
      ``delta / t >= 5``, and within ``0.005`` only above about 40.
      With headroom for a different eigensolver picking a neighbouring
      ripple, a test should assert ``|r - 0.5| <= 0.20`` over
      ``delta / t >= 1``, ``<= 0.05`` from ``delta / t >= 5``, and
      ``<= 0.005`` above ``delta / t`` of 40.

      That deviation is **scatter, not a convergence error**. The plateau
      carries hundreds to thousands of near-equal local maxima -- in the
      band ``r`` in ``[0.40, 0.60]`` their heights span ``0.544`` to
      ``0.989`` at ``delta / t = 5`` and ``0.892`` to ``1.000`` at
      ``44.7`` -- and ``argmax`` returns whichever happens to be tallest.
      The answer is reproducible, stable to about ``1e-4`` across an 80x
      range of sampling density, but it is not a smooth function of
      ``delta``: scanning ``delta / t`` from 8 to 12 in steps of 0.5
      gives ``r`` = 0.468, 0.523, 0.507, 0.491, 0.475, 0.521, 0.501,
      0.483, 0.519, so the ``0.475`` at ``delta / t = 10`` is typical
      scatter rather than an outlier.

      The tightening at large ``delta`` is real and band-wide, not two
      lucky points: over 11 values spanning ``delta / t`` 40 to 50,
      ``max |r - 0.5| = 0.0037`` and the mean is ``0.0022``; over 95 to
      105 they are ``0.0007`` and ``0.0003``. The slow beat comes to
      dominate the plateau and the ripples shrink relative to it, until
      by ``delta / t`` of about 100 essentially one feature is left.

      Because of that scatter, any bound on this quantity has to come
      from a dense scan over a band of ``delta``. A handful of sampled
      points will understate it, and did here: the bound stated for
      ``delta / t >= 1`` was once ``0.04``, derived from the seven
      points above, and the true figure is four times larger.

    - Locating that arrival needs the **maximum** of the far-side trace,
      not :func:`first_peak_time`: ``P_R(t)`` sits on a broad plateau
      spanning roughly ``0.25`` to ``0.75`` of the period for a tall
      barrier and carrying fast small ripples, so the first peak clearing
      any height threshold lands on the plateau's **leading edge** rather
      than at its centre. How far short depends on the regime: with a
      ``0.5`` threshold the answer approaches ``T_slow / 4`` for tall
      barriers (``r = 0.247`` at ``delta / t = 44.7``) but falls well
      short of it at small ``delta`` (``r = 0.116`` at ``delta / t = 5``,
      nearer a tenth of the period, giving ``274`` against the correct
      ``1225``).
    - Uniform chain with ``N = 2`` and the proton on site 0: both weights
      are ``1 / 2``, the gap is exactly ``2``, so the period is exactly
      ``pi`` -- the Rabi period of ``sin^2 t``, whose complete transfer
      to site 1 happens at ``pi / 2``.
    - The result is independent of a global phase on ``initial_state`` and
      of adding a constant to every site energy, since both leave the
      weights and the gaps unchanged.
    - It is unchanged by scaling ``weight_tol`` within a range that does
      not cross any weight, and is non-increasing as ``weight_tol`` grows.
    - For the barrier chain at fixed ``N`` and ``b``, the period grows
      rapidly -- roughly exponentially -- with the barrier height
      ``delta``, because the gap between the near- and far-side localized
      pair closes as the barrier suppresses tunnelling. For ``N = 8``,
      ``b = 1.5`` and the proton on site 0 it rises monotonically from
      about ``57`` at ``delta = 1`` to about ``1.8e7`` at ``delta = 32``.
      This, not the infinite-time average, is the observable that
      resolves the barrier.
    """
    matrix = _validated_hamiltonian(hamiltonian)
    state = _validated_initial_state(initial_state, matrix.shape[0])
    threshold = _validated_weight_tol(weight_tol)
    energies, eigenvectors = _nondegenerate_spectrum(matrix)
    populated = energies[np.abs(eigenvectors.T @ state) ** 2 > threshold]
    if populated.size < 2:
        raise ValueError(f"fewer than two eigenstates carry weight above {threshold}")
    gaps = np.abs(populated[:, None] - populated[None, :])
    return float(2.0 * np.pi / gaps[gaps > 0.0].min())


def _validated_populations(populations: np.ndarray) -> np.ndarray:
    """Return the populations as a finite real array with at least two sites."""
    if np.iscomplexobj(np.asarray(populations)):
        raise TypeError("populations must be real, got complex entries")
    values = np.asarray(populations, dtype=float)
    if values.ndim < 1 or values.shape[-1] < 2:
        raise ValueError(f"populations must have 2 or more sites, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("populations must be finite")
    return values


def _validated_trace(times: np.ndarray, population: np.ndarray) -> tuple:
    """Return the times and trace as matching finite real 1-D float arrays."""
    if np.iscomplexobj(np.asarray(times)) or np.iscomplexobj(np.asarray(population)):
        raise TypeError("times and population must be real")
    sample_times = np.asarray(times, dtype=float)
    trace = np.asarray(population, dtype=float)
    if sample_times.ndim != 1 or trace.shape != sample_times.shape:
        raise ValueError("times and population must be 1-D of the same length")
    if sample_times.size < 3:
        raise ValueError(f"need at least 3 samples, got {sample_times.size}")
    if not (np.all(np.isfinite(sample_times)) and np.all(np.isfinite(trace))):
        raise ValueError("times and population must be finite")
    return sample_times, trace


def _uniform_step(sample_times: np.ndarray) -> float:
    """Return the grid step, raising unless the times increase uniformly."""
    steps = np.diff(sample_times)
    step = float(steps.mean())
    if step <= 0.0:
        raise ValueError("times must be strictly increasing")
    if np.max(np.abs(steps - step)) > UNIFORM_SPACING_RTOL * step:
        raise ValueError("times must be uniformly spaced")
    return step


def _first_interior_maximum(trace: np.ndarray, min_relative_height: float) -> int:
    """Return the index of the first sample above both neighbours and the threshold."""
    interior = trace[1:-1]
    threshold = min_relative_height * trace.max()
    is_peak = (interior > trace[:-2]) & (interior > trace[2:]) & (interior >= threshold)
    if not is_peak.any():
        raise ValueError(
            "no interior local maximum above the height threshold; extend the "
            "time window or lower min_relative_height"
        )
    return int(np.argmax(is_peak)) + 1


def _validated_fraction(value: float) -> float:
    """Return min_relative_height as a float in [0, 1], raising otherwise."""
    if not isinstance(value, numbers.Real):
        raise TypeError(
            f"min_relative_height must be real, got {type(value).__name__}"
        )
    fraction = float(value)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(
            f"min_relative_height must lie in [0, 1], got {value}"
        )
    return fraction


def _nondegenerate_spectrum(matrix: np.ndarray) -> tuple:
    """Return the ascending eigenvalues and eigenvectors, raising if degenerate."""
    energies, eigenvectors = np.linalg.eigh(matrix)
    if energies.size > 1 and np.min(np.diff(energies)) < DEGENERACY_TOLERANCE:
        raise ValueError(
            f"spectrum is degenerate to within {DEGENERACY_TOLERANCE}"
        )
    return energies, eigenvectors


def _validated_weight_tol(weight_tol: float) -> float:
    """Return weight_tol as a float in [0, 1), raising otherwise."""
    if not isinstance(weight_tol, numbers.Real):
        raise TypeError(f"weight_tol must be real, got {type(weight_tol).__name__}")
    value = float(weight_tol)
    if not np.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError(f"weight_tol must lie in [0, 1), got {weight_tol}")
    return value
