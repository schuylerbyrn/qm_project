"""Contract tests for :mod:`sim.observables`."""

import functools

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sim.barrier import barrier_center, dipole_barrier_profile
from sim.hamiltonian import chain_hamiltonian, uniform_chain_spectrum
from sim.observables import (
    DEGENERACY_TOLERANCE,
    UNIFORM_SPACING_RTOL,
    far_side_probability,
    first_peak_time,
    slow_oscillation_period,
    time_averaged_populations,
)
from sim.propagate import localized_state, propagate, site_populations


def uniform_h(n):
    """Uniform (zero site-energy) chain Hamiltonian."""
    return chain_hamiltonian(np.zeros(n))


def barrier_h(n, delta, b=1.5):
    """Barrier chain Hamiltonian with site energies delta * f."""
    return chain_hamiltonian(delta * dipole_barrier_profile(n, b))


def far_sites(n):
    """Sites strictly beyond the documented centre."""
    c = barrier_center(n)
    return [j for j in range(n) if j > c]


# --------------------------------------------------------------------------
# Module constants
# --------------------------------------------------------------------------

def test_module_constants():
    """Docstring DATA: DEGENERACY_TOLERANCE = 1e-12 and
    UNIFORM_SPACING_RTOL = 1e-9."""
    assert DEGENERACY_TOLERANCE == 1e-12
    assert UNIFORM_SPACING_RTOL == 1e-9


# --------------------------------------------------------------------------
# far_side_probability
# --------------------------------------------------------------------------

def test_far_side_single_snapshot_is_zero_dimensional():
    """Docstring: for an (N,) input the result is a 0-dimensional array,
    usable with float()."""
    out = far_side_probability(np.array([0.1, 0.2, 0.3, 0.4]))
    assert isinstance(out, np.ndarray)
    assert out.shape == ()
    assert out.dtype == np.float64
    assert float(out) == pytest.approx(0.7, abs=1e-14)


@pytest.mark.parametrize("m", [1, 3, 10])
def test_far_side_trajectory_shape(m):
    """Docstring: an (M, N) input gives shape (M,)."""
    rng = np.random.default_rng(0)
    out = far_side_probability(rng.random((m, 8)))
    assert out.shape == (m,)
    assert out.dtype == np.float64


def test_far_side_higher_rank_input():
    """Docstring: shape (..., N) is accepted and returns shape[:-1]."""
    rng = np.random.default_rng(1)
    pops = rng.random((2, 3, 6))
    out = far_side_probability(pops)
    assert out.shape == (2, 3)
    assert_allclose(out, pops[..., 3:].sum(axis=-1), atol=1e-14)


def test_far_side_site_set_for_eight_sites():
    """Docstring: for N = 8 the far side is 0-indexed sites 4 to 7."""
    pops = np.arange(8, dtype=float)
    assert_allclose(float(far_side_probability(pops)), 4 + 5 + 6 + 7, atol=1e-12)


def test_far_side_site_set_for_odd_seven_sites():
    """Docstring: the far side is j > c; for N = 7, c = 3, so sites 4, 5, 6
    and the central site 3 is excluded."""
    pops = np.arange(7, dtype=float)
    assert far_sites(7) == [4, 5, 6]
    assert_allclose(float(far_side_probability(pops)), 4 + 5 + 6, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 7, 8, 9, 20])
def test_far_side_agrees_with_barrier_center(n):
    """Docstring: the far side uses barrier_center, not a private rule."""
    rng = np.random.default_rng(2)
    pops = rng.random(n)
    assert_allclose(
        float(far_side_probability(pops)), pops[far_sites(n)].sum(), atol=1e-14
    )


@pytest.mark.parametrize("n", [2, 4, 8, 20])
def test_even_n_near_and_far_partition_the_chain(n):
    """Docstring: for even N the near and far sides partition the chain."""
    rng = np.random.default_rng(3)
    pops = rng.random(n)
    c = barrier_center(n)
    near = pops[[j for j in range(n) if j < c]].sum()
    assert_allclose(near + float(far_side_probability(pops)), pops.sum(), atol=1e-14)


@pytest.mark.parametrize("n", [3, 5, 7, 9])
def test_odd_n_leaves_out_the_central_site(n):
    """Docstring: for odd N the central site belongs to neither side, and the
    missing part is exactly its population."""
    rng = np.random.default_rng(4)
    pops = rng.random(n)
    c = int(barrier_center(n))
    near = pops[:c].sum()
    far = float(far_side_probability(pops))
    assert near + far + pops[c] == pytest.approx(pops.sum(), abs=1e-14)
    assert near + far < pops.sum()


def test_far_side_bounded_by_the_total():
    """Docstring: the result is bounded by the total population, hence by one
    for normalized states."""
    n = 8
    pops = site_populations(
        propagate(uniform_h(n), localized_state(n, 0), np.linspace(0.0, 40.0, 201))
    )
    far = far_side_probability(pops)
    assert np.all(far >= 0.0)
    assert np.all(far <= 1.0 + 1e-12)


def test_far_side_accepts_integer_dtype():
    """Docstring: integer dtype is accepted."""
    assert_allclose(
        float(far_side_probability(np.array([1, 2, 3, 4]))), 7.0, atol=0.0
    )


def test_far_side_two_sites():
    """Docstring: N >= 2 is allowed; for N = 2 the far side is site 1."""
    assert_allclose(float(far_side_probability(np.array([0.3, 0.7]))), 0.7, atol=1e-14)


@pytest.mark.parametrize("bad", [np.array(1.0), np.zeros(1), np.zeros((4, 1))])
def test_far_side_raises_on_bad_shape(bad):
    """Docstring: ValueError if populations has fewer than one axis or its
    last axis is shorter than 2."""
    with pytest.raises(ValueError):
        far_side_probability(bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_far_side_raises_on_non_finite(bad):
    """Docstring: ValueError if populations contains nan or inf."""
    with pytest.raises(ValueError):
        far_side_probability(np.array([0.5, bad, 0.1]))


def test_far_side_raises_typeerror_on_complex():
    """Docstring: TypeError if populations is complex."""
    with pytest.raises(TypeError):
        far_side_probability(np.array([0.5 + 0.0j, 0.5 + 0.0j]))


def test_far_side_raises_typeerror_on_unconvertible():
    """Docstring: TypeError if entries cannot be converted to float."""
    with pytest.raises(TypeError):
        far_side_probability(np.array([object(), object()], dtype=object))


# --------------------------------------------------------------------------
# first_peak_time
# --------------------------------------------------------------------------

def first_interior_maximum_index(population):
    """The documented detection rule, for checking the bracketing claims."""
    for k in range(1, len(population) - 1):
        if population[k] > population[k - 1] and population[k] > population[k + 1]:
            return k
    raise AssertionError("test data has no interior maximum")


def rabi_trace(n_points, t_max=3.0):
    """P_1(t) for the N = 2 uniform chain started on site 0."""
    times = np.linspace(0.0, t_max, n_points)
    pops = site_populations(propagate(uniform_h(2), localized_state(2, 0), times))
    return times, pops[:, 1]


def test_first_peak_time_rabi_anchor():
    """Docstring: for the N = 2 uniform chain the population of site 1 is
    sin^2 t and the first peak time is pi / 2."""
    times, trace = rabi_trace(601)
    assert_allclose(first_peak_time(times, trace), np.pi / 2, atol=1e-5)


def test_first_peak_time_returns_python_float():
    """Docstring: returns a Python float."""
    times, trace = rabi_trace(301)
    assert isinstance(first_peak_time(times, trace), float)


def test_first_peak_time_converges_as_dt_squared():
    """Docstring: the parabolic refinement converges as O(dt^2), so halving
    the step should cut the error by about four."""
    coarse = abs(first_peak_time(*rabi_trace(301)) - np.pi / 2)
    fine = abs(first_peak_time(*rabi_trace(601)) - np.pi / 2)
    assert 2.5 < coarse / fine < 6.5


def test_first_peak_time_is_exact_for_a_sampled_parabola():
    """Docstring: the estimate comes from a three-point parabola fit, so a
    sampled parabola is recovered exactly."""
    t_true = 1.237
    times = np.linspace(0.0, 3.0, 31)
    trace = 1.0 - (times - t_true) ** 2
    assert first_peak_time(times, trace) == pytest.approx(t_true, abs=1e-12)


def test_first_peak_time_brackets_and_half_step_bound():
    """Docstring: the result lies strictly inside (times[k-1], times[k+1])
    and within half a grid step of times[k]."""
    times, trace = rabi_trace(401)
    k = first_interior_maximum_index(trace)
    dt = times[1] - times[0]
    t_peak = first_peak_time(times, trace)
    assert times[k - 1] < t_peak < times[k + 1]
    assert abs(t_peak - times[k]) <= dt / 2


def test_first_peak_time_is_not_a_grid_point_in_general():
    """Docstring: the refinement removes the grid bias, so the answer is not
    generally one of the sample times."""
    times, trace = rabi_trace(401)
    t_peak = first_peak_time(times, trace)
    assert np.min(np.abs(times - t_peak)) > 1e-9


def test_first_peak_time_returns_the_first_not_the_highest_peak():
    """Docstring: only the first interior maximum is returned, even when
    later maxima are higher."""
    times = np.arange(7.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 0.0])
    assert first_peak_time(times, trace) == pytest.approx(1.0, abs=1e-12)


def test_first_peak_time_accepts_integer_times():
    """Docstring: integer dtype is accepted for times."""
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    assert first_peak_time(np.arange(5), trace) == pytest.approx(1.0, abs=1e-12)


def test_first_peak_time_on_a_far_side_trace():
    """Docstring: a far_side_probability trace is a valid input."""
    n = 8
    times = np.linspace(0.0, 30.0, 3001)
    pops = site_populations(propagate(uniform_h(n), localized_state(n, 0), times))
    t_peak = first_peak_time(times, far_side_probability(pops))
    assert times[0] < t_peak < times[-1]


@pytest.mark.parametrize(
    "trace",
    [
        np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        np.array([4.0, 3.0, 2.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_first_peak_time_raises_without_interior_maximum(trace):
    """Docstring: ValueError when the trace has no interior local maximum,
    with a message asking the caller to extend the time window."""
    times = np.arange(float(len(trace)))
    with pytest.raises(ValueError):
        first_peak_time(times, trace)


@pytest.mark.parametrize(
    "trace", [np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 2.0, 2.0, 2.0, 0.0])]
)
def test_first_peak_time_plateaus_are_not_peaks(trace):
    """Docstring: plateaus are not peaks, since both comparisons are strict."""
    times = np.arange(float(len(trace)))
    with pytest.raises(ValueError):
        first_peak_time(times, trace)


def test_first_peak_time_endpoint_maximum_is_skipped():
    """Docstring: a maximum at times[0] or times[M-1] is never reported."""
    times = np.arange(5.0)
    rising = np.array([0.0, 0.1, 0.2, 0.3, 9.0])
    with pytest.raises(ValueError):
        first_peak_time(times, rising)


def test_first_peak_time_ignores_a_later_endpoint_maximum():
    """Docstring: the interior peak is found even when the final sample is
    higher than it; the reported time is the parabola-refined one,
    times[k] + (dt/2)(p[k-1]-p[k+1])/(p[k-1]-2p[k]+p[k+1])."""
    times = np.arange(6.0)
    trace = np.array([0.0, 1.0, 0.5, 0.6, 0.7, 10.0])
    refined = 1.0 + 0.5 * (trace[0] - trace[2]) / (trace[0] - 2 * trace[1] + trace[2])
    t_peak = first_peak_time(times, trace)
    assert t_peak == pytest.approx(refined, abs=1e-12)
    assert times[0] < t_peak < times[2]


@pytest.mark.parametrize("m", [0, 1, 2])
def test_first_peak_time_raises_on_short_input(m):
    """Docstring: ValueError if M < 3."""
    with pytest.raises(ValueError):
        first_peak_time(np.arange(float(m)), np.zeros(m))


def test_first_peak_time_raises_on_length_mismatch():
    """Docstring: ValueError if the two lengths differ."""
    with pytest.raises(ValueError):
        first_peak_time(np.arange(5.0), np.zeros(4))


@pytest.mark.parametrize("bad", [np.zeros((2, 3)), np.zeros((6, 1))])
def test_first_peak_time_raises_on_non_1d(bad):
    """Docstring: ValueError if either input is not one-dimensional."""
    with pytest.raises(ValueError):
        first_peak_time(bad, np.zeros(bad.size))
    with pytest.raises(ValueError):
        first_peak_time(np.arange(float(bad.size)), bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_first_peak_time_raises_on_non_finite(bad):
    """Docstring: ValueError if either input contains nan or inf."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        first_peak_time(np.array([0.0, 1.0, bad, 3.0, 4.0]), trace)
    with pytest.raises(ValueError):
        first_peak_time(times, np.array([0.0, 1.0, bad, 0.0, 0.0]))


@pytest.mark.parametrize(
    "times",
    [
        np.array([0.0, 1.0, 1.0, 2.0, 3.0]),
        np.array([0.0, 2.0, 1.0, 3.0, 4.0]),
        np.array([4.0, 3.0, 2.0, 1.0, 0.0]),
    ],
)
def test_first_peak_time_raises_on_non_increasing_times(times):
    """Docstring: ValueError if times is not strictly increasing."""
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        first_peak_time(times, trace)


def spaced_times(n, dt, eps):
    """Times whose third step is stretched by a relative amount eps."""
    diffs = np.full(n - 1, dt)
    diffs[2] *= 1.0 + eps
    return np.concatenate([[0.0], np.cumsum(diffs)])


def test_uniform_spacing_just_inside_tolerance_is_accepted():
    """Docstring: successive differences must match their mean to a relative
    tolerance of 1e-9; a perturbation well inside that is accepted."""
    times = spaced_times(11, 0.1, 0.01 * UNIFORM_SPACING_RTOL)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert first_peak_time(times, trace) == pytest.approx(0.1, abs=1e-9)


def test_uniform_spacing_outside_tolerance_raises():
    """Docstring: ValueError if times is not uniformly spaced to 1e-9."""
    times = spaced_times(11, 0.1, 1e-5)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        first_peak_time(times, trace)


def test_grossly_non_uniform_spacing_raises():
    """Docstring: non-uniform grids are rejected."""
    times = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        first_peak_time(times, trace)


@pytest.mark.parametrize("which", ["times", "population"])
def test_first_peak_time_raises_typeerror_on_complex(which):
    """Docstring: TypeError if either input is complex."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(TypeError):
        if which == "times":
            first_peak_time(times.astype(complex), trace)
        else:
            first_peak_time(times, trace.astype(complex))


# --------------------------------------------------------------------------
# time_averaged_populations
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 8])
def test_time_average_shape_dtype_and_normalization(n):
    """Docstring: shape (N,), float64, non-negative, summing to one to 1e-12."""
    bar = time_averaged_populations(uniform_h(n), localized_state(n, 0))
    assert bar.shape == (n,)
    assert bar.dtype == np.float64
    assert np.all(bar >= 0.0)
    assert_allclose(bar.sum(), 1.0, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_time_average_matches_the_analytic_uniform_chain(n):
    """Docstring: P_bar_j = sum_n |c_n|^2 |v_n(j)|^2 with c = V^T psi_0; for
    the uniform chain V is known in closed form."""
    _, vectors = uniform_chain_spectrum(n)
    weights = vectors[0, :] ** 2
    expected = (vectors**2) @ weights
    assert_allclose(
        time_averaged_populations(uniform_h(n), localized_state(n, 0)),
        expected,
        atol=1e-12,
    )


@pytest.mark.parametrize("idx", [0, 2, 7])
def test_time_average_of_an_eigenstate_is_its_own_populations(idx):
    """Docstring: if initial_state is an eigenvector the average equals its
    instantaneous populations |v_n(j)|^2."""
    h = barrier_h(8, 3.0)
    _, vectors = np.linalg.eigh(h)
    psi0 = vectors[:, idx]
    assert_allclose(
        time_averaged_populations(h, psi0), psi0**2, atol=1e-12
    )


@pytest.mark.parametrize("n", [7, 8])
@pytest.mark.parametrize("delta", [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
def test_time_average_is_exactly_mirror_symmetric(n, delta):
    """Docstring: H commutes with the reflection j -> N-1-j and the proton
    starts at an end site, so P_bar_j == P_bar_{N-1-j} for every delta."""
    h = barrier_h(n, delta) if delta else uniform_h(n)
    bar = time_averaged_populations(h, localized_state(n, 0))
    assert_allclose(bar, bar[::-1], atol=1e-14)


@pytest.mark.parametrize("n", [4, 6, 8])
@pytest.mark.parametrize("delta", [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
def test_far_side_of_the_time_average_is_exactly_one_half_for_even_n(n, delta):
    """Docstring: far_side_probability of the time average is exactly 1/2 for
    even N at every barrier height; the average cannot resolve the barrier."""
    h = barrier_h(n, delta) if delta else uniform_h(n)
    bar = time_averaged_populations(h, localized_state(n, 0))
    assert_allclose(float(far_side_probability(bar)), 0.5, atol=1e-14)


@pytest.mark.parametrize("n", [4, 8])
def test_far_side_one_half_holds_across_a_dense_delta_scan(n):
    """Docstring: 'at every barrier height'. Scanned densely rather than at
    seven points; this is a symmetry result so it should hold everywhere,
    and each point costs only an 8x8 eigendecomposition."""
    for delta in np.linspace(0.05, 50.0, 80):
        bar = time_averaged_populations(barrier_h(n, float(delta)),
                                        localized_state(n, 0))
        assert_allclose(float(far_side_probability(bar)), 0.5, atol=1e-12)
        assert_allclose(bar, bar[::-1], atol=1e-12)


@pytest.mark.parametrize("delta", [0.0, 1.0, 4.0, 16.0, 32.0])
def test_far_side_ratio_to_the_uniform_chain_is_identically_one(delta):
    """Docstring: the ratio P_bar_R(delta) / P_bar_R(0) is identically one for
    even N."""
    n = 8
    ref = float(far_side_probability(
        time_averaged_populations(uniform_h(n), localized_state(n, 0))
    ))
    h = barrier_h(n, delta) if delta else uniform_h(n)
    val = float(far_side_probability(
        time_averaged_populations(h, localized_state(n, 0))
    ))
    assert_allclose(val / ref, 1.0, atol=1e-14)


def test_odd_n_far_side_is_one_minus_centre_over_two():
    """Docstring: for odd N the far side is (1 - P_bar_centre) / 2."""
    n = 7
    for delta in [0.0, 2.0, 8.0, 32.0]:
        h = barrier_h(n, delta) if delta else uniform_h(n)
        bar = time_averaged_populations(h, localized_state(n, 0))
        centre = bar[int(barrier_center(n))]
        assert_allclose(
            float(far_side_probability(bar)), (1.0 - centre) / 2.0, atol=1e-14
        )


def test_odd_n_far_side_rises_toward_one_half_with_delta():
    """Docstring: for odd N the far side increases toward 1/2 with delta as
    the barrier empties the central site."""
    n = 7
    deltas = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    values = []
    for delta in deltas:
        h = barrier_h(n, delta) if delta else uniform_h(n)
        values.append(
            float(far_side_probability(
                time_averaged_populations(h, localized_state(n, 0))
            ))
        )
    assert np.all(np.diff(values) > 0.0)
    assert np.all(np.array(values) < 0.5)
    assert values[-1] > 0.4999


def test_odd_n_uniform_chain_far_side_value():
    """Cross-check of the odd-N value for the uniform N = 7 chain."""
    bar = time_averaged_populations(uniform_h(7), localized_state(7, 0))
    assert_allclose(float(far_side_probability(bar)), 0.4375, atol=1e-12)


@pytest.mark.parametrize("delta", [0.0, 2.0])
def test_time_average_matches_a_long_numerical_average(delta):
    """Docstring / README: averaging site_populations over
    times = linspace(0, 20000, 400001) reproduces the result to better than
    1e-4 per site for the uniform chain and barriers with delta <= 2."""
    n = 8
    h = barrier_h(n, delta) if delta else uniform_h(n)
    times = np.linspace(0.0, 20000.0, 400001)
    numerical = site_populations(
        propagate(h, localized_state(n, 0), times)
    ).mean(axis=0)
    assert_allclose(
        numerical, time_averaged_populations(h, localized_state(n, 0)), atol=1e-4
    )


def test_time_average_is_invariant_under_a_constant_energy_shift():
    """Physics: adding a constant to every site energy leaves the eigenvectors
    and hence the average unchanged."""
    n = 6
    h = barrier_h(n, 3.0)
    shifted = h + 2.5 * np.eye(n)
    assert_allclose(
        time_averaged_populations(shifted, localized_state(n, 0)),
        time_averaged_populations(h, localized_state(n, 0)),
        atol=1e-12,
    )


def test_time_average_is_invariant_under_a_global_phase():
    """Physics: a global phase on the initial state cannot change |c_n|^2."""
    n = 5
    h = barrier_h(n, 2.0)
    psi0 = localized_state(n, 0)
    assert_allclose(
        time_averaged_populations(h, np.exp(1.1j) * psi0),
        time_averaged_populations(h, psi0),
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "degenerate",
    [
        np.zeros((2, 2)),
        np.diag([1.0, 1.0, -2.0]),
        np.array(
            [
                [0.0, -1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0, 0.0],
            ]
        ),
    ],
)
def test_time_average_raises_on_a_degenerate_spectrum(degenerate):
    """Docstring: ValueError if any two eigenvalues are closer than 1e-12,
    since the formula is then no longer the infinite-time average."""
    n = degenerate.shape[0]
    with pytest.raises(ValueError):
        time_averaged_populations(degenerate, localized_state(n, 0))


def test_time_average_accepts_a_barely_non_degenerate_spectrum():
    """Docstring: the 1e-12 threshold sits below genuine tunnelling
    splittings, so a gap comfortably above it is accepted."""
    h = np.diag([0.0, 1e-9, 1.0])
    bar = time_averaged_populations(h, localized_state(3, 0))
    assert_allclose(bar.sum(), 1.0, atol=1e-12)


@pytest.mark.parametrize("delta", [32.0, 64.0])
def test_tall_barriers_are_still_non_degenerate(delta):
    """Docstring: chain Hamiltonians have a simple spectrum, and the 1e-12
    threshold is below the tunnelling splitting of even the tallest barriers
    of interest."""
    bar = time_averaged_populations(barrier_h(8, delta), localized_state(8, 0))
    assert_allclose(bar.sum(), 1.0, atol=1e-12)


@pytest.mark.parametrize("n", [3, 5, 8, 12])
def test_chain_hamiltonians_always_pass_the_degeneracy_check(n):
    """Docstring Notes: every chain Hamiltonian built by chain_hamiltonian has
    a simple spectrum and passes the degeneracy check."""
    rng = np.random.default_rng(5)
    h = chain_hamiltonian(rng.normal(size=n))
    assert time_averaged_populations(h, localized_state(n, 0)).shape == (n,)


@pytest.mark.parametrize(
    "bad_h", [np.zeros(3), np.zeros((2, 3)), np.zeros((2, 2, 2))]
)
def test_time_average_raises_on_bad_hamiltonian_shape(bad_h):
    """Docstring: same shape failures as propagate."""
    with pytest.raises(ValueError):
        time_averaged_populations(bad_h, localized_state(3, 0))


def test_time_average_raises_on_asymmetric_hamiltonian():
    """Docstring: same symmetry failure as propagate."""
    h = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.5], [0.0, 0.5, 0.0]])
    with pytest.raises(ValueError):
        time_averaged_populations(h, localized_state(3, 0))


def test_time_average_raises_on_non_finite_hamiltonian():
    """Docstring: same finiteness failures as propagate."""
    h = uniform_h(3)
    h[0, 0] = np.nan
    with pytest.raises(ValueError):
        time_averaged_populations(h, localized_state(3, 0))


@pytest.mark.parametrize("psi", [np.array([2.0, 0.0, 0.0]), np.zeros(3)])
def test_time_average_raises_on_unnormalized_state(psi):
    """Docstring: same normalization failure as propagate."""
    with pytest.raises(ValueError):
        time_averaged_populations(uniform_h(3), psi)


def test_time_average_raises_on_state_length_mismatch():
    """Docstring: same shape failures as propagate."""
    with pytest.raises(ValueError):
        time_averaged_populations(uniform_h(4), localized_state(3, 0))


def test_time_average_raises_typeerror_on_complex_hamiltonian():
    """Docstring: TypeError if hamiltonian is complex."""
    with pytest.raises(TypeError):
        time_averaged_populations(uniform_h(3).astype(complex),
                                  localized_state(3, 0))


def test_time_average_accepts_integer_state_dtype():
    """Docstring: any dtype convertible to complex128 is accepted."""
    assert_allclose(
        time_averaged_populations(uniform_h(3), np.array([1, 0, 0])),
        time_averaged_populations(uniform_h(3), localized_state(3, 0)),
        atol=1e-14,
    )


# --------------------------------------------------------------------------
# slow_oscillation_period
# --------------------------------------------------------------------------

def expected_period(h, psi0, weight_tol=1e-3):
    """The documented selection rule, recomputed independently."""
    energies, vectors = np.linalg.eigh(h)
    weights = np.abs(vectors.T @ psi0) ** 2
    kept = energies[weights > weight_tol]
    gaps = np.abs(kept[:, None] - kept[None, :])
    return 2.0 * np.pi / gaps[gaps > 0.0].min()


def test_slow_period_two_site_rabi_anchor():
    """Docstring: uniform N = 2 with the proton on site 0 has weights 1/2,
    gap exactly 2, so the period is exactly pi."""
    period = slow_oscillation_period(uniform_h(2), localized_state(2, 0))
    assert isinstance(period, float)
    assert_allclose(period, np.pi, atol=1e-12)


@pytest.mark.parametrize("n", [3, 5, 8])
@pytest.mark.parametrize("delta", [0.0, 1.0, 4.0])
def test_slow_period_reproduces_the_documented_formula(n, delta):
    """Docstring: T_slow = 2 pi / min |E_n - E_m| over populated pairs."""
    h = barrier_h(n, delta) if delta else uniform_h(n)
    psi0 = localized_state(n, 0)
    assert_allclose(
        slow_oscillation_period(h, psi0), expected_period(h, psi0), rtol=1e-12
    )


@pytest.mark.parametrize("tol", [0.0, 1e-6, 1e-3, 0.01, 0.05, 0.1])
def test_slow_period_weight_tol_selection_rule(tol):
    """Docstring: eigenstate n counts when |c_n|^2 > weight_tol, and only
    populated states enter the minimization."""
    n = 8
    h = barrier_h(n, 1.0)
    psi0 = localized_state(n, 0)
    assert_allclose(
        slow_oscillation_period(h, psi0, tol),
        expected_period(h, psi0, tol),
        rtol=1e-12,
    )


def test_slow_period_comparison_is_strictly_greater():
    """Docstring: the weight comparison is a strict inequality, so a state
    whose weight exactly equals weight_tol is excluded."""
    h = np.diag([1.0, -1.0])
    psi0 = np.array([0.5, np.sqrt(0.75)])
    _, vectors = np.linalg.eigh(h)
    weights = np.abs(vectors.T @ psi0) ** 2
    threshold = float(weights.min())
    # Strictly below the smaller weight: both states count, period = 2 pi / 2.
    below = np.nextafter(threshold, 0.0)
    assert_allclose(slow_oscillation_period(h, psi0, below), np.pi, atol=1e-12)
    # Exactly at it: strict ">" excludes that state, leaving only one.
    with pytest.raises(ValueError):
        slow_oscillation_period(h, psi0, threshold)


def test_slow_period_raises_when_fewer_than_two_states_qualify():
    """Docstring: ValueError if fewer than two eigenstates exceed weight_tol,
    in which case no beat exists."""
    with pytest.raises(ValueError):
        slow_oscillation_period(uniform_h(8), localized_state(8, 0), 0.9)


def test_slow_period_raises_for_an_eigenstate_initial_condition():
    """An eigenstate populates a single eigenstate, so no beat exists."""
    h = barrier_h(6, 2.0)
    _, vectors = np.linalg.eigh(h)
    with pytest.raises(ValueError):
        slow_oscillation_period(h, vectors[:, 0])


def test_slow_period_is_non_increasing_in_weight_tol():
    """Docstring: the result is non-increasing as weight_tol grows."""
    h = barrier_h(8, 2.0)
    psi0 = localized_state(8, 0)
    values = [
        slow_oscillation_period(h, psi0, tol)
        for tol in [0.0, 1e-8, 1e-4, 1e-3, 1e-2, 0.05]
    ]
    assert np.all(np.diff(values) <= 1e-9)


def test_slow_period_unchanged_within_a_gap_between_weights():
    """Docstring: unchanged by moving weight_tol within a range that does not
    cross any weight."""
    h = barrier_h(8, 2.0)
    psi0 = localized_state(8, 0)
    weights = np.sort(np.abs(np.linalg.eigh(h)[1].T @ psi0) ** 2)
    lo, hi = weights[0], weights[1]
    a = lo + 0.25 * (hi - lo)
    b = lo + 0.75 * (hi - lo)
    assert_allclose(
        slow_oscillation_period(h, psi0, a),
        slow_oscillation_period(h, psi0, b),
        rtol=1e-12,
    )


def test_slow_period_grows_monotonically_with_barrier_height():
    """Docstring: for the barrier chain at fixed N and b the period grows
    rapidly, roughly exponentially, with delta. Scanned densely (60 deltas),
    not at a handful of points, since 'monotonically' is a claim about the
    whole range; this costs only an 8x8 eigendecomposition per point."""
    n = 8
    psi0 = localized_state(n, 0)
    deltas = np.linspace(0.0, 32.0, 60)
    periods = [
        slow_oscillation_period(barrier_h(n, d) if d else uniform_h(n), psi0)
        for d in deltas
    ]
    assert np.all(np.diff(periods) > 0.0)
    assert periods[-1] / periods[0] > 1e5


def test_slow_period_documented_values_for_n_eight():
    """Docstring: for N = 8, b = 1.5 and the proton on site 0 the period is
    about 57 at delta = 1 and about 1.8e7 at delta = 32."""
    psi0 = localized_state(8, 0)
    assert_allclose(slow_oscillation_period(barrier_h(8, 1.0), psi0), 57.0, rtol=0.05)
    assert_allclose(
        slow_oscillation_period(barrier_h(8, 32.0), psi0), 1.8e7, rtol=0.05
    )


# --------------------------------------------------------------------------
# Iteration 12: the returned value is a FULL period, not a crossing time
# --------------------------------------------------------------------------

def far_side_trace(h, n, n_points, t_max):
    """times and P_R(t) for the proton started at site 0."""
    times = np.linspace(0.0, t_max, n_points)
    pops = site_populations(propagate(h, localized_state(n, 0), times))
    return times, far_side_probability(pops)


def test_two_site_period_is_full_and_transfer_happens_at_half_of_it():
    """Docstring: T_slow is a full period -- the N = 2 uniform chain gives
    exactly pi, and the complete transfer to site 1 happens at pi / 2, i.e.
    at T_slow / 2, not at T_slow."""
    h = uniform_h(2)
    psi0 = localized_state(2, 0)
    period = slow_oscillation_period(h, psi0)
    assert_allclose(period, np.pi, atol=1e-12)

    pops = site_populations(propagate(h, psi0, np.array([0.0, period / 2, period])))
    # t = 0: all on site 0.
    assert_allclose(pops[0], [1.0, 0.0], atol=1e-14)
    # t = T_slow / 2: complete one-way transfer to site 1.
    assert_allclose(pops[1], [0.0, 1.0], atol=1e-14)
    # t = T_slow: back where it started, which is why it is a full period.
    assert_allclose(pops[2], [1.0, 0.0], atol=1e-14)


def test_two_site_population_returns_only_after_the_full_period():
    """Docstring: reading T_slow as a crossing time is wrong by a factor of
    two; at T_slow the far-side population is back to zero, not one."""
    h = uniform_h(2)
    psi0 = localized_state(2, 0)
    period = slow_oscillation_period(h, psi0)
    far = far_side_probability(
        site_populations(propagate(h, psi0, np.array([period / 2, period])))
    )
    assert_allclose(far[0], 1.0, atol=1e-14)
    assert_allclose(far[1], 0.0, atol=1e-14)


@functools.lru_cache(maxsize=None)
def arrival_ratio(delta, n=8, n_points=20001):
    """(r, max P_R) with r = arrival / T_slow, the arrival being the time of
    the largest far-side probability within one period. Located with argmax,
    not first_peak_time: see the plateau tests below.

    20001 samples per period is used for the scans. The docstring puts the
    sampling sensitivity of r at about 1e-4 across an 80x range of density
    from 20001 upward, which is two to three orders of magnitude below every
    bound asserted here; 5001 is explicitly too coarse and is not used.
    """
    h = barrier_h(n, delta)
    period = slow_oscillation_period(h, localized_state(n, 0))
    times, far = far_side_trace(h, n, n_points, period)
    return times[int(np.argmax(far))] / period, float(far.max())


# Bands and their documented max |r - 0.5|, from the dense scan in the
# docstring. The seven "illustrative" single deltas are deliberately not
# used to bound anything: that sparse sampling is what produced a bound four
# times too small.
DELTA_BANDS = [(1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.0),
               (10.0, 20.0), (20.0, 40.0), (40.0, 100.0)]
DOCUMENTED_BAND_MAX = {(1.0, 2.0): 0.161, (2.0, 3.0): 0.112, (3.0, 5.0): 0.0748,
                       (5.0, 10.0): 0.0323, (10.0, 20.0): 0.0252,
                       (20.0, 40.0): 0.0118, (40.0, 100.0): 0.0022}

BAND_POINTS = 21  # the docstring's scan density; it also lands exactly on
# every quoted worst-case delta (1.15, 2.15, 3.00, 8.00, 10.0, 20.0, 49.0).


def band_deviations(lo, hi, points=BAND_POINTS):
    """|r - 0.5| at `points` deltas spanning [lo, hi] inclusive."""
    return np.array([abs(arrival_ratio(float(d))[0] - 0.5)
                     for d in np.linspace(lo, hi, points)])


@pytest.mark.parametrize("band", DELTA_BANDS)
def test_arrival_ratio_whole_range_bound_scanned_densely(band):
    """Docstring: a test should assert |r - 0.5| <= 0.20 over delta/t >= 1.
    Scanned densely per band, because a handful of fixed deltas understates
    the deviation."""
    assert band_deviations(*band).max() <= 0.20


@pytest.mark.parametrize("band", [b for b in DELTA_BANDS if b[0] >= 5.0])
def test_arrival_ratio_bound_from_delta_five_scanned_densely(band):
    """Docstring: |r - 0.5| <= 0.05 from delta/t >= 5."""
    assert band_deviations(*band).max() <= 0.05


@pytest.mark.parametrize("band", [(40.0, 50.0), (40.0, 100.0), (95.0, 105.0)])
def test_arrival_ratio_tight_bound_above_delta_forty(band):
    """Docstring: |r - 0.5| <= 0.005 above delta/t of about 40; over 11
    values spanning 40 to 50 the max is 0.0037 and over 95 to 105 it is
    0.0007, so the tightening is band-wide and not two lucky points."""
    assert band_deviations(*band, points=11).max() <= 0.005


@pytest.mark.parametrize("band", DELTA_BANDS)
def test_band_maxima_do_not_exceed_the_documented_scan(band):
    """Docstring: the per-band maxima of a dense scan. Checked as an upper
    bound with 30 percent headroom, since argmax over near-equal ripples can
    pick a neighbour on a different eigensolver."""
    assert band_deviations(*band).max() <= 1.3 * DOCUMENTED_BAND_MAX[band]


def test_sparse_sampling_understates_the_bound():
    """Docstring: the seven illustrative deltas are too sparse to bound
    anything; the bound for delta/t >= 1 was once 0.04 and the true figure is
    four times larger. This pins the defect: the sparse set stays under 0.05
    while the dense scan of the very first band does not."""
    sparse = max(abs(arrival_ratio(d)[0] - 0.5)
                 for d in [1.0, 2.0, 5.0, 10.0, 20.0, 44.7, 100.0])
    assert sparse <= 0.05
    assert band_deviations(1.0, 2.0).max() > 0.05


@pytest.mark.parametrize("band", [(1.0, 2.0), (8.0, 12.0)])
def test_tight_bound_does_not_hold_below_delta_forty(band):
    """Docstring: |r - 0.5| <= 0.005 holds only above delta/t of about 40.
    Confirmed against band scans rather than two fixed deltas."""
    assert band_deviations(*band).max() > 0.005


def test_far_side_probability_reaches_most_of_the_chain_in_every_band():
    """The arrival really is an arrival: P_R gets well past half in every
    band scanned."""
    for lo, hi in DELTA_BANDS:
        for d in np.linspace(lo, hi, 5):
            assert arrival_ratio(float(d))[1] > 0.5


def test_arrival_ratio_is_not_monotone_in_delta():
    """Docstring: the deviation is scatter from which plateau ripple is
    tallest, not a convergence error, so r is not a smooth function of delta.
    Scanning delta/t from 8 to 12 in steps of 0.5 gives r = 0.468, 0.523,
    0.507, 0.491, 0.475, 0.521, 0.501, 0.483, 0.519."""
    ratios = np.array([arrival_ratio(float(d))[0]
                       for d in np.arange(8.0, 12.5, 0.5)])
    signs = np.sign(np.diff(ratios))
    assert np.count_nonzero(np.diff(signs) != 0) >= 2


def test_arrival_ratio_stable_under_sampling_density():
    """Docstring: the answer is reproducible and stable to about 1e-4 across
    an 80x range of sampling density from 20001 upward. (5001 is explicitly
    too coarse and is not tested.)"""
    ratios = [arrival_ratio(44.7, n_points=m)[0]
              for m in [20001, 100001, 400001]]
    assert max(ratios) - min(ratios) < 1e-3


def plateau_ripple_heights(delta, lo=0.40, hi=0.60, n_points=100001):
    """Heights of the local maxima of P_R within r in [lo, hi]."""
    n = 8
    h = barrier_h(n, delta)
    period = slow_oscillation_period(h, localized_state(n, 0))
    times, far = far_side_trace(h, n, n_points, period)
    window = far[(times / period >= lo) & (times / period <= hi)]
    interior = window[1:-1]
    return interior[(interior > window[:-2]) & (interior > window[2:])]


def test_plateau_ripples_shrink_relative_to_the_slow_beat_as_delta_grows():
    """Docstring: in the band r in [0.40, 0.60] the ripple heights span 0.544
    to 0.989 at delta/t = 5 and 0.892 to 1.000 at 44.7 -- the ripples shrink
    relative to the slow beat as the barrier grows, until essentially one
    feature is left. Only the spans are asserted; ripple counts are
    sampling-dependent and are deliberately not pinned."""
    shallow = plateau_ripple_heights(5.0)
    tall = plateau_ripple_heights(44.7)
    shallow_span = shallow.max() - shallow.min()
    tall_span = tall.max() - tall.min()
    assert shallow_span > 0.3
    assert tall_span < 0.2
    assert shallow_span > 2.0 * tall_span
    assert tall.max() > 0.95


def test_tall_barrier_transfer_is_essentially_complete_and_reversible():
    """Docstring: T_slow is the full there-and-back period. At delta = 44.7
    the beat is a clean two-level oscillation: P_R reaches almost one at
    T_slow / 2 and has returned to almost zero at T_slow."""
    n = 8
    h = barrier_h(n, 44.7)
    period = slow_oscillation_period(h, localized_state(n, 0))
    times, far = far_side_trace(h, n, 20001, period)
    assert far.max() > 0.99
    assert far[-1] < 0.1
    assert far[0] < 1e-6


@pytest.mark.parametrize("delta, returns", [(0.0, False), (5.0, False),
                                            (44.7, True)])
def test_population_returns_after_a_full_period_only_in_the_two_level_limit(
    delta, returns
):
    """Docstring: only the slow component is periodic with T_slow. The full
    population vector returns after T_slow only when a single Bohr frequency
    is populated. For N = 8, b = 1.5 the largest site-population error after
    one T_slow is 0.78 at delta = 0, 0.72 at delta/t = 5 and 0.037 at
    delta/t = 44.7."""
    n = 8
    h = barrier_h(n, delta) if delta else uniform_h(n)
    psi0 = localized_state(n, 0)
    period = slow_oscillation_period(h, psi0)
    pops = site_populations(propagate(h, psi0, np.array([0.0, period])))
    error = np.max(np.abs(pops[1] - pops[0]))
    if returns:
        assert error < 0.1
    else:
        assert error > 0.5


def test_far_side_plateau_spans_the_middle_half_of_the_period():
    """Docstring: P_R(t) sits on a broad plateau spanning roughly 0.25 to
    0.75 of the period. Measured at delta/t = 44.7 with the half-maximum as
    the plateau edge."""
    delta = 44.7
    n = 8
    h = barrier_h(n, delta)
    period = slow_oscillation_period(h, localized_state(n, 0))
    times, far = far_side_trace(h, n, 20001, period)
    above = times[far >= 0.5 * far.max()] / period
    assert above.min() == pytest.approx(0.247, abs=0.02)
    assert above.max() == pytest.approx(0.753, abs=0.02)
    assert above.max() - above.min() == pytest.approx(0.5, abs=0.04)


def test_first_peak_time_lands_on_the_plateau_edge_not_its_centre():
    """Docstring: locating the arrival needs the maximum of the far-side
    trace, not first_peak_time, which with a 0.5 height threshold lands on
    the plateau's leading edge (274 against the correct 1225 at
    delta/t = 5)."""
    n = 8
    h = barrier_h(n, 5.0)
    period = slow_oscillation_period(h, localized_state(n, 0))
    times, far = far_side_trace(h, n, 20001, period)
    arrival = times[int(np.argmax(far))]
    edge = first_peak_time(times, far, 0.5)
    assert edge < arrival
    assert edge < 0.25 * period
    assert arrival / edge > 3.0


def test_first_peak_edge_approaches_a_quarter_period_for_a_tall_barrier():
    """Docstring: with a 0.5 threshold the first-peak answer approaches
    T_slow / 4 for tall barriers (r = 0.247 at delta/t = 44.7) but falls well
    short of it at small delta (r = 0.116 at delta/t = 5)."""
    n = 8
    for delta, expected in [(44.7, 0.247), (5.0, 0.116)]:
        h = barrier_h(n, delta)
        period = slow_oscillation_period(h, localized_state(n, 0))
        times, far = far_side_trace(h, n, 20001, period)
        edge = first_peak_time(times, far, 0.5) / period
        assert edge == pytest.approx(expected, abs=0.02)


def test_half_period_beats_the_naive_crossing_time_reading():
    """Docstring: 'do not read the returned value as a crossing time'. The
    arrival is far closer to T_slow / 2 than to T_slow."""
    n = 8
    h = barrier_h(n, 5.0)
    period = slow_oscillation_period(h, localized_state(n, 0))
    times, far = far_side_trace(h, n, 20001, period)
    t_max = times[int(np.argmax(far))]
    assert abs(t_max - period / 2) < abs(t_max - period)


def test_slow_period_invariant_under_global_phase():
    """Docstring: the result is independent of a global phase on
    initial_state."""
    h = barrier_h(8, 2.0)
    psi0 = localized_state(8, 0)
    assert_allclose(
        slow_oscillation_period(h, np.exp(0.9j) * psi0),
        slow_oscillation_period(h, psi0),
        rtol=1e-12,
    )


def test_slow_period_invariant_under_constant_energy_shift():
    """Docstring: the result is independent of adding a constant to every
    site energy, since the gaps are unchanged."""
    n = 8
    h = barrier_h(n, 2.0)
    psi0 = localized_state(n, 0)
    assert_allclose(
        slow_oscillation_period(h + 3.7 * np.eye(n), psi0),
        slow_oscillation_period(h, psi0),
        rtol=1e-9,
    )


def test_slow_period_is_positive():
    """Docstring: returns a positive float."""
    assert slow_oscillation_period(barrier_h(5, 1.0), localized_state(5, 0)) > 0.0


def test_slow_period_weight_tol_zero_is_allowed():
    """Docstring: weight_tol must satisfy 0 <= weight_tol < 1, so 0 is valid."""
    h = barrier_h(6, 1.0)
    psi0 = localized_state(6, 0)
    assert_allclose(
        slow_oscillation_period(h, psi0, 0.0), expected_period(h, psi0, 0.0),
        rtol=1e-12,
    )


@pytest.mark.parametrize("bad", [-0.1, -1e-16, 1.0, 1.5, 2.0, np.nan, np.inf])
def test_slow_period_raises_on_weight_tol_out_of_range(bad):
    """Docstring: ValueError if weight_tol is outside [0, 1) or not finite."""
    with pytest.raises(ValueError):
        slow_oscillation_period(uniform_h(4), localized_state(4, 0), bad)


@pytest.mark.parametrize("bad", ["0.1", None, 0.1 + 0.0j, [0.1]])
def test_slow_period_raises_typeerror_on_non_real_weight_tol(bad):
    """Docstring: TypeError if weight_tol is not an instance of numbers.Real."""
    with pytest.raises(TypeError):
        slow_oscillation_period(uniform_h(4), localized_state(4, 0), bad)


def test_slow_period_raises_on_degenerate_spectrum():
    """Docstring: the same 1e-12 degeneracy check as
    time_averaged_populations."""
    h = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0, 0.0],
        ]
    )
    with pytest.raises(ValueError):
        slow_oscillation_period(h, localized_state(4, 0))


def test_slow_period_raises_on_asymmetric_hamiltonian():
    """Docstring: the same input failures as time_averaged_populations."""
    h = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.5], [0.0, 0.5, 0.0]])
    with pytest.raises(ValueError):
        slow_oscillation_period(h, localized_state(3, 0))


def test_slow_period_raises_on_unnormalized_state():
    """Docstring: the same normalization failure as propagate."""
    with pytest.raises(ValueError):
        slow_oscillation_period(uniform_h(3), np.array([2.0, 0.0, 0.0]))


def test_slow_period_raises_typeerror_on_complex_hamiltonian():
    """Docstring: TypeError if hamiltonian is complex."""
    with pytest.raises(TypeError):
        slow_oscillation_period(uniform_h(3).astype(complex), localized_state(3, 0))


# --------------------------------------------------------------------------
# Revision 4: the three clarified points
# --------------------------------------------------------------------------

def test_time_average_of_a_one_site_chain():
    """Docstring: time_averaged_populations accepts a one-site chain and
    returns [1.0]."""
    bar = time_averaged_populations(np.zeros((1, 1)), np.array([1.0]))
    assert bar.shape == (1,)
    assert_allclose(bar, [1.0], atol=1e-14)


@pytest.mark.parametrize("site_energy", [0.0, 3.5, -2.0])
def test_time_average_one_site_is_independent_of_its_energy(site_energy):
    """A one-site chain has a single eigenstate whatever its energy."""
    bar = time_averaged_populations(np.array([[site_energy]]), np.array([1.0]))
    assert_allclose(bar, [1.0], atol=1e-14)


def test_slow_period_always_raises_for_a_one_site_chain():
    """Docstring: slow_oscillation_period always raises ValueError at N = 1,
    since no pair of eigenstates exists."""
    with pytest.raises(ValueError):
        slow_oscillation_period(np.zeros((1, 1)), np.array([1.0]))
    with pytest.raises(ValueError):
        slow_oscillation_period(np.array([[2.5]]), np.array([1.0]), 0.0)


def test_uniform_spacing_inclusive_bound_just_inside():
    """Docstring: the grid is accepted iff dt_mean > 0 and
    max_k |dt_k - dt_mean| <= 1e-9 * dt_mean, with the mean recomputed from
    the data as given. A deviation of 0.9e-9 relative is inside."""
    f = 0.9e-9
    times = np.array([0.0, 1.0, 2.0 + 2.0 * f])
    dt = np.diff(times)
    assert np.max(np.abs(dt - dt.mean())) <= UNIFORM_SPACING_RTOL * dt.mean()
    trace = np.array([0.0, 1.0, 0.0])
    assert first_peak_time(times, trace) == pytest.approx(1.0, abs=1e-8)


def test_uniform_spacing_inclusive_bound_just_outside():
    """Docstring: a relative deviation of 1.1e-9, just outside the inclusive
    1e-9 bound, is rejected."""
    f = 1.1e-9
    times = np.array([0.0, 1.0, 2.0 + 2.0 * f])
    dt = np.diff(times)
    assert np.max(np.abs(dt - dt.mean())) > UNIFORM_SPACING_RTOL * dt.mean()
    with pytest.raises(ValueError):
        first_peak_time(times, np.array([0.0, 1.0, 0.0]))


def test_uniform_spacing_requires_positive_mean_step():
    """Docstring: the grid is accepted only if dt_mean > 0; the pair of
    conditions implies every dt_k > 0."""
    times = np.array([0.0, -1.0, -2.0, -3.0, -4.0])
    with pytest.raises(ValueError):
        first_peak_time(times, np.array([0.0, 1.0, 0.0, 0.0, 0.0]))


@functools.lru_cache(maxsize=None)
def far_site_trace(n_points, delta=0.0, t_max=60.0, n=8):
    """P_N(t), the population of the last site, for the N-site chain started
    at site 0. This is the trace whose short-time underflow caused the
    grid-dependence bug."""
    times = np.linspace(0.0, t_max, n_points)
    h = barrier_h(n, delta) if delta else uniform_h(n)
    pops = site_populations(propagate(h, localized_state(n, 0), times))
    return times, pops[:, -1]


def peak_of(n_points, delta=0.0, **kwargs):
    """first_peak_time of that trace."""
    times, trace = far_site_trace(n_points, delta)
    return first_peak_time(times, trace, **kwargs)


# --- Regression: grid independence, the invariant the threshold protects ---

FINE_GRIDS = [5001, 20001, 60001, 200001]


def test_grid_independence_uniform_chain():
    """Docstring: with the default threshold the answer is stable under grid
    refinement; for the uniform N = 8 chain over [0, 60] it is 5.0406 at
    M = 1001 and 5.0409 at M = 200001, agreeing to better than 1e-3 across
    more than two decades of dt."""
    values = [peak_of(m) for m in [1001] + FINE_GRIDS]
    assert_allclose(values, 5.0409, atol=1e-3)
    fine = values[1:]
    assert max(fine) - min(fine) < 1e-4


@pytest.mark.parametrize("delta, expected", [(44.7, 0.5665), (100.0, 0.2562)])
def test_grid_independence_suppressed_barrier(delta, expected):
    """Docstring: the same stability must hold for heavily suppressed traces,
    whose true peak is itself tiny. Only the fine grids are compared: at
    dt = 6e-2 a feature at t ~ 0.26 is honestly undersampled."""
    values = [peak_of(m, delta) for m in FINE_GRIDS]
    assert_allclose(values, expected, atol=5e-3)
    assert max(values) - min(values) < 5e-3


def test_zero_threshold_reproduces_the_old_grid_dependent_answer():
    """Docstring: passing 0 accepts any interior local maximum, restoring the
    old rule. On a fine grid that rule locks onto the 1e-33 round-off noise
    at the start of the trace instead of the true peak near 5.04."""
    wrong = peak_of(60001, min_relative_height=0.0)
    assert wrong == pytest.approx(0.0028894, abs=1e-5)
    assert peak_of(60001) == pytest.approx(5.0409, abs=1e-3)


def test_zero_threshold_noise_pick_is_genuinely_in_the_underflow_region():
    """The old answer sat where the population is round-off noise, far below
    any physical value; the default threshold rejects exactly that."""
    times, trace = far_site_trace(60001)
    wrong = peak_of(60001, min_relative_height=0.0)
    k = int(np.argmin(np.abs(times - wrong)))
    assert trace[k] < 1e-30
    assert trace[k] < 1e-6 * trace.max()


def test_suppressed_regime_still_finds_a_genuine_tiny_peak():
    """Docstring: a relative threshold is used so that heavily suppressed
    traces still work. At delta = 100 the reported peak is about 1e-5 of the
    trace maximum, far above the absolute 1e-32 noise floor."""
    times, trace = far_site_trace(60001, 100.0)
    t_peak = peak_of(60001, 100.0)
    k = int(np.argmin(np.abs(times - t_peak)))
    assert trace[k] >= 1e-6 * trace.max()
    assert trace[k] / trace.max() < 1e-3
    assert trace[k] > 1e-25
    assert trace[:k].min() < 1e-30


# --- The min_relative_height parameter ---

def test_default_threshold_is_one_part_in_a_million():
    """Docstring: the default is 1e-6."""
    assert peak_of(60001) == pytest.approx(
        peak_of(60001, min_relative_height=1e-6), abs=1e-12
    )


@pytest.mark.parametrize("threshold", [0.0, 1e-12, 1e-6, 0.5, 1.0])
def test_threshold_endpoints_and_interior_are_accepted(threshold):
    """Docstring: min_relative_height must satisfy 0 <= x <= 1; both
    endpoints are valid."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    assert first_peak_time(times, trace, threshold) == pytest.approx(1.0, abs=1e-12)


def test_threshold_is_a_non_strict_inequality():
    """Docstring: a candidate must reach at least
    min_relative_height * max(population), a non-strict inequality. With
    threshold 1.0 a maximum that equals the trace maximum still counts."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    assert first_peak_time(times, trace, 1.0) == pytest.approx(1.0, abs=1e-12)


def test_threshold_rejects_a_maximum_just_below_it():
    """Docstring: candidates below the threshold are skipped; the next
    qualifying maximum is reported instead."""
    times = np.arange(7.0)
    trace = np.array([0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0])
    assert first_peak_time(times, trace, 0.05) == pytest.approx(1.0, abs=1e-12)
    assert first_peak_time(times, trace, 0.5) == pytest.approx(4.0, abs=1e-12)


def test_lowering_the_threshold_can_only_move_the_answer_earlier():
    """Docstring: lowering min_relative_height can only move the answer
    earlier or leave it unchanged, since it only admits extra candidates."""
    thresholds = [0.0, 1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.5]
    values = [peak_of(60001, min_relative_height=x) for x in thresholds]
    assert np.all(np.diff(values) >= -1e-12)


def test_raises_when_nothing_clears_the_threshold():
    """Docstring: ValueError if the only maxima are below
    min_relative_height * max(population)."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 5.0])
    with pytest.raises(ValueError):
        first_peak_time(times, trace, 1.0)


def test_raises_when_the_whole_trace_is_below_the_threshold():
    """Docstring: the same ValueError covers a trace whose interior maxima
    are all tiny compared with a later global maximum."""
    times = np.arange(9.0)
    trace = np.array([0.0, 1e-9, 0.0, 2e-9, 0.0, 1e-9, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        first_peak_time(times, trace, 1e-6)


@pytest.mark.parametrize("bad", [-0.1, -1e-16, 1.0000001, 2.0, np.nan, np.inf,
                                 -np.inf])
def test_threshold_out_of_range_raises(bad):
    """Docstring: ValueError if min_relative_height is outside [0, 1] or not
    finite."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        first_peak_time(times, trace, bad)


@pytest.mark.parametrize("bad", ["0.5", None, 0.5 + 0.0j, [0.5],
                                 np.array([0.5])])
def test_threshold_non_real_raises_typeerror(bad):
    """Docstring: TypeError if min_relative_height is not an instance of
    numbers.Real."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(TypeError):
        first_peak_time(times, trace, bad)


def test_threshold_accepts_integer_and_numpy_reals():
    """Docstring: any instance of numbers.Real in [0, 1]."""
    times = np.arange(5.0)
    trace = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    for value in [0, 1, np.float64(0.5), np.float32(0.5)]:
        assert first_peak_time(times, trace, value) == pytest.approx(1.0, abs=1e-12)


def test_rabi_anchor_is_threshold_independent():
    """Docstring: for the N = 2 uniform chain the threshold is irrelevant,
    because that trace has no underflow region."""
    times, trace = rabi_trace(601)
    for threshold in [0.0, 1e-6, 0.5, 1.0]:
        assert_allclose(first_peak_time(times, trace, threshold), np.pi / 2,
                        atol=1e-5)


def test_mirror_symmetry_holds_at_round_off_level():
    """Docstring: 'exactly mirror-symmetric' is exact only in exact
    arithmetic; the measured deviation is about 1e-16."""
    bar = time_averaged_populations(barrier_h(8, 16.0), localized_state(8, 0))
    assert np.max(np.abs(bar - bar[::-1])) < 1e-12
