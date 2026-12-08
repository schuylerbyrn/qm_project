"""Contract tests for :mod:`sim.barrier`."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sim.barrier import barrier_center, dipole_barrier_profile


# --------------------------------------------------------------------------
# barrier_center
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8, 20])
def test_center_is_float_and_equals_half_n_minus_one(n):
    """Docstring: returns the float centre (N - 1) / 2 on the 0-indexed axis."""
    c = barrier_center(n)
    assert isinstance(c, float)
    assert_allclose(c, (n - 1) / 2, atol=0.0)


@pytest.mark.parametrize("n", [1, 3, 5, 9])
def test_center_integer_valued_for_odd_n(n):
    """Docstring: integer-valued float for odd N (a site sits at the centre)."""
    c = barrier_center(n)
    assert c == math.floor(c)


@pytest.mark.parametrize("n", [2, 4, 8, 20])
def test_center_half_integer_for_even_n(n):
    """Docstring: half-integer for even N (centre lies between two sites)."""
    c = barrier_center(n)
    assert c - math.floor(c) == 0.5


def test_far_side_sites_for_eight_site_wire():
    """Docstring: for N = 8 the far side (j > centre) is 0-indexed sites 4-7."""
    c = barrier_center(8)
    far = [j for j in range(8) if j > c]
    assert far == [4, 5, 6, 7]


@pytest.mark.parametrize("n", [4, 8, 20])
def test_far_side_is_upper_half_for_even_n(n):
    """Docstring: for even N the far side is the upper N / 2 sites."""
    c = barrier_center(n)
    far = [j for j in range(n) if j > c]
    assert far == list(range(n // 2, n))


@pytest.mark.parametrize("n", [3, 5, 9])
def test_far_side_excludes_central_site_for_odd_n(n):
    """Docstring: for odd N the far side is the upper (N-1)/2 sites; the
    central site belongs to neither side."""
    c = barrier_center(n)
    far = [j for j in range(n) if j > c]
    near = [j for j in range(n) if j < c]
    assert len(far) == (n - 1) // 2
    assert len(near) == (n - 1) // 2
    assert int(c) not in far and int(c) not in near


@pytest.mark.parametrize("bad", [0, -1, -7])
def test_center_raises_on_too_few_sites(bad):
    """Docstring: ValueError if n_sites < 1."""
    with pytest.raises(ValueError):
        barrier_center(bad)


@pytest.mark.parametrize("bad", [3.0, 2.5, "4", None])
def test_center_raises_on_non_integer(bad):
    """Docstring: TypeError if n_sites is not an integer."""
    with pytest.raises(TypeError):
        barrier_center(bad)


# --------------------------------------------------------------------------
# dipole_barrier_profile: shape and exact invariants
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 4, 5, 8, 9, 20])
@pytest.mark.parametrize("b", [0.5, 1.0, 3.0])
def test_profile_shape_and_dtype(n, b):
    """Docstring: returns shape (N,) float64."""
    f = dipole_barrier_profile(n, b)
    assert isinstance(f, np.ndarray)
    assert f.shape == (n,)
    assert f.dtype == np.float64


@pytest.mark.parametrize("n", [3, 4, 5, 8, 9, 20])
@pytest.mark.parametrize("b", [0.1, 0.5, 1.0, 2.0, 10.0])
def test_endpoints_exactly_zero(n, b):
    """Docstring: endpoints vanish exactly, f[0] == f[N - 1] == 0.0."""
    f = dipole_barrier_profile(n, b)
    assert f[0] == 0.0
    assert f[-1] == 0.0


@pytest.mark.parametrize("n", [3, 4, 5, 8, 9, 20])
@pytest.mark.parametrize("b", [0.1, 0.5, 1.0, 2.0, 10.0])
def test_maximum_exactly_one(n, b):
    """Docstring: the maximum is exactly 1.0."""
    f = dipole_barrier_profile(n, b)
    assert f.max() == 1.0


@pytest.mark.parametrize("n", [3, 4, 5, 8, 9, 20])
@pytest.mark.parametrize("b", [0.1, 1.0, 10.0])
def test_values_within_unit_interval(n, b):
    """Docstring: values lie in [0, 1]."""
    f = dipole_barrier_profile(n, b)
    assert np.all(f >= 0.0)
    assert np.all(f <= 1.0)


@pytest.mark.parametrize("n", [3, 4, 5, 8, 9, 20])
@pytest.mark.parametrize("b", [0.1, 1.0, 10.0])
def test_mirror_symmetry(n, b):
    """Docstring: f[j] == f[N - 1 - j]."""
    f = dipole_barrier_profile(n, b)
    assert_allclose(f, f[::-1], atol=1e-15, rtol=0.0)


@pytest.mark.parametrize("n", [5, 7, 9, 21])
@pytest.mark.parametrize("b", [0.2, 1.0, 5.0])
def test_single_central_maximum_for_odd_n(n, b):
    """Docstring: for odd N the maximum is attained at the single central site."""
    f = dipole_barrier_profile(n, b)
    c = int(barrier_center(n))
    assert f[c] == 1.0
    assert np.count_nonzero(f == f.max()) == 1


@pytest.mark.parametrize("n", [4, 6, 8, 20])
@pytest.mark.parametrize("b", [0.2, 1.0, 5.0])
def test_two_equal_central_maxima_for_even_n(n, b):
    """Docstring: for even N the maximum is attained at both central sites."""
    f = dipole_barrier_profile(n, b)
    lo, hi = n // 2 - 1, n // 2
    assert f[lo] == 1.0
    assert f[hi] == 1.0
    assert np.count_nonzero(f == 1.0) == 2


@pytest.mark.parametrize("n", [3, 4, 5, 8, 9, 20])
@pytest.mark.parametrize("b", [0.2, 1.0, 5.0])
def test_strictly_monotone_from_each_end(n, b):
    """Docstring: strictly increasing over sites 0..floor(c) and strictly
    decreasing over sites ceil(c)..N-1."""
    f = dipole_barrier_profile(n, b)
    c = barrier_center(n)
    rising = f[: math.floor(c) + 1]
    falling = f[math.ceil(c):]
    assert np.all(np.diff(rising) > 0.0)
    assert np.all(np.diff(falling) < 0.0)


# --------------------------------------------------------------------------
# dipole_barrier_profile: the documented formula and its b limits
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 4, 8, 9])
@pytest.mark.parametrize("b", [0.3, 1.0, 4.0])
def test_matches_documented_formula(n, b):
    """Docstring: f(j) = (g(j) - g(0)) / (max_k g(k) - g(0)) with
    g(j) = 1 / ((j - c)^2 + b^2)."""
    c = barrier_center(n)
    g = 1.0 / ((np.arange(n) - c) ** 2 + b**2)
    expected = (g - g[0]) / (g.max() - g[0])
    assert_allclose(dipole_barrier_profile(n, b), expected, atol=1e-12)


def test_small_b_gives_a_narrow_peak():
    """Docstring: small b gives a narrow peak (interior sites far from the
    centre are pushed toward zero while the peak stays at 1)."""
    f = dipole_barrier_profile(9, 0.01)
    assert f[4] == 1.0
    assert np.all(f[:4] < 1e-3)


def test_large_b_gives_a_nearly_flat_profile():
    """Docstring: large b gives a nearly flat profile; the limiting shape is
    b-independent, so two very large b give the same profile."""
    f1 = dipole_barrier_profile(9, 1e3)
    f2 = dipole_barrier_profile(9, 1e4)
    assert_allclose(f1, f2, atol=1e-4)


@pytest.mark.parametrize("n", [8, 9])
def test_large_b_limiting_shape_is_the_parabola(n):
    """From the documented g and normalization, b -> infinity gives
    f(j) -> (c^2 - (j - c)^2) / (c^2 - r_min^2) with r_min the smallest
    site-to-centre distance."""
    c = barrier_center(n)
    r = np.arange(n) - c
    limit = (c**2 - r**2) / (c**2 - np.min(r**2))
    assert_allclose(dipole_barrier_profile(n, 1e5), limit, atol=1e-6)


def test_interior_value_grows_with_b():
    """Docstring: larger b broadens the barrier, so a site next to the end
    carries more of the (unit-normalized) barrier."""
    values = [dipole_barrier_profile(9, b)[1] for b in [0.25, 0.5, 1.0, 2.0, 8.0]]
    assert np.all(np.diff(values) > 0.0)


def test_minimum_chain_length_profile():
    """N = 3 is the documented minimum: ends zero, centre one."""
    f = dipole_barrier_profile(3, 1.0)
    assert_allclose(f, [0.0, 1.0, 0.0], atol=0.0)


# --------------------------------------------------------------------------
# dipole_barrier_profile: raises
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [2, 1, 0, -1])
def test_profile_raises_on_too_few_sites(bad):
    """Docstring: ValueError if n_sites < 3."""
    with pytest.raises(ValueError):
        dipole_barrier_profile(bad, 1.0)


@pytest.mark.parametrize("bad", [5.0, 4.5, "6", None])
def test_profile_raises_on_non_integer_n_sites(bad):
    """Docstring: TypeError if n_sites is not an integer."""
    with pytest.raises(TypeError):
        dipole_barrier_profile(bad, 1.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, -0.5])
def test_profile_raises_on_non_positive_b(bad):
    """Docstring: ValueError if b is not strictly positive."""
    with pytest.raises(ValueError):
        dipole_barrier_profile(5, bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_profile_raises_on_non_finite_b(bad):
    """Docstring: ValueError if b is not finite."""
    with pytest.raises(ValueError):
        dipole_barrier_profile(5, bad)


@pytest.mark.parametrize("bad", [1.0 + 2.0j, 1j])
def test_profile_raises_on_complex_b(bad):
    """Docstring: TypeError if b is not a real number."""
    with pytest.raises(TypeError):
        dipole_barrier_profile(5, bad)


def test_profile_accepts_integer_b():
    """An int is a real number, so b = 2 must be accepted."""
    assert_allclose(
        dipole_barrier_profile(7, 2), dipole_barrier_profile(7, 2.0), atol=0.0
    )
