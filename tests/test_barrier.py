"""Contract tests for :mod:`sim.barrier`."""

import math
from decimal import Decimal
from fractions import Fraction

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


# --------------------------------------------------------------------------
# Revision 2: the large-b parabola as a contract
# --------------------------------------------------------------------------

def documented_parabola(n_sites):
    """The documented b -> infinity limit, with r_min = 0 for odd N and 1/2
    for even N."""
    c = barrier_center(n_sites)
    r = np.arange(n_sites) - c
    r_min = 0.0 if n_sites % 2 else 0.5
    return (c**2 - r**2) / (c**2 - r_min**2)


def max_parabola_deviation(n_sites, b):
    """Max absolute deviation of the profile from the documented parabola."""
    return np.max(np.abs(dipole_barrier_profile(n_sites, b) - documented_parabola(n_sites)))


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_parabola_limit_tolerance_at_b_100(n):
    """Docstring: for N <= 8 the max absolute deviation from the limiting
    parabola is below 3e-4 at b = 100."""
    assert max_parabola_deviation(n, 100.0) < 3e-4


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_parabola_limit_tolerance_at_b_1000(n):
    """Docstring: for N <= 8 the max absolute deviation from the limiting
    parabola is below 3e-6 at b = 1000."""
    assert max_parabola_deviation(n, 1000.0) < 3e-6


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_tighter_1e_minus_6_tolerance_really_fails_at_b_100(n):
    """Cross-check of the stated accuracy: for chains with more than two
    distinct site-centre distances the deviation at b = 100 exceeds 1e-6, so
    3e-4 (not 1e-6) is the right tolerance there."""
    assert max_parabola_deviation(n, 100.0) > 1e-6


@pytest.mark.parametrize("n", [3, 4])
def test_shortest_chains_equal_the_parabola_exactly(n):
    """From the documented formula: with only two distinct |j - c| values the
    endpoint-zero / max-one normalization fixes the profile for every b, so
    N = 3 and N = 4 sit exactly on the limiting parabola."""
    for b in [0.1, 1.0, 100.0]:
        assert max_parabola_deviation(n, b) == 0.0


@pytest.mark.parametrize("n", [5, 6, 8])
def test_parabola_deviation_scales_as_b_to_the_minus_two(n):
    """Docstring: the deviation from the parabola scales as O(b^-2)."""
    ratio = max_parabola_deviation(n, 100.0) / max_parabola_deviation(n, 1000.0)
    assert 50.0 < ratio < 200.0


@pytest.mark.parametrize("n", [4, 6, 8])
def test_even_n_limit_uses_r_min_one_half(n):
    """Docstring: r_min = 1/2 for even N. The r_min = 0 variant is a
    materially different curve, so the parity split is a real constraint."""
    c = barrier_center(n)
    r = np.arange(n) - c
    wrong = (c**2 - r**2) / c**2
    f = dipole_barrier_profile(n, 1000.0)
    assert np.max(np.abs(f - wrong)) > 1e-3


@pytest.mark.parametrize("n", [3, 5, 7])
def test_odd_n_limit_uses_r_min_zero(n):
    """Docstring: r_min = 0 for odd N, so the limit peaks at exactly 1 at the
    central site."""
    limit = documented_parabola(n)
    assert_allclose(limit[int(barrier_center(n))], 1.0, atol=0.0)
    assert_allclose(dipole_barrier_profile(n, 1000.0), limit, atol=3e-6)


# --------------------------------------------------------------------------
# Revision 2: Integral n_sites and Real b
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n", [np.int64(7), np.int32(7), np.int16(7), np.uint8(7), int(7)]
)
def test_center_accepts_integral_types(n):
    """Docstring: Python int and NumPy integer scalars are accepted."""
    assert_allclose(barrier_center(n), 3.0, atol=0.0)


def test_center_accepts_bool_true():
    """Docstring: bool is accepted, counting as 0 or 1; True means N = 1."""
    assert_allclose(barrier_center(True), 0.0, atol=0.0)


def test_center_bool_false_raises_valueerror():
    """Docstring: False counts as N = 0, and N < 1 is a ValueError."""
    with pytest.raises(ValueError):
        barrier_center(False)


@pytest.mark.parametrize(
    "bad",
    [3.0, np.float64(3.0), np.float32(3.0), Decimal(3), "3", None, [3], np.array([3])],
)
def test_center_rejects_non_integral_types(bad):
    """Docstring: TypeError if n_sites is not an instance of numbers.Integral."""
    with pytest.raises(TypeError):
        barrier_center(bad)


@pytest.mark.parametrize("n", [np.int64(7), np.int32(7), np.uint8(7), int(7)])
def test_profile_accepts_integral_n_sites(n):
    """Docstring: the accepted integer types are those of barrier_center."""
    f = dipole_barrier_profile(n, 1.0)
    assert f.shape == (7,)
    assert f.max() == 1.0


def test_profile_bool_n_sites_is_below_the_minimum():
    """Docstring: bool counts as 0 or 1, both below the minimum of 3."""
    with pytest.raises(ValueError):
        dipole_barrier_profile(True, 1.0)
    with pytest.raises(ValueError):
        dipole_barrier_profile(False, 1.0)


@pytest.mark.parametrize(
    "bad", [5.0, np.float64(5.0), Decimal(5), "5", None, [5], np.array([5])]
)
def test_profile_rejects_non_integral_n_sites(bad):
    """Docstring: TypeError if n_sites is not an instance of numbers.Integral."""
    with pytest.raises(TypeError):
        dipole_barrier_profile(bad, 1.0)


@pytest.mark.parametrize(
    "b", [np.float32(2.0), np.float64(2.0), np.int64(2), np.uint8(2)]
)
def test_profile_accepts_real_numpy_scalar_b(b):
    """Docstring: b may be a real NumPy scalar."""
    assert_allclose(
        dipole_barrier_profile(7, b), dipole_barrier_profile(7, 2.0), atol=1e-7
    )


@pytest.mark.parametrize(
    "bad", ["2.0", "b", None, 1 + 2j, 2 + 0j, np.complex128(2), [2.0], Decimal("2.0")]
)
def test_profile_rejects_non_real_b(bad):
    """Docstring: TypeError if b is not an instance of numbers.Real; this
    covers strings (even numeric ones), None, and complex values."""
    with pytest.raises(TypeError):
        dipole_barrier_profile(7, bad)


# --------------------------------------------------------------------------
# Revision 3: Fraction b, and the exact-parabola claim for N = 3 and N = 4
# --------------------------------------------------------------------------

@pytest.mark.parametrize("frac", [Fraction(3, 2), Fraction(1, 4), Fraction(2, 1)])
def test_profile_accepts_fraction_b(frac):
    """Docstring: b must be an instance of numbers.Real, explicitly including
    fractions.Fraction."""
    f = dipole_barrier_profile(7, frac)
    assert_allclose(f, dipole_barrier_profile(7, float(frac)), atol=1e-15)
    assert f[0] == 0.0
    assert f.max() == 1.0


def test_fraction_b_obeys_the_usual_invariants():
    """A Fraction b must give a profile satisfying every documented invariant."""
    f = dipole_barrier_profile(8, Fraction(3, 2))
    assert f[0] == 0.0 and f[-1] == 0.0
    assert f.max() == 1.0
    assert_allclose(f, f[::-1], atol=1e-15)
    assert np.all(np.diff(f[:4]) > 0.0)


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize(
    "b", [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 100.0, 1e6, Fraction(1, 3)]
)
def test_short_chains_equal_the_parabola_exactly_at_every_b(n, b):
    """Docstring: for N = 3 and N = 4 the profile equals the limiting parabola
    exactly at every b (deviation 0.0), because only two distinct |j - c|
    values occur."""
    assert max_parabola_deviation(n, b) == 0.0
