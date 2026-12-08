"""Contract tests for :mod:`sim.double_well`."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sim.double_well import (
    HBAR2_OVER_2M_PROTON,
    coupling_from_splitting,
    double_well_spectrum,
    quartic_double_well,
    well_half_separation,
)

# The reference case every documented number refers to.
REF_VB = 500.0
REF_X0 = 0.375
REF_L = 2.0
REF_M = 4000


def splitting(barrier_height, n_points=REF_M, half_width=REF_L, x0=REF_X0,
              n_states=2):
    """E_1 - E_0 in meV for the given grid."""
    _, energies, _ = double_well_spectrum(
        barrier_height, x0, half_width, n_points, n_states=n_states
    )
    return energies[1] - energies[0]


@pytest.fixture(scope="module")
def reference_solution():
    """The documented reference case: V_b = 500, x0 = 0.375, L = 2, M = 4000."""
    return double_well_spectrum(REF_VB, REF_X0, REF_L, REF_M, n_states=4)


# --------------------------------------------------------------------------
# Module constant
# --------------------------------------------------------------------------

def test_proton_kinetic_constant():
    """Docstring DATA: HBAR2_OVER_2M_PROTON = 2.08 meV*Angstrom^2."""
    assert HBAR2_OVER_2M_PROTON == 2.08


# --------------------------------------------------------------------------
# well_half_separation
# --------------------------------------------------------------------------

def test_well_half_separation_reference_value():
    """Docstring: R_OO = 2.75 and r_OH = 1.0 Angstrom give x0 = 0.375."""
    assert well_half_separation(2.75, 1.0) == pytest.approx(0.375, abs=1e-15)


def test_well_half_separation_formula_and_type():
    """Docstring: x0 = (R_OO - 2 r_OH) / 2, a positive Python float."""
    out = well_half_separation(3.0, 1.0)
    assert isinstance(out, float)
    assert out == pytest.approx(0.5, abs=1e-15)
    assert out > 0.0


def test_well_half_separation_slopes():
    """Docstring: x0 grows with r_oo at slope 1/2 and shrinks with r_oh at
    slope -1."""
    base = well_half_separation(2.75, 1.0)
    assert well_half_separation(2.95, 1.0) - base == pytest.approx(0.1, abs=1e-12)
    assert well_half_separation(2.75, 1.1) - base == pytest.approx(-0.1, abs=1e-12)


def test_well_half_separation_accepts_integers():
    """Docstring: any instance of numbers.Real."""
    assert well_half_separation(4, 1) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("r_oo, r_oh", [(2.0, 1.0), (1.5, 1.0), (2.0, 1.5)])
def test_well_half_separation_raises_when_minima_merge(r_oo, r_oh):
    """Docstring: ValueError if r_oo <= 2 r_oh, where x0 <= 0 and the double
    well has collapsed to a single well."""
    with pytest.raises(ValueError):
        well_half_separation(r_oo, r_oh)


@pytest.mark.parametrize("r_oo, r_oh", [(0.0, 1.0), (-2.0, 1.0), (3.0, 0.0),
                                        (3.0, -1.0), (np.nan, 1.0), (3.0, np.inf)])
def test_well_half_separation_raises_on_bad_values(r_oo, r_oh):
    """Docstring: ValueError if either argument is not finite or not positive."""
    with pytest.raises(ValueError):
        well_half_separation(r_oo, r_oh)


@pytest.mark.parametrize("bad", ["2.75", None, 2.75 + 0j, [2.75]])
def test_well_half_separation_raises_typeerror(bad):
    """Docstring: TypeError if either argument is not a numbers.Real."""
    with pytest.raises(TypeError):
        well_half_separation(bad, 1.0)
    with pytest.raises(TypeError):
        well_half_separation(2.75, bad)


# --------------------------------------------------------------------------
# quartic_double_well
# --------------------------------------------------------------------------

def test_potential_vanishes_exactly_at_the_minima():
    """Docstring: V(+/- x0) == 0 exactly."""
    v = quartic_double_well(np.array([-REF_X0, REF_X0]), REF_VB, REF_X0)
    assert v[0] == 0.0
    assert v[1] == 0.0


def test_potential_equals_the_barrier_height_at_the_origin():
    """Docstring: V(0) == V_b."""
    assert float(quartic_double_well(np.array(0.0), REF_VB, REF_X0)) == REF_VB


def test_potential_is_even():
    """Docstring: V(-x) == V(x). Checked on an exactly antisymmetric grid, so
    the equality can be asserted bitwise."""
    positive = np.arange(1, 101) * 0.015
    x = np.concatenate([-positive[::-1], [0.0], positive])
    assert np.array_equal(x, -x[::-1])
    v = quartic_double_well(x, REF_VB, REF_X0)
    assert np.array_equal(v, v[::-1])


def test_potential_is_non_negative():
    """Docstring: V is non-negative everywhere."""
    x = np.linspace(-3.0, 3.0, 501)
    assert np.all(quartic_double_well(x, REF_VB, REF_X0) >= 0.0)


def test_potential_has_two_minima_and_one_interior_maximum():
    """Docstring: for V_b > 0 there are exactly two minima at +/- x0 and one
    interior maximum at 0."""
    x = np.linspace(-1.0, 1.0, 2001)
    v = quartic_double_well(x, REF_VB, REF_X0)
    interior = v[1:-1]
    is_min = (interior < v[:-2]) & (interior < v[2:])
    is_max = (interior > v[:-2]) & (interior > v[2:])
    assert is_min.sum() == 2
    assert is_max.sum() == 1
    assert_allclose(np.abs(x[1:-1][is_min]), REF_X0, atol=2e-3)
    assert_allclose(x[1:-1][is_max], [0.0], atol=2e-3)


def test_potential_strictly_increases_beyond_the_minimum():
    """Docstring: strictly increasing for x > x0 and unbounded."""
    x = np.linspace(REF_X0, 5.0, 300)
    v = quartic_double_well(x, REF_VB, REF_X0)
    assert np.all(np.diff(v) > 0.0)
    assert v[-1] > 1e5


def test_potential_is_identically_zero_for_zero_barrier():
    """Docstring: for barrier_height == 0 it is identically zero."""
    x = np.linspace(-2.0, 2.0, 101)
    assert np.all(quartic_double_well(x, 0.0, REF_X0) == 0.0)


@pytest.mark.parametrize("shape", [(), (1,), (7,), (3, 4)])
def test_potential_shape_and_dtype(shape):
    """Docstring: float64 with the same shape as x, 0-d for scalar x."""
    x = np.zeros(shape)
    v = quartic_double_well(x, REF_VB, REF_X0)
    assert v.shape == shape
    assert v.dtype == np.float64


def test_potential_accepts_integer_x():
    """Docstring: any real dtype, integer arrays accepted."""
    assert_allclose(quartic_double_well(np.array([0, 1]), 100.0, 1.0),
                    [100.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_potential_raises_on_non_finite_x(bad):
    """Docstring: ValueError if x contains nan or inf."""
    with pytest.raises(ValueError):
        quartic_double_well(np.array([0.0, bad]), REF_VB, REF_X0)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_potential_raises_on_bad_barrier_height(bad):
    """Docstring: ValueError if barrier_height is negative or not finite."""
    with pytest.raises(ValueError):
        quartic_double_well(np.array([0.0]), bad, REF_X0)


@pytest.mark.parametrize("bad", [0.0, -0.5, np.nan, np.inf])
def test_potential_raises_on_bad_half_separation(bad):
    """Docstring: ValueError if half_separation is not finite or not positive."""
    with pytest.raises(ValueError):
        quartic_double_well(np.array([0.0]), REF_VB, bad)


def test_potential_raises_typeerror_on_complex_x():
    """Docstring: TypeError if any argument is complex."""
    with pytest.raises(TypeError):
        quartic_double_well(np.array([0.0 + 0.0j]), REF_VB, REF_X0)


@pytest.mark.parametrize("bad", ["500", None, 500 + 0j, [500.0]])
def test_potential_raises_typeerror_on_non_real_scalars(bad):
    """Docstring: TypeError if the scalars are not instances of numbers.Real."""
    with pytest.raises(TypeError):
        quartic_double_well(np.array([0.0]), bad, REF_X0)
    with pytest.raises(TypeError):
        quartic_double_well(np.array([0.0]), REF_VB, bad)


# --------------------------------------------------------------------------
# double_well_spectrum: grid and return structure
# --------------------------------------------------------------------------

def test_spectrum_return_shapes_and_dtypes(reference_solution):
    """Docstring: x is (M,), energies (n_states,), wavefunctions (M, n_states)."""
    x, energies, psi = reference_solution
    assert x.shape == (REF_M,)
    assert energies.shape == (4,)
    assert psi.shape == (REF_M, 4)
    assert x.dtype == np.float64
    assert energies.dtype == np.float64
    assert psi.dtype == np.float64


def test_grid_definition(reference_solution):
    """Docstring: x_i = -L + i dx for i = 1..M with dx = 2L/(M+1); the grid is
    strictly ascending, symmetric about zero and excludes the walls."""
    x, _, _ = reference_solution
    dx = 2.0 * REF_L / (REF_M + 1)
    expected = -REF_L + dx * np.arange(1, REF_M + 1)
    assert_allclose(x, expected, atol=1e-12)
    assert np.all(np.diff(x) > 0.0)
    assert_allclose(x, -x[::-1], atol=1e-12)
    assert np.all(np.abs(x) < REF_L)


def test_default_number_of_states():
    """Docstring: n_states defaults to 4."""
    _, energies, psi = double_well_spectrum(REF_VB, REF_X0, REF_L, 400)
    assert energies.shape == (4,)
    assert psi.shape == (400, 4)


def test_energies_are_ascending(reference_solution):
    """Docstring: eigenvalues in ascending order."""
    _, energies, _ = reference_solution
    assert np.all(np.diff(energies) > 0.0)


def test_wavefunctions_are_normalized(reference_solution):
    """Docstring: sum(psi**2) * dx == 1 for every column."""
    x, _, psi = reference_solution
    dx = x[1] - x[0]
    assert_allclose(np.sum(psi**2, axis=0) * dx, np.ones(4), atol=1e-12)


def test_wavefunction_sign_convention(reference_solution):
    """Docstring: the sign is fixed by requiring the entry of largest
    magnitude to be positive."""
    _, _, psi = reference_solution
    for n in range(psi.shape[1]):
        column = psi[:, n]
        assert column[np.argmax(np.abs(column))] > 0.0


def test_wavefunctions_are_orthonormal(reference_solution):
    """Eigenvectors of a symmetric matrix are orthogonal; with the documented
    normalization the overlap matrix is the identity."""
    x, _, psi = reference_solution
    dx = x[1] - x[0]
    assert_allclose(psi.T @ psi * dx, np.eye(4), atol=1e-10)


# --------------------------------------------------------------------------
# double_well_spectrum: physics of the reference case
# --------------------------------------------------------------------------

def test_reference_energies(reference_solution):
    """Docstring: the reference case gives E = (163.164, 164.141, 428.729) meV."""
    _, energies, _ = reference_solution
    assert_allclose(energies[:3], [163.164, 164.141, 428.729], atol=5e-3)


def test_doublet_lies_below_the_barrier_top(reference_solution):
    """Docstring: E_0 < E_1 < V_b."""
    _, energies, _ = reference_solution
    assert energies[0] < energies[1] < REF_VB


def test_doublet_is_well_separated_from_the_next_level(reference_solution):
    """Docstring: (E_2 - E_1) / (E_1 - E_0) is about 271 for the reference
    case, i.e. E_2 - E_1 >> E_1 - E_0."""
    _, energies, _ = reference_solution
    ratio = (energies[2] - energies[1]) / (energies[1] - energies[0])
    assert ratio == pytest.approx(271.0, rel=0.02)
    assert ratio > 100.0


def test_ground_state_is_even_and_first_excited_is_odd(reference_solution):
    """Docstring: psi_0[::-1] equals psi_0 and psi_1[::-1] equals -psi_1, to
    an absolute tolerance near 1e-8 (limited by the near-degeneracy)."""
    _, _, psi = reference_solution
    assert_allclose(psi[::-1, 0], psi[:, 0], atol=1e-8)
    assert_allclose(psi[::-1, 1], -psi[:, 1], atol=1e-8)


def test_localized_combinations_sit_in_opposite_wells(reference_solution):
    """Docstring: (psi_0 +/- psi_1)/sqrt(2) are localized in opposite wells
    with centroids +/- 0.3465 Angstrom, of magnitude below x0."""
    x, _, psi = reference_solution
    dx = x[1] - x[0]
    right = (psi[:, 0] + psi[:, 1]) / np.sqrt(2.0)
    left = (psi[:, 0] - psi[:, 1]) / np.sqrt(2.0)
    centroid_r = np.sum(x * right**2) * dx
    centroid_l = np.sum(x * left**2) * dx
    assert_allclose(abs(centroid_r), 0.3465, atol=1e-3)
    assert_allclose(centroid_r, -centroid_l, atol=1e-8)
    assert centroid_r * centroid_l < 0.0
    assert abs(centroid_r) < REF_X0


def test_localized_combinations_are_normalized(reference_solution):
    """The symmetric and antisymmetric combinations stay normalized."""
    x, _, psi = reference_solution
    dx = x[1] - x[0]
    for combo in [(psi[:, 0] + psi[:, 1]) / np.sqrt(2.0),
                  (psi[:, 0] - psi[:, 1]) / np.sqrt(2.0)]:
        assert_allclose(np.sum(combo**2) * dx, 1.0, atol=1e-10)


# --------------------------------------------------------------------------
# double_well_spectrum: convergence and limits
# --------------------------------------------------------------------------

def test_grid_convergence_of_the_splitting():
    """Docstring: Delta moves by less than 0.05 percent between M = 1000 and
    M = 4000, and the error ratio between successive doublings is 4 to
    within 20 percent."""
    d1000 = splitting(REF_VB, 1000)
    d2000 = splitting(REF_VB, 2000)
    d4000 = splitting(REF_VB, 4000)
    assert abs(d4000 - d1000) / d4000 < 5e-4
    ratio = (d1000 - d2000) / (d2000 - d4000)
    assert 3.2 < ratio < 4.8


def test_splitting_converged_value():
    """Docstring: the converged splitting for the reference case is about
    0.97660 meV."""
    assert splitting(REF_VB, 4000) == pytest.approx(0.97660, abs=1e-4)


def test_domain_independence_at_fixed_step():
    """Docstring: at fixed dx = 1e-3 Angstrom, L = 1.5, 2.0 and 3.0 give the
    same Delta to better than 1e-8 meV."""
    values = [
        splitting(REF_VB, n_points=int(round(2 * half / 1e-3)) - 1, half_width=half)
        for half in [1.5, 2.0, 3.0]
    ]
    assert abs(values[1] - values[0]) < 1e-8
    assert abs(values[2] - values[1]) < 1e-8


def test_particle_in_a_box_limit():
    """Docstring: for barrier_height = 0 the levels approach
    (n+1)^2 pi^2 kappa / (2L)^2 to better than 1e-6 relative at L = 2.0 and
    M = 4000, lying slightly below the exact values."""
    _, energies, _ = double_well_spectrum(0.0, REF_X0, REF_L, REF_M, n_states=4)
    n = np.arange(4)
    exact = (n + 1) ** 2 * np.pi**2 * HBAR2_OVER_2M_PROTON / (2.0 * REF_L) ** 2
    assert_allclose(energies, exact, rtol=1e-6)
    assert np.all(energies < exact)


def test_particle_in_a_box_limit_scales_with_kappa():
    """The box levels are proportional to kappa = hbar^2 / 2m."""
    _, e1, _ = double_well_spectrum(0.0, REF_X0, REF_L, 2000, n_states=2,
                                    hbar2_over_2m=1.0)
    _, e2, _ = double_well_spectrum(0.0, REF_X0, REF_L, 2000, n_states=2,
                                    hbar2_over_2m=2.0)
    assert_allclose(e2, 2.0 * e1, rtol=1e-12)


@pytest.mark.parametrize(
    "barrier, expected", [(500.0, 9.8e-1), (1000.0, 7.0e-2), (3000.0, 5.4e-5)]
)
def test_splitting_shrinks_with_barrier_height(barrier, expected):
    """Docstring: Delta falls exponentially with V_b: 9.8e-1 meV at 500,
    7.0e-2 at 1000, 5.4e-5 at 3000, for x0 = 0.375 and L = 2.0."""
    assert splitting(barrier) == pytest.approx(expected, rel=0.03)


def test_splitting_is_monotonically_decreasing_in_the_barrier():
    """Docstring: tall barriers push Delta down exponentially."""
    values = [splitting(v) for v in [500.0, 1000.0, 3000.0, 5000.0]]
    assert np.all(np.diff(values) < 0.0)
    assert values[-1] == pytest.approx(3.2e-7, rel=0.2)


@pytest.mark.parametrize("n_states", [2, 3, 4, 6])
def test_collapsed_regime_raises_rather_than_returning_zero(n_states):
    """Docstring: by V_b = 10000 meV the splitting is exactly 0.0 for every
    n_states, and coupling_from_splitting then raises ValueError rather than
    returning zero, so the failure is loud."""
    _, energies, _ = double_well_spectrum(
        10000.0, REF_X0, REF_L, REF_M, n_states=n_states
    )
    assert energies[1] - energies[0] == 0.0
    with pytest.raises(ValueError):
        coupling_from_splitting(energies)


def test_noise_regime_splitting_depends_on_how_many_states_are_requested():
    """Docstring: beyond roughly V_b = 3000 the returned splitting is pure
    numerical noise that must not be pinned by a test. At V_b = 8000 it still
    depends on n_states, because the eigensolver's bisection takes a different
    path. Asserting that it VARIES is the portable fact; asserting any one
    magnitude is not."""
    values = [splitting(8000.0, n_states=k) for k in [2, 3, 4, 6]]
    assert len(set(values)) > 1
    assert all(v >= 0.0 for v in values)
    # Whatever the noise is, it is orders of magnitude below the last
    # resolved splitting (5.4e-5 meV at V_b = 3000).
    assert max(values) < 1e-3 * splitting(3000.0)


@pytest.mark.parametrize("n_states", [2, 3, 4, 6])
def test_resolved_regime_is_insensitive_to_n_states(n_states):
    """Docstring: V_b = 5000 is the last quoted value with one or two
    meaningful digits (3.2e-7 meV); unlike the noise regime it does not swing
    with n_states."""
    assert splitting(5000.0, n_states=n_states) == pytest.approx(3.2e-7, rel=0.1)


def test_resolved_regime_spread_across_n_states_is_small():
    """Cross-check of the previous test: at V_b = 5000 the spread across
    n_states is a few percent, not a factor."""
    values = [splitting(5000.0, n_states=k) for k in [2, 3, 4, 6]]
    assert (max(values) - min(values)) / min(values) < 0.05


# --------------------------------------------------------------------------
# double_well_spectrum: raises
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_spectrum_raises_on_bad_barrier_height(bad):
    """Docstring: ValueError if barrier_height is negative or not finite."""
    with pytest.raises(ValueError):
        double_well_spectrum(bad, REF_X0, REF_L, 100)


@pytest.mark.parametrize("bad", [0.0, -0.5, np.nan, np.inf])
def test_spectrum_raises_on_bad_half_separation(bad):
    """Docstring: ValueError if half_separation is not positive or finite."""
    with pytest.raises(ValueError):
        double_well_spectrum(REF_VB, bad, REF_L, 100)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_spectrum_raises_on_bad_domain_half_width(bad):
    """Docstring: ValueError if domain_half_width is not positive or finite."""
    with pytest.raises(ValueError):
        double_well_spectrum(REF_VB, REF_X0, bad, 100)


@pytest.mark.parametrize("bad", [0.0, -2.08, np.nan, np.inf])
def test_spectrum_raises_on_bad_kappa(bad):
    """Docstring: ValueError if hbar2_over_2m is not positive or finite."""
    with pytest.raises(ValueError):
        double_well_spectrum(REF_VB, REF_X0, REF_L, 100, hbar2_over_2m=bad)


@pytest.mark.parametrize("m, n_states", [(0, 1), (-5, 1), (3, 4), (10, 11)])
def test_spectrum_raises_when_n_points_too_small(m, n_states):
    """Docstring: ValueError if n_points or n_states is out of range
    (1 <= n_states <= n_points)."""
    with pytest.raises(ValueError):
        double_well_spectrum(REF_VB, REF_X0, REF_L, m, n_states=n_states)


@pytest.mark.parametrize("bad", [0, -1])
def test_spectrum_raises_on_bad_n_states(bad):
    """Docstring: ValueError if n_states < 1."""
    with pytest.raises(ValueError):
        double_well_spectrum(REF_VB, REF_X0, REF_L, 100, n_states=bad)


@pytest.mark.parametrize("bad", [100.0, "100", None, 100 + 0j])
def test_spectrum_raises_typeerror_on_non_integral_counts(bad):
    """Docstring: TypeError if the integer arguments are not instances of
    numbers.Integral."""
    with pytest.raises(TypeError):
        double_well_spectrum(REF_VB, REF_X0, REF_L, bad)
    with pytest.raises(TypeError):
        double_well_spectrum(REF_VB, REF_X0, REF_L, 100, n_states=bad)


@pytest.mark.parametrize("bad", ["500", None, 500 + 0j, [500.0]])
def test_spectrum_raises_typeerror_on_non_real_floats(bad):
    """Docstring: TypeError if the float arguments are not instances of
    numbers.Real."""
    with pytest.raises(TypeError):
        double_well_spectrum(bad, REF_X0, REF_L, 100)
    with pytest.raises(TypeError):
        double_well_spectrum(REF_VB, bad, REF_L, 100)
    with pytest.raises(TypeError):
        double_well_spectrum(REF_VB, REF_X0, bad, 100)
    with pytest.raises(TypeError):
        double_well_spectrum(REF_VB, REF_X0, REF_L, 100, hbar2_over_2m=bad)


def test_spectrum_accepts_numpy_integer_counts():
    """Docstring: any instance of numbers.Integral is accepted."""
    _, energies, _ = double_well_spectrum(
        REF_VB, REF_X0, REF_L, np.int64(200), n_states=np.int32(2)
    )
    assert energies.shape == (2,)


def test_spectrum_allows_n_states_equal_to_n_points():
    """Docstring: 1 <= n_states <= n_points is the valid range."""
    _, energies, psi = double_well_spectrum(REF_VB, REF_X0, REF_L, 5, n_states=5)
    assert energies.shape == (5,)
    assert psi.shape == (5, 5)


# --------------------------------------------------------------------------
# coupling_from_splitting
# --------------------------------------------------------------------------

def test_coupling_is_half_the_first_gap():
    """Docstring: t = (E_1 - E_0) / 2, using only the first two entries."""
    energies = np.array([10.0, 11.0, 50.0, 90.0])
    out = coupling_from_splitting(energies)
    assert isinstance(out, float)
    assert out == pytest.approx(0.5, abs=1e-15)


def test_coupling_reference_value(reference_solution):
    """Docstring: the reference splitting 0.97660 meV gives t = 0.4883 meV."""
    _, energies, _ = reference_solution
    assert coupling_from_splitting(energies) == pytest.approx(0.4883, abs=5e-4)


def test_coupling_is_invariant_under_a_constant_shift():
    """Docstring: unaffected by adding a constant to every level."""
    energies = np.array([163.164, 164.141, 428.729])
    assert coupling_from_splitting(energies + 1000.0) == pytest.approx(
        coupling_from_splitting(energies), rel=1e-12
    )


def test_coupling_reproduces_the_two_level_splitting(reference_solution):
    """Docstring: feeding t back into the two-site chain reproduces the same
    splitting, eigenvalues -t and +t."""
    from sim.hamiltonian import chain_hamiltonian

    _, energies, _ = reference_solution
    t = coupling_from_splitting(energies)
    eigenvalues = np.linalg.eigvalsh(chain_hamiltonian(np.zeros(2)) * t)
    assert_allclose(eigenvalues, [-t, t], atol=1e-12)
    assert_allclose(eigenvalues[1] - eigenvalues[0], energies[1] - energies[0],
                    rtol=1e-12)


def test_coupling_is_positive():
    """Docstring: returns a positive float."""
    assert coupling_from_splitting(np.array([0.0, 2.0])) > 0.0


def test_coupling_accepts_exactly_two_entries():
    """Docstring: shape (n,) with n >= 2; only the first two are used."""
    assert coupling_from_splitting(np.array([1.0, 3.0])) == pytest.approx(1.0)


def test_coupling_accepts_integer_dtype():
    """Ascending integer levels are real and finite."""
    assert coupling_from_splitting(np.array([0, 4])) == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.zeros((1, 3))])
def test_coupling_raises_on_non_1d(bad):
    """Docstring: ValueError if energies is not one-dimensional."""
    with pytest.raises(ValueError):
        coupling_from_splitting(bad)


@pytest.mark.parametrize("bad", [np.array([]), np.array([1.0])])
def test_coupling_raises_on_too_few_entries(bad):
    """Docstring: ValueError if energies has fewer than two entries."""
    with pytest.raises(ValueError):
        coupling_from_splitting(bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_coupling_raises_on_non_finite(bad):
    """Docstring: ValueError if energies contains nan or inf."""
    with pytest.raises(ValueError):
        coupling_from_splitting(np.array([0.0, bad]))


@pytest.mark.parametrize("energies", [np.array([1.0, 1.0]), np.array([2.0, 1.0]),
                                      np.array([0.0, -1.0, 5.0])])
def test_coupling_raises_on_non_ascending_doublet(energies):
    """Docstring: ValueError if energies[1] <= energies[0], i.e. not ascending
    or a degenerate doublet the grid failed to resolve."""
    with pytest.raises(ValueError):
        coupling_from_splitting(energies)


def test_coupling_raises_typeerror_on_complex():
    """Docstring: TypeError if energies is complex."""
    with pytest.raises(TypeError):
        coupling_from_splitting(np.array([0.0 + 0.0j, 1.0 + 0.0j]))
