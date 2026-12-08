"""Contract tests for :mod:`sim.propagate`."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sim.barrier import dipole_barrier_profile
from sim.hamiltonian import chain_hamiltonian, uniform_chain_spectrum
from sim.propagate import (
    NORM_TOLERANCE,
    SYMMETRY_TOLERANCE,
    localized_state,
    propagate,
    site_populations,
)


def uniform_h(n):
    """Uniform (zero site-energy) chain Hamiltonian."""
    return chain_hamiltonian(np.zeros(n))


def barrier_h(n, delta, b):
    """Barrier chain Hamiltonian with site energies delta * f."""
    return chain_hamiltonian(delta * dipole_barrier_profile(n, b))


# --------------------------------------------------------------------------
# Module constants
# --------------------------------------------------------------------------

def test_documented_tolerances_are_importable_constants():
    """Docstring DATA: SYMMETRY_TOLERANCE and NORM_TOLERANCE are module
    constants, both documented as 1e-10."""
    assert SYMMETRY_TOLERANCE == 1e-10
    assert NORM_TOLERANCE == 1e-10


# --------------------------------------------------------------------------
# localized_state
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_localized_state_shape_and_dtype(n):
    """Docstring: shape (N,), dtype complex128."""
    psi = localized_state(n, 0)
    assert psi.shape == (n,)
    assert psi.dtype == np.complex128


@pytest.mark.parametrize("n, site", [(1, 0), (2, 0), (2, 1), (8, 0), (8, 7), (8, 3)])
def test_localized_state_exact_entries(n, site):
    """Docstring: result[site] == 1+0j exactly, every other entry exactly 0+0j."""
    psi = localized_state(n, site)
    expected = np.zeros(n, dtype=np.complex128)
    expected[site] = 1.0 + 0.0j
    assert np.array_equal(psi, expected)


@pytest.mark.parametrize("n, site", [(1, 0), (5, 2), (8, 7)])
def test_localized_state_unit_norm(n, site):
    """Docstring: the result has unit norm."""
    assert_allclose(np.vdot(localized_state(n, site), localized_state(n, site)).real,
                    1.0, atol=0.0)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_localized_states_form_an_orthonormal_basis(n):
    """Docstring: the N states for site = 0..N-1 form the orthonormal site basis."""
    basis = np.array([localized_state(n, j) for j in range(n)])
    assert_allclose(basis.conj() @ basis.T, np.eye(n), atol=0.0)


@pytest.mark.parametrize("n, site", [(5, 2), (3, 0)])
def test_localized_state_populations(n, site):
    """Docstring: site_populations of it is one on site and zero elsewhere."""
    p = site_populations(localized_state(n, site))
    expected = np.zeros(n)
    expected[site] = 1.0
    assert_allclose(p, expected, atol=0.0)


def test_localized_state_accepts_numpy_and_bool_integers():
    """Docstring: NumPy integer scalars and bool are accepted (numbers.Integral)."""
    assert np.array_equal(localized_state(np.int64(3), np.int32(2)),
                          localized_state(3, 2))
    assert np.array_equal(localized_state(2, True), localized_state(2, 1))
    assert np.array_equal(localized_state(True, False), localized_state(1, 0))


@pytest.mark.parametrize("n", [0, -1])
def test_localized_state_raises_on_too_few_sites(n):
    """Docstring: ValueError if n_sites < 1."""
    with pytest.raises(ValueError):
        localized_state(n, 0)


@pytest.mark.parametrize("n, site", [(5, 5), (5, 6), (1, 1), (5, -1), (5, -5)])
def test_localized_state_raises_on_out_of_range_site(n, site):
    """Docstring: ValueError if site is outside [0, n_sites - 1]; negative
    values are rejected rather than wrapped around."""
    with pytest.raises(ValueError):
        localized_state(n, site)


@pytest.mark.parametrize("bad", [3.0, np.float64(3.0), "3", None, [3]])
def test_localized_state_raises_typeerror_on_non_integral(bad):
    """Docstring: TypeError if n_sites or site is not a numbers.Integral."""
    with pytest.raises(TypeError):
        localized_state(bad, 0)
    with pytest.raises(TypeError):
        localized_state(5, bad)


# --------------------------------------------------------------------------
# propagate: return shape and basic structure
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 8])
@pytest.mark.parametrize("m", [1, 2, 7])
def test_propagate_shape_and_dtype(n, m):
    """Docstring: returns shape (M, N), dtype complex128."""
    out = propagate(uniform_h(n), localized_state(n, 0), np.linspace(0.0, 1.0, m))
    assert out.shape == (m, n)
    assert out.dtype == np.complex128


def test_propagate_at_zero_reproduces_the_initial_state_itself():
    """Docstring: propagate(H, psi_0, [0.0]) reproduces psi_0 itself, not
    merely up to a phase, to floating-point round-off."""
    n = 8
    psi0 = localized_state(n, 0)
    out = propagate(uniform_h(n), psi0, np.array([0.0]))
    assert_allclose(out[0], psi0, atol=1e-14)


def test_propagate_at_zero_is_not_merely_proportional_for_a_spread_state():
    """The t=0 claim is stronger than equality up to a global phase: a state
    with several nonzero components must come back with every component
    unchanged, including its phase."""
    n = 5
    psi0 = np.array([0.5, 0.5j, 0.5, -0.5j, 0.0], dtype=complex)
    out = propagate(barrier_h(n, 3.0, 1.0), psi0, np.array([0.0]))
    assert_allclose(out[0], psi0, atol=1e-14)
    assert_allclose(out[0].imag, psi0.imag, atol=1e-14)


@pytest.mark.parametrize("n, delta", [(8, 0.0), (8, 5.0), (7, -2.0), (3, 1.0)])
def test_norm_conserved_at_all_times(n, delta):
    """Docstring / README: every row has norm one to about 1e-12, at
    arbitrary times including large and negative ones."""
    h = barrier_h(n, delta, 1.5) if delta else uniform_h(n)
    times = np.array([-500.0, -3.7, 0.0, 0.25, 12.0, 1000.0])
    norms = np.sum(np.abs(propagate(h, localized_state(n, 0), times)) ** 2, axis=1)
    assert_allclose(norms, np.ones(len(times)), atol=1e-12)


def test_repeated_times_give_identical_rows():
    """Docstring: repeated values give identical rows."""
    n = 6
    out = propagate(uniform_h(n), localized_state(n, 0), np.array([2.5, 2.5, 2.5]))
    assert np.array_equal(out[0], out[1])
    assert np.array_equal(out[0], out[2])


def test_unsorted_and_nonuniform_times_are_order_independent():
    """Docstring: times need be neither sorted nor uniformly spaced; row k
    corresponds to times[k]."""
    n = 7
    times = np.array([3.3, -1.0, 0.0, 10.5, 0.25])
    psi0 = localized_state(n, 0)
    out = propagate(uniform_h(n), psi0, times)
    order = np.argsort(times)
    out_sorted = propagate(uniform_h(n), psi0, times[order])
    assert_allclose(out[order], out_sorted, atol=1e-14)


# --------------------------------------------------------------------------
# propagate: phase convention and physics
# --------------------------------------------------------------------------

def test_phase_convention_on_a_one_site_hamiltonian():
    """Docstring: the convention is exp(-i E t); for positive E and positive t
    the phase rotates clockwise (negative imaginary part)."""
    energy = 2.0
    times = np.array([0.5, 1.0])
    out = propagate(np.array([[energy]]), np.array([1.0 + 0.0j]), times)
    assert_allclose(out[:, 0], np.exp(-1j * energy * times), atol=1e-14)
    assert out[0, 0].imag < 0.0


@pytest.mark.parametrize("n", [2, 3, 8])
def test_eigenstate_acquires_exp_minus_i_e_t(n):
    """Docstring: an eigenstate of energy E evolves as exp(-i E t) psi_0."""
    h = uniform_h(n)
    energies, vectors = np.linalg.eigh(h)
    times = np.array([0.3, 1.7, -2.4])
    for idx in range(n):
        psi0 = vectors[:, idx].astype(complex)
        out = propagate(h, psi0, times)
        expected = np.exp(-1j * energies[idx] * times)[:, None] * psi0
        assert_allclose(out, expected, atol=1e-13)


@pytest.mark.parametrize("n", [3, 8])
def test_eigenstate_populations_are_constant(n):
    """Docstring: an eigenstate's site populations are constant in time."""
    h = barrier_h(n, 4.0, 1.0)
    _, vectors = np.linalg.eigh(h)
    psi0 = vectors[:, 1].astype(complex)
    pops = site_populations(propagate(h, psi0, np.array([0.0, 1.0, 9.0, -5.0])))
    assert_allclose(pops, np.repeat(pops[:1], 4, axis=0), atol=1e-12)


@pytest.mark.parametrize("n", [3, 5, 8])
def test_time_reversal_is_complex_conjugation(n):
    """Docstring: for real H and real psi_0, psi(-t) == conj(psi(t))."""
    h = barrier_h(n, 2.5, 1.2)
    psi0 = localized_state(n, 0)
    times = np.array([0.4, 2.0, 7.5])
    forward = propagate(h, psi0, times)
    backward = propagate(h, psi0, -times)
    assert_allclose(backward, np.conj(forward), atol=1e-13)


def test_time_reversal_on_the_two_site_chain():
    """Docstring: psi(-t) == conj(psi(t)) for real H and real psi_0."""
    h = uniform_h(2)
    times = np.array([0.4, 2.0, 7.5])
    assert_allclose(
        propagate(h, localized_state(2, 0), -times),
        np.conj(propagate(h, localized_state(2, 0), times)),
        atol=1e-13,
    )


def test_linearity():
    """Docstring: propagating a psi + b phi gives a psi(t) + b phi(t)."""
    n = 6
    h = barrier_h(n, 3.0, 1.0)
    times = np.array([0.0, 1.3, 4.2])
    psi = localized_state(n, 0)
    phi = localized_state(n, 3)
    a = b = 1.0 / np.sqrt(2.0)
    combined = propagate(h, a * psi + b * phi, times)
    separate = a * propagate(h, psi, times) + b * propagate(h, phi, times)
    assert_allclose(combined, separate, atol=1e-13)


@pytest.mark.parametrize("t1, t2", [(1.0, 2.0), (3.5, -1.25), (-2.0, -4.0)])
def test_group_property(t1, t2):
    """Docstring: evolving to t1 then propagating that state by t2 gives
    psi(t1 + t2)."""
    n = 7
    h = barrier_h(n, 2.0, 1.5)
    psi0 = localized_state(n, 0)
    intermediate = propagate(h, psi0, np.array([t1]))[0]
    two_step = propagate(h, intermediate, np.array([t2]))[0]
    one_step = propagate(h, psi0, np.array([t1 + t2]))[0]
    assert_allclose(two_step, one_step, atol=1e-12)


def test_n_two_rabi_closed_form():
    """Docstring / README: for H = [[0, -1], [-1, 0]] and psi_0 = (1, 0),
    psi(t) = (cos t, i sin t); the site-1 amplitude is +i sin t."""
    h = uniform_h(2)
    assert np.array_equal(h, np.array([[0.0, -1.0], [-1.0, 0.0]]))
    times = np.array([0.0, 0.3, 1.0, np.pi / 2, 2.0, -0.7])
    out = propagate(h, localized_state(2, 0), times)
    assert_allclose(out[:, 0], np.cos(times) + 0.0j, atol=1e-14)
    assert_allclose(out[:, 1], 1j * np.sin(times), atol=1e-14)


def test_n_two_rabi_imaginary_sign_is_positive_for_small_positive_t():
    """Docstring: the amplitude on site 1 is positive imaginary for small
    positive t (a sign error here would reverse time)."""
    out = propagate(uniform_h(2), localized_state(2, 0), np.array([0.05]))
    assert out[0, 1].real == pytest.approx(0.0, abs=1e-14)
    assert out[0, 1].imag > 0.0


def test_n_two_rabi_populations_and_period():
    """Docstring: populations are (cos^2 t, sin^2 t) with period pi."""
    times = np.array([0.0, 0.4, 1.1, np.pi / 2, 2.6])
    out = propagate(uniform_h(2), localized_state(2, 0), times)
    pops = site_populations(out)
    assert_allclose(pops[:, 0], np.cos(times) ** 2, atol=1e-14)
    assert_allclose(pops[:, 1], np.sin(times) ** 2, atol=1e-14)
    shifted = site_populations(
        propagate(uniform_h(2), localized_state(2, 0), times + np.pi)
    )
    assert_allclose(shifted, pops, atol=1e-13)


def test_n_two_full_transfer_at_half_pi():
    """Rabi: at t = pi/2 the proton has moved completely to site 1."""
    out = propagate(uniform_h(2), localized_state(2, 0), np.array([np.pi / 2]))
    assert_allclose(site_populations(out)[0], [0.0, 1.0], atol=1e-14)


@pytest.mark.parametrize("n", [2, 3, 5, 8, 12])
def test_matches_analytic_uniform_chain_dynamics(n):
    """README: at delta = 0 the numerics match the analytic uniform chain.
    psi_j(t) = sum_n v_n(0) v_n(j) exp(-i E_n t) from uniform_chain_spectrum."""
    energies, vectors = uniform_chain_spectrum(n)
    times = np.array([0.0, 0.37, 1.0, 4.5, 20.0, -3.1])
    numeric = propagate(uniform_h(n), localized_state(n, 0), times)
    phases = np.exp(-1j * np.outer(times, energies))
    analytic = (phases * vectors[0, :]) @ vectors.T
    assert_allclose(numeric, analytic, atol=1e-12)


def test_single_site_chain_is_stationary():
    """N = 1: the only state is an eigenstate of H = [[0]], so it is constant."""
    out = propagate(uniform_h(1), localized_state(1, 0), np.array([0.0, 5.0, -5.0]))
    assert_allclose(out, np.ones((3, 1), dtype=complex), atol=1e-14)


def test_mirror_symmetry_of_populations_on_a_symmetric_chain():
    """Physics: the uniform chain is mirror-symmetric, so starting at site 0
    gives the mirror image of starting at site N-1."""
    n = 8
    times = np.array([0.5, 3.0, 11.0])
    left = site_populations(propagate(uniform_h(n), localized_state(n, 0), times))
    right = site_populations(
        propagate(uniform_h(n), localized_state(n, n - 1), times)
    )
    assert_allclose(left, right[:, ::-1], atol=1e-12)


def test_barrier_suppresses_far_side_population():
    """Physics: a tall mid-chain barrier reduces the probability reaching the
    far half relative to the uniform chain (README's proton-exclusion idea)."""
    n = 8
    times = np.linspace(0.0, 60.0, 601)
    psi0 = localized_state(n, 0)
    far_uniform = site_populations(
        propagate(uniform_h(n), psi0, times)
    )[:, 4:].sum(axis=1).mean()
    far_barrier = site_populations(
        propagate(barrier_h(n, 20.0, 1.0), psi0, times)
    )[:, 4:].sum(axis=1).mean()
    assert far_barrier < far_uniform


# --------------------------------------------------------------------------
# propagate: raises
# --------------------------------------------------------------------------

def test_symmetry_tolerance_boundary_inside_is_accepted():
    """Docstring: the matrix is accepted while max |H - H.T| <= 1e-10."""
    h = uniform_h(4)
    h[0, 1] += 0.9 * SYMMETRY_TOLERANCE
    out = propagate(h, localized_state(4, 0), np.array([1.0]))
    assert out.shape == (1, 4)


def test_symmetry_tolerance_boundary_outside_raises():
    """Docstring: rejected with ValueError once max |H - H.T| exceeds 1e-10."""
    h = uniform_h(4)
    h[0, 1] += 100.0 * SYMMETRY_TOLERANCE
    with pytest.raises(ValueError):
        propagate(h, localized_state(4, 0), np.array([1.0]))


def test_grossly_asymmetric_hamiltonian_raises():
    """Docstring: non-symmetric Hamiltonians are rejected."""
    h = np.array([[0.0, 1.0], [-1.0, 0.0]])
    with pytest.raises(ValueError):
        propagate(h, localized_state(2, 0), np.array([0.5]))


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((2, 2, 2))])
def test_hamiltonian_not_two_dimensional_raises(bad):
    """Docstring: ValueError if hamiltonian is not two-dimensional."""
    with pytest.raises(ValueError):
        propagate(bad, localized_state(2, 0), np.array([0.5]))


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (1, 4)])
def test_hamiltonian_not_square_raises(shape):
    """Docstring: ValueError if hamiltonian is not square."""
    with pytest.raises(ValueError):
        propagate(np.zeros(shape), localized_state(shape[0], 0), np.array([0.5]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_hamiltonian_raises(bad):
    """Docstring: ValueError if any input contains nan or inf."""
    h = uniform_h(3)
    h[1, 1] = bad
    with pytest.raises(ValueError):
        propagate(h, localized_state(3, 0), np.array([0.5]))


def test_complex_hamiltonian_raises_typeerror():
    """Docstring: TypeError if hamiltonian is complex."""
    with pytest.raises(TypeError):
        propagate(uniform_h(3).astype(complex), localized_state(3, 0),
                  np.array([0.5]))


def test_complex_times_raises_typeerror():
    """Docstring: TypeError if times is complex."""
    with pytest.raises(TypeError):
        propagate(uniform_h(3), localized_state(3, 0),
                  np.array([0.5 + 0.0j, 1.0 + 0.0j]))


def test_unconvertible_hamiltonian_entries_raise_typeerror():
    """Docstring: TypeError if an input holds entries NumPy cannot convert."""
    h = np.array([[object(), 1.0], [1.0, object()]], dtype=object)
    with pytest.raises(TypeError):
        propagate(h, localized_state(2, 0), np.array([0.5]))


@pytest.mark.parametrize("bad", [np.zeros((2, 2), dtype=complex), np.zeros((2, 2, 2))])
def test_initial_state_not_one_dimensional_raises(bad):
    """Docstring: ValueError if initial_state is not one-dimensional."""
    with pytest.raises(ValueError):
        propagate(uniform_h(2), bad, np.array([0.5]))


@pytest.mark.parametrize("m", [1, 3, 5])
def test_initial_state_length_mismatch_raises(m):
    """Docstring: ValueError if the state length differs from N."""
    with pytest.raises(ValueError):
        propagate(uniform_h(4), localized_state(m, 0), np.array([0.5]))


@pytest.mark.parametrize("scale", [2.0, 0.5, 1.0 + 1e-6, 0.0])
def test_unnormalized_initial_state_raises_rather_than_renormalizing(scale):
    """Docstring: the call is rejected unless the squared norm is within 1e-10
    of one; the state is never renormalized silently."""
    psi = scale * localized_state(3, 0)
    with pytest.raises(ValueError):
        propagate(uniform_h(3), psi, np.array([0.5]))


def test_norm_tolerance_boundary_inside_is_accepted():
    """Docstring: accepted while |sum |psi_j|^2 - 1| <= 1e-10."""
    psi = np.sqrt(1.0 + 0.5 * NORM_TOLERANCE) * localized_state(3, 0)
    out = propagate(uniform_h(3), psi, np.array([0.5]))
    assert out.shape == (1, 3)


def test_norm_tolerance_boundary_outside_raises():
    """Docstring: rejected once the squared norm differs from one by more
    than 1e-10."""
    psi = np.sqrt(1.0 + 1000.0 * NORM_TOLERANCE) * localized_state(3, 0)
    with pytest.raises(ValueError):
        propagate(uniform_h(3), psi, np.array([0.5]))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_initial_state_raises(bad):
    """Docstring: ValueError if any input contains nan or inf."""
    psi = np.array([bad, 0.0, 0.0], dtype=complex)
    with pytest.raises(ValueError):
        propagate(uniform_h(3), psi, np.array([0.5]))


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.zeros((1, 1, 1))])
def test_times_not_one_dimensional_raises(bad):
    """Docstring: ValueError if times is not one-dimensional."""
    with pytest.raises(ValueError):
        propagate(uniform_h(3), localized_state(3, 0), bad)


def test_empty_times_raises():
    """Docstring: ValueError if times is empty (M >= 1)."""
    with pytest.raises(ValueError):
        propagate(uniform_h(3), localized_state(3, 0), np.array([]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_times_raises(bad):
    """Docstring: ValueError if any input contains nan or inf."""
    with pytest.raises(ValueError):
        propagate(uniform_h(3), localized_state(3, 0), np.array([0.0, bad]))


def test_complex_initial_state_is_allowed():
    """Docstring: initial_state may be real or complex."""
    psi = np.array([1.0, 1.0j, 0.0]) / np.sqrt(2.0)
    out = propagate(uniform_h(3), psi, np.array([0.0, 1.0]))
    assert out.dtype == np.complex128
    assert_allclose(out[0], psi, atol=1e-14)


def test_real_initial_state_is_allowed():
    """Docstring: a real (float) initial state is accepted."""
    psi = np.array([1.0, 0.0, 0.0])
    out = propagate(uniform_h(3), psi, np.array([1.0]))
    assert out.dtype == np.complex128


# --------------------------------------------------------------------------
# Revision 3: documented dtype acceptance (no integer-division surprise)
# --------------------------------------------------------------------------

def test_integer_initial_state_matches_its_float_equivalent():
    """Docstring: any dtype convertible to complex128 is accepted, including
    integer arrays such as numpy.array([1, 0, 0]); conversion happens before
    any arithmetic."""
    times = np.array([0.0, 0.3, 2.0])
    out_int = propagate(uniform_h(3), np.array([1, 0, 0]), times)
    out_float = propagate(uniform_h(3), np.array([1.0, 0.0, 0.0]), times)
    assert out_int.dtype == np.complex128
    assert_allclose(out_int, out_float, atol=0.0)


def test_integer_times_match_their_float_equivalent():
    """Docstring: integer times such as numpy.arange(100) are converted before
    any arithmetic and suffer no integer-division or dtype surprise."""
    psi0 = localized_state(4, 0)
    out_int = propagate(uniform_h(4), psi0, np.arange(5))
    out_float = propagate(uniform_h(4), psi0, np.arange(5).astype(float))
    assert out_int.dtype == np.complex128
    assert_allclose(out_int, out_float, atol=0.0)


def test_integer_hamiltonian_matches_its_float_equivalent():
    """Docstring: any real dtype convertible to float64 is accepted for the
    hamiltonian, including integer arrays."""
    h_int = np.array([[0, -1], [-1, 0]])
    times = np.array([0.0, 0.7, 1.9])
    out_int = propagate(h_int, localized_state(2, 0), times)
    out_float = propagate(uniform_h(2), localized_state(2, 0), times)
    assert out_int.dtype == np.complex128
    assert_allclose(out_int, out_float, atol=0.0)


# --------------------------------------------------------------------------
# site_populations
# --------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(1,), (5,), (1, 3), (4, 7)])
def test_site_populations_shape_and_dtype(shape):
    """Docstring: same shape as the input, dtype float64."""
    rng = np.random.default_rng(10)
    states = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    p = site_populations(states)
    assert p.shape == shape
    assert p.dtype == np.float64


def test_site_populations_values():
    """Docstring: P_j = |psi_j|^2."""
    states = np.array([3.0 + 4.0j, -1.0, 0.0, 0.5j])
    assert_allclose(site_populations(states), [25.0, 1.0, 0.0, 0.25], atol=1e-14)


def test_site_populations_non_negative():
    """Docstring: populations are non-negative."""
    rng = np.random.default_rng(11)
    states = rng.normal(size=(6, 9)) + 1j * rng.normal(size=(6, 9))
    assert np.all(site_populations(states) >= 0.0)


def test_site_populations_rows_sum_to_one_for_propagated_states():
    """Docstring: for normalized states each row sums to one to about 1e-12."""
    n = 8
    out = propagate(barrier_h(n, 6.0, 1.0), localized_state(n, 0),
                    np.array([0.0, 1.5, 30.0, -8.0]))
    assert_allclose(site_populations(out).sum(axis=1), np.ones(4), atol=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.7, np.pi, -2.3])
def test_site_populations_global_phase_invariance(alpha):
    """Docstring: site_populations(exp(i a) psi) == site_populations(psi)."""
    rng = np.random.default_rng(12)
    psi = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    assert_allclose(site_populations(np.exp(1j * alpha) * psi),
                    site_populations(psi), atol=1e-14)


def test_site_populations_conjugation_invariance():
    """Docstring: site_populations(conj(psi)) == site_populations(psi)."""
    rng = np.random.default_rng(13)
    psi = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert_allclose(site_populations(np.conj(psi)), site_populations(psi), atol=0.0)


def test_site_populations_accepts_real_input():
    """Docstring: states may be real or complex."""
    assert_allclose(site_populations(np.array([0.6, -0.8])), [0.36, 0.64], atol=1e-14)


@pytest.mark.parametrize("bad", [np.zeros((2, 2, 2)), np.array(1.0)])
def test_site_populations_raises_on_wrong_dimensionality(bad):
    """Docstring: ValueError if states is not one- or two-dimensional."""
    with pytest.raises(ValueError):
        site_populations(bad)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (3, 0)])
def test_site_populations_raises_on_zero_length_axis(shape):
    """Docstring: ValueError if states has a zero-length axis."""
    with pytest.raises(ValueError):
        site_populations(np.zeros(shape))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_site_populations_raises_on_non_finite(bad):
    """Docstring: ValueError if states contains nan or inf."""
    with pytest.raises(ValueError):
        site_populations(np.array([0.0, bad, 1.0]))
