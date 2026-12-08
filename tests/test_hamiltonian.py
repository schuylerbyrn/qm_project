"""Contract tests for :mod:`sim.hamiltonian`."""

import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sim.hamiltonian import chain_hamiltonian, uniform_chain_spectrum

COMPLEX_WARNING = getattr(
    getattr(np, "exceptions", np), "ComplexWarning", Warning
)


# --------------------------------------------------------------------------
# chain_hamiltonian: structure
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 20])
def test_shape_and_dtype(n):
    """Returns an (N, N) float64 matrix."""
    h = chain_hamiltonian(np.zeros(n))
    assert isinstance(h, np.ndarray)
    assert h.shape == (n, n)
    assert h.dtype == np.float64


@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_exactly_symmetric(n):
    """Docstring: the result is exactly symmetric, H == H.T."""
    rng = np.random.default_rng(0)
    h = chain_hamiltonian(rng.normal(size=n))
    assert np.array_equal(h, h.T)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
def test_diagonal_equals_input(n):
    """Docstring: H[i, i] == site_energies[i]."""
    rng = np.random.default_rng(1)
    eps = rng.normal(size=n)
    h = chain_hamiltonian(eps)
    assert np.array_equal(np.diag(h), eps)


@pytest.mark.parametrize("n", [2, 3, 8])
def test_offdiagonals_exactly_minus_one(n):
    """Docstring: H[i, i+1] == H[i+1, i] == -1.0 exactly."""
    h = chain_hamiltonian(np.arange(n, dtype=float))
    assert np.array_equal(np.diag(h, 1), -np.ones(n - 1))
    assert np.array_equal(np.diag(h, -1), -np.ones(n - 1))


@pytest.mark.parametrize("n", [3, 5, 8])
def test_tridiagonal_rest_exactly_zero(n):
    """Docstring: entries with |i - j| > 1 are exactly 0.0."""
    h = chain_hamiltonian(np.linspace(-1.0, 1.0, n))
    i, j = np.indices((n, n))
    assert np.all(h[np.abs(i - j) > 1] == 0.0)


def test_single_site():
    """Docstring: N = 1 returns the 1x1 matrix [[eps_0]]."""
    assert np.array_equal(chain_hamiltonian(np.array([0.7])), np.array([[0.7]]))


def test_open_chain_no_wraparound():
    """Docstring: the chain is open; site N-1 is not coupled to site 0."""
    n = 6
    h = chain_hamiltonian(np.zeros(n))
    assert h[0, n - 1] == 0.0
    assert h[n - 1, 0] == 0.0


def test_negative_site_energies_allowed():
    """Docstring: any finite real values are allowed (attractive wells)."""
    eps = np.array([-3.0, -0.5, -2.25])
    h = chain_hamiltonian(eps)
    assert np.array_equal(np.diag(h), eps)


def test_accepts_array_like_of_reals():
    """Docstring: array-likes of real numbers are accepted and cast to float."""
    h = chain_hamiltonian([0, 1, 2])
    assert h.dtype == np.float64
    assert_allclose(np.diag(h), [0.0, 1.0, 2.0], atol=0.0)


def test_accepts_integer_array():
    """Integer arrays are real array-likes and must be converted to float."""
    h = chain_hamiltonian(np.array([1, -1, 0]))
    assert h.dtype == np.float64


# --------------------------------------------------------------------------
# chain_hamiltonian: physics
# --------------------------------------------------------------------------

def test_two_level_rabi_eigenvalues():
    """Docstring: N = 2 with zero site energies has eigenvalues -1, +1."""
    energies = np.linalg.eigvalsh(chain_hamiltonian(np.zeros(2)))
    assert_allclose(energies, [-1.0, 1.0], atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 15])
def test_zero_site_energies_match_analytic_eigenvalues(n):
    """Docstring: with zero site energies the spectrum is uniform_chain_spectrum's."""
    numeric = np.linalg.eigvalsh(chain_hamiltonian(np.zeros(n)))
    analytic, _ = uniform_chain_spectrum(n)
    assert_allclose(numeric, analytic, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("n", [2, 3, 4, 8, 15])
def test_zero_site_energies_match_analytic_eigenvectors_up_to_sign(n):
    """Docstring: eigenvectors agree with the analytic ones up to a sign per column."""
    _, v_num = np.linalg.eigh(chain_hamiltonian(np.zeros(n)))
    _, v_ana = uniform_chain_spectrum(n)
    signs = np.sign(np.sum(v_num * v_ana, axis=0))
    assert_allclose(v_num * signs, v_ana, atol=1e-12)


@pytest.mark.parametrize("n", [2, 5, 8])
def test_analytic_vectors_are_eigenvectors_of_the_matrix(n):
    """Docstring: chain_hamiltonian(zeros) @ V equals V * energies."""
    h = chain_hamiltonian(np.zeros(n))
    energies, v = uniform_chain_spectrum(n)
    assert_allclose(h @ v, v * energies, atol=1e-12)


@pytest.mark.parametrize("n", [1, 3, 7])
def test_constant_shift_shifts_spectrum(n):
    """Docstring: adding c to every site energy shifts the spectrum by c."""
    rng = np.random.default_rng(2)
    eps = rng.normal(size=n)
    c = 1.75
    e0, v0 = np.linalg.eigh(chain_hamiltonian(eps))
    e1, v1 = np.linalg.eigh(chain_hamiltonian(eps + c))
    assert_allclose(e1, e0 + c, atol=1e-12)
    signs = np.sign(np.sum(v0 * v1, axis=0))
    assert_allclose(v1 * signs, v0, atol=1e-10)


def test_is_hermitian_so_eigh_reconstructs_the_matrix():
    """Hermiticity: eigh of a random-site-energy chain reconstructs H."""
    rng = np.random.default_rng(3)
    h = chain_hamiltonian(rng.normal(size=9))
    w, v = np.linalg.eigh(h)
    assert_allclose(v @ np.diag(w) @ v.T, h, atol=1e-12)


# --------------------------------------------------------------------------
# chain_hamiltonian: raises
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 2)),
        np.zeros((1, 3)),
        np.zeros((2, 2, 2)),
    ],
)
def test_raises_on_non_1d(bad):
    """Docstring: ValueError if site_energies is not one-dimensional."""
    with pytest.raises(ValueError):
        chain_hamiltonian(bad)


def test_raises_on_empty():
    """Docstring: ValueError if site_energies has length zero."""
    with pytest.raises(ValueError):
        chain_hamiltonian(np.array([]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_raises_on_non_finite(bad):
    """Docstring: ValueError if site_energies contains nan or inf."""
    with pytest.raises(ValueError):
        chain_hamiltonian(np.array([0.0, bad, 0.0]))


def test_raises_on_unparseable_strings():
    """Docstring: ValueError for entries that cannot be parsed as real numbers."""
    with pytest.raises(ValueError):
        chain_hamiltonian(np.array(["a", "b"]))


def test_raises_typeerror_on_complex():
    """Docstring: TypeError if site_energies holds complex entries."""
    with pytest.raises(TypeError):
        chain_hamiltonian(np.array([0.0 + 1.0j, 1.0 + 0.0j]))


# --------------------------------------------------------------------------
# uniform_chain_spectrum
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 8, 20])
def test_spectrum_shapes_and_dtypes(n):
    """Docstring: energies (N,) float64, eigenvectors (N, N) float64."""
    energies, v = uniform_chain_spectrum(n)
    assert energies.shape == (n,)
    assert v.shape == (n, n)
    assert energies.dtype == np.float64
    assert v.dtype == np.float64


@pytest.mark.parametrize("n", [2, 3, 8, 20])
def test_energies_strictly_ascending(n):
    """Docstring: eigenvalues sorted in strictly ascending order."""
    energies, _ = uniform_chain_spectrum(n)
    assert np.all(np.diff(energies) > 0.0)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 20])
def test_energies_inside_open_interval(n):
    """Docstring: eigenvalues lie in the open interval (-2, 2)."""
    energies, _ = uniform_chain_spectrum(n)
    assert np.all(energies > -2.0)
    assert np.all(energies < 2.0)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 15])
def test_closed_form_values(n):
    """Docstring: E_n = -2 cos(pi (n + 1) / (N + 1))."""
    energies, _ = uniform_chain_spectrum(n)
    expected = -2.0 * np.cos(np.pi * (np.arange(n) + 1) / (n + 1))
    assert_allclose(energies, expected, atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 15])
def test_closed_form_eigenvectors(n):
    """Docstring: v_n(j) = sqrt(2/(N+1)) sin(pi (n+1)(j+1)/(N+1))."""
    _, v = uniform_chain_spectrum(n)
    idx = np.arange(n)
    expected = np.sqrt(2.0 / (n + 1)) * np.sin(
        np.pi * np.outer(idx + 1, idx + 1) / (n + 1)
    )
    assert_allclose(v, expected, atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 20])
def test_spectrum_symmetric_about_zero(n):
    """Docstring: energies[n] == -energies[N - 1 - n]."""
    energies, _ = uniform_chain_spectrum(n)
    assert_allclose(energies, -energies[::-1], atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 20])
def test_eigenvectors_orthonormal(n):
    """Docstring: V.T @ V is the identity."""
    _, v = uniform_chain_spectrum(n)
    assert_allclose(v.T @ v, np.eye(n), atol=1e-13)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 20])
def test_phase_convention_first_row_positive(n):
    """Docstring: the sine formula gives eigenvectors[0, n] > 0 for every n."""
    _, v = uniform_chain_spectrum(n)
    assert np.all(v[0, :] > 0.0)


def test_single_site_spectrum():
    """Docstring: N = 1 gives the single eigenvalue 0."""
    energies, v = uniform_chain_spectrum(1)
    assert_allclose(energies, [0.0], atol=1e-14)
    assert_allclose(np.abs(v), [[1.0]], atol=1e-14)


def test_two_site_spectrum():
    """Docstring: N = 2 gives (-1, +1), the Rabi splitting 2t."""
    energies, _ = uniform_chain_spectrum(2)
    assert_allclose(energies, [-1.0, 1.0], atol=1e-14)


@pytest.mark.parametrize("bad", [0, -1, -10])
def test_spectrum_raises_on_too_few_sites(bad):
    """Docstring: ValueError if n_sites < 1."""
    with pytest.raises(ValueError):
        uniform_chain_spectrum(bad)


@pytest.mark.parametrize("bad", [3.0, 2.5, "4", None])
def test_spectrum_raises_on_non_integer(bad):
    """Docstring: TypeError if n_sites is not an integer."""
    with pytest.raises(TypeError):
        uniform_chain_spectrum(bad)


# --------------------------------------------------------------------------
# Revision 2: complex rejection, accepted real inputs, Integral n_sites
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad",
    [
        np.array([1 + 0j]),
        np.array([1 + 0j, 2 + 0j]),
        np.array([0.0, 1.0], dtype=np.complex64),
        np.array([1j, 2.0]),
        [1 + 0j, 2.0],
        [complex(3, 0)],
    ],
)
def test_complex_rejected_even_with_zero_imaginary_part(bad):
    """Docstring: complex input is rejected rather than truncated, even when
    the imaginary part is zero; the error is TypeError."""
    with pytest.raises(TypeError):
        chain_hamiltonian(bad)


def test_complex_rejection_emits_no_complex_warning():
    """Docstring: complex values are never silently truncated to their real
    part, so the old casting warning path must be gone."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError):
            chain_hamiltonian(np.array([1 + 0j]))
    assert not [w for w in caught if issubclass(w.category, COMPLEX_WARNING)]


def test_accepts_decimal_entries():
    """Docstring: decimal.Decimal is explicitly listed as accepted."""
    h = chain_hamiltonian([Decimal("1.5"), Decimal("-2"), Decimal("0")])
    assert h.dtype == np.float64
    assert_allclose(np.diag(h), [1.5, -2.0, 0.0], atol=0.0)


def test_accepts_numeric_strings():
    """Docstring: numeric strings such as "1.5" are explicitly accepted."""
    h = chain_hamiltonian(np.array(["1.5", "-2.0", "0"]))
    assert h.dtype == np.float64
    assert_allclose(np.diag(h), [1.5, -2.0, 0.0], atol=0.0)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.int16, np.int64, np.uint8]
)
def test_accepts_real_numpy_scalar_dtypes(dtype):
    """Docstring: real NumPy scalars are accepted and converted to float."""
    h = chain_hamiltonian(np.array([1, 2, 3], dtype=dtype))
    assert h.dtype == np.float64
    assert_allclose(np.diag(h), [1.0, 2.0, 3.0], atol=0.0)


def test_accepts_sequence_of_numpy_scalars():
    """Real NumPy scalar objects in a list are real numbers too."""
    h = chain_hamiltonian([np.float32(0.5), np.int64(-1)])
    assert_allclose(np.diag(h), [0.5, -1.0], atol=1e-7)


@pytest.mark.parametrize(
    "bad", [[0.0, None], [None], [None, 1.0, 2.0]]
)
def test_none_becomes_nan_and_raises_valueerror(bad):
    """Docstring: None is converted by NumPy to nan, which is non-finite and
    therefore a ValueError."""
    with pytest.raises(ValueError):
        chain_hamiltonian(bad)


@pytest.mark.parametrize("bad", [[object(), 1.0], [{"a": 1}, 2.0]])
def test_unconvertible_object_raises_typeerror(bad):
    """Docstring: TypeError if an entry is an object NumPy refuses to convert
    to float at all."""
    with pytest.raises(TypeError):
        chain_hamiltonian(bad)


@pytest.mark.parametrize(
    "n", [np.int64(5), np.int32(5), np.int16(5), np.uint8(5), int(5)]
)
def test_spectrum_accepts_integral_types(n):
    """Docstring: Python int and NumPy integer scalars are accepted."""
    energies, v = uniform_chain_spectrum(n)
    assert energies.shape == (5,)
    assert v.shape == (5, 5)


def test_spectrum_accepts_bool_true_as_one_site():
    """Docstring: bool is accepted, counting as 0 or 1; True means N = 1."""
    energies, v = uniform_chain_spectrum(True)
    assert energies.shape == (1,)
    assert_allclose(energies, [0.0], atol=1e-14)


def test_spectrum_bool_false_is_zero_sites_and_raises_valueerror():
    """Docstring: bool counts as 0 or 1, and N < 1 is a ValueError."""
    with pytest.raises(ValueError):
        uniform_chain_spectrum(False)


@pytest.mark.parametrize(
    "bad",
    [
        3.0,
        np.float64(3.0),
        np.float32(3.0),
        Decimal(3),
        Fraction(3, 1),
        [3],
        np.array([3]),
    ],
)
def test_spectrum_rejects_non_integral_types(bad):
    """Docstring: TypeError if n_sites is not an instance of numbers.Integral;
    whole-valued floats such as 3.0 are still rejected."""
    with pytest.raises(TypeError):
        uniform_chain_spectrum(bad)
