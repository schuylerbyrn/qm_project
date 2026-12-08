"""Contract tests for :mod:`sim.units`."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sim.units import (
    HBAR_MEV_PS,
    MEV_PER_KCAL_PER_MOL,
    kcal_per_mol_to_mev,
    reduced_barrier_height,
    time_unit_ps,
)

# SI defining constants (exact, 2019 redefinition).
PLANCK_J_S = 6.62607015e-34
ELEMENTARY_CHARGE_C = 1.602176634e-19
AVOGADRO_PER_MOL = 6.02214076e23
JOULE_PER_KCAL_THERMOCHEMICAL = 4184.0


# --------------------------------------------------------------------------
# Constants, re-derived rather than copied from the docstring
# --------------------------------------------------------------------------

def test_hbar_constant_derived_from_si_definitions():
    """Docstring DATA: HBAR_MEV_PS is hbar expressed in meV*ps."""
    hbar_j_s = PLANCK_J_S / (2.0 * np.pi)
    hbar_mev_ps = hbar_j_s / ELEMENTARY_CHARGE_C * 1e3 * 1e12
    assert_allclose(HBAR_MEV_PS, hbar_mev_ps, rtol=1e-14)


def test_kcal_constant_derived_from_si_definitions():
    """Docstring DATA: MEV_PER_KCAL_PER_MOL is the thermochemical kcal
    (4184 J exactly) per mole, converted to meV."""
    joule_per_molecule = JOULE_PER_KCAL_THERMOCHEMICAL / AVOGADRO_PER_MOL
    mev = joule_per_molecule / ELEMENTARY_CHARGE_C * 1e3
    assert_allclose(MEV_PER_KCAL_PER_MOL, mev, rtol=1e-14)


def test_constants_are_plain_positive_floats():
    """Both constants are finite positive floats."""
    for value in (HBAR_MEV_PS, MEV_PER_KCAL_PER_MOL):
        assert isinstance(value, float)
        assert np.isfinite(value)
        assert value > 0.0


# --------------------------------------------------------------------------
# time_unit_ps
# --------------------------------------------------------------------------

def test_time_unit_ps_formula():
    """Docstring: the result is HBAR_MEV_PS / coupling_mev."""
    for t in [0.1, 1.0, 2.5, 43.0]:
        assert time_unit_ps(t) == pytest.approx(HBAR_MEV_PS / t, rel=1e-15)


def test_time_unit_ps_at_hbar_is_exactly_one():
    """Docstring: time_unit_ps(HBAR_MEV_PS) == 1.0."""
    assert time_unit_ps(HBAR_MEV_PS) == 1.0


def test_time_unit_ps_reference_values():
    """Docstring: 1 meV gives about 0.658 ps, 10 meV about 65.8 fs."""
    assert time_unit_ps(1.0) == pytest.approx(0.658, abs=5e-4)
    assert time_unit_ps(10.0) * 1000.0 == pytest.approx(65.8, abs=0.05)


def test_time_unit_ps_is_inversely_proportional():
    """Docstring: time_unit_ps(2 t) == time_unit_ps(t) / 2."""
    assert time_unit_ps(2.0 * 3.7) == pytest.approx(time_unit_ps(3.7) / 2.0, rel=1e-15)


def test_time_unit_ps_returns_positive_python_float():
    """Docstring: returns a float, always positive."""
    out = time_unit_ps(2.0)
    assert isinstance(out, float)
    assert out > 0.0


def test_time_unit_ps_accepts_integer_and_numpy_reals():
    """Docstring: any instance of numbers.Real is accepted."""
    assert time_unit_ps(2) == pytest.approx(time_unit_ps(2.0), rel=1e-15)
    assert time_unit_ps(np.float64(2.0)) == pytest.approx(time_unit_ps(2.0), rel=1e-15)


@pytest.mark.parametrize("bad", [0.0, -1.0, -1e-30, np.nan, np.inf, -np.inf])
def test_time_unit_ps_raises_on_bad_values(bad):
    """Docstring: ValueError if coupling_mev is zero, negative or not finite."""
    with pytest.raises(ValueError):
        time_unit_ps(bad)


@pytest.mark.parametrize("bad", ["1.0", None, 1 + 0j, [1.0], np.array([1.0])])
def test_time_unit_ps_raises_typeerror_on_non_real(bad):
    """Docstring: TypeError if coupling_mev is not a numbers.Real."""
    with pytest.raises(TypeError):
        time_unit_ps(bad)


# --------------------------------------------------------------------------
# kcal_per_mol_to_mev
# --------------------------------------------------------------------------

def test_kcal_scalar_return_type():
    """Docstring: a scalar input returns a numpy.float64 scalar, shape ()."""
    out = kcal_per_mol_to_mev(1.0)
    assert isinstance(out, np.float64)
    assert np.shape(out) == ()


@pytest.mark.parametrize("shape", [(1,), (4,), (2, 3)])
def test_kcal_array_return_shape_and_dtype(shape):
    """Docstring: an array input returns a float64 array of the same shape."""
    rng = np.random.default_rng(0)
    out = kcal_per_mol_to_mev(rng.normal(size=shape))
    assert isinstance(out, np.ndarray)
    assert out.shape == shape
    assert out.dtype == np.float64


def test_kcal_unit_value_and_zero():
    """Docstring: f(1.0) == MEV_PER_KCAL_PER_MOL and f(0) == 0.0."""
    assert float(kcal_per_mol_to_mev(1.0)) == MEV_PER_KCAL_PER_MOL
    assert float(kcal_per_mol_to_mev(0.0)) == 0.0


def test_kcal_is_elementwise_linear():
    """Docstring: the map is exactly linear, f(a + b) == f(a) + f(b)."""
    a = np.array([1.0, -2.5, 7.0])
    b = np.array([0.5, 3.0, -1.25])
    assert_allclose(kcal_per_mol_to_mev(a + b),
                    kcal_per_mol_to_mev(a) + kcal_per_mol_to_mev(b), rtol=1e-14)


def test_kcal_round_trip():
    """Docstring: dividing the result by MEV_PER_KCAL_PER_MOL recovers the
    input to round-off."""
    values = np.array([-10.0, 0.0, 6.0, 30.0])
    assert_allclose(kcal_per_mol_to_mev(values) / MEV_PER_KCAL_PER_MOL,
                    values, rtol=1e-14, atol=1e-14)


def test_kcal_is_monotonically_increasing():
    """Docstring: the map is monotonically increasing."""
    values = np.array([-5.0, -1.0, 0.0, 2.0, 11.0])
    assert np.all(np.diff(kcal_per_mol_to_mev(values)) > 0.0)


def test_kcal_literature_range_orientation():
    """Docstring: the 6-30 kcal/mol literature range is about 260-1300 meV."""
    low = float(kcal_per_mol_to_mev(6.0))
    high = float(kcal_per_mol_to_mev(30.0))
    assert low == pytest.approx(260.0, abs=10.0)
    assert high == pytest.approx(1300.0, abs=20.0)


def test_kcal_accepts_integer_arrays():
    """Docstring: any dtype convertible to float64, including integers."""
    out = kcal_per_mol_to_mev(np.array([1, 2, 3]))
    assert out.dtype == np.float64
    assert_allclose(out, np.array([1.0, 2.0, 3.0]) * MEV_PER_KCAL_PER_MOL,
                    rtol=1e-14)


def test_kcal_handles_negative_values():
    """Docstring: any sign is allowed."""
    assert float(kcal_per_mol_to_mev(-2.0)) == pytest.approx(
        -2.0 * MEV_PER_KCAL_PER_MOL, rel=1e-15
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_kcal_raises_on_non_finite(bad):
    """Docstring: ValueError if energy contains nan or inf."""
    with pytest.raises(ValueError):
        kcal_per_mol_to_mev(bad)
    with pytest.raises(ValueError):
        kcal_per_mol_to_mev(np.array([1.0, bad]))


def test_kcal_raises_typeerror_on_complex():
    """Docstring: TypeError if energy is complex."""
    with pytest.raises(TypeError):
        kcal_per_mol_to_mev(1.0 + 0.0j)
    with pytest.raises(TypeError):
        kcal_per_mol_to_mev(np.array([1.0 + 0.0j]))


def test_kcal_raises_typeerror_on_unconvertible():
    """Docstring: TypeError if energy holds an object NumPy refuses to
    convert to float at all."""
    with pytest.raises(TypeError):
        kcal_per_mol_to_mev(np.array([object()], dtype=object))


def test_kcal_accepts_numeric_strings():
    """Docstring: NumPy parses strings, so a numeric string such as "1.5" is
    accepted as its value."""
    out = kcal_per_mol_to_mev(np.array(["1.5", "-2.0"]))
    assert out.dtype == np.float64
    assert_allclose(out, np.array([1.5, -2.0]) * MEV_PER_KCAL_PER_MOL, rtol=1e-14)


@pytest.mark.parametrize("bad", [np.array(["a"]), np.array(["1.5", "b"])])
def test_kcal_raises_valueerror_on_unparseable_strings(bad):
    """Docstring: ValueError if energy holds entries NumPy cannot parse as
    numbers, such as the string "a". This matches chain_hamiltonian."""
    with pytest.raises(ValueError):
        kcal_per_mol_to_mev(bad)


def test_kcal_string_handling_matches_chain_hamiltonian():
    """Docstring: the string rule is stated to match
    sim.hamiltonian.chain_hamiltonian, so both accept "1.5" and both reject
    "a" with ValueError."""
    from sim.hamiltonian import chain_hamiltonian

    assert np.diag(chain_hamiltonian(np.array(["1.5"])))[0] == 1.5
    assert float(kcal_per_mol_to_mev(np.array(["1.5"]))[0]) == pytest.approx(
        1.5 * MEV_PER_KCAL_PER_MOL, rel=1e-15
    )
    with pytest.raises(ValueError):
        chain_hamiltonian(np.array(["a"]))
    with pytest.raises(ValueError):
        kcal_per_mol_to_mev(np.array(["a"]))


# --------------------------------------------------------------------------
# reduced_barrier_height
# --------------------------------------------------------------------------

def test_reduced_barrier_height_hand_computed():
    """Docstring: the result is kcal_per_mol_to_mev(e) / t. 10 kcal/mol at
    t = 2 meV is 10 * 43.36410424180093 / 2."""
    expected = 10.0 * MEV_PER_KCAL_PER_MOL / 2.0
    assert reduced_barrier_height(10.0, 2.0) == pytest.approx(expected, rel=1e-15)
    assert expected == pytest.approx(216.82052, abs=1e-4)


def test_reduced_barrier_height_matches_the_two_step_route():
    """Docstring: equals float(kcal_per_mol_to_mev(e)) / t to round-off."""
    for e, t in [(6.0, 0.4883), (30.0, 1.5), (-3.0, 2.0)]:
        assert reduced_barrier_height(e, t) == pytest.approx(
            float(kcal_per_mol_to_mev(e)) / t, rel=1e-14
        )


def test_reduced_barrier_height_returns_python_float():
    """Docstring: returns a Python float."""
    assert isinstance(reduced_barrier_height(10.0, 2.0), float)


def test_reduced_barrier_height_zero_barrier():
    """Docstring: reduced_barrier_height(0, t) is 0.0."""
    assert reduced_barrier_height(0.0, 1.7) == 0.0


def test_reduced_barrier_height_scaling_laws():
    """Docstring: linear in the barrier and inversely proportional to t."""
    base = reduced_barrier_height(8.0, 1.25)
    assert reduced_barrier_height(16.0, 1.25) == pytest.approx(2.0 * base, rel=1e-14)
    assert reduced_barrier_height(8.0, 2.5) == pytest.approx(base / 2.0, rel=1e-14)


def test_reduced_barrier_height_allows_negative_barrier():
    """Docstring: any sign is allowed for the barrier."""
    assert reduced_barrier_height(-6.0, 1.0) < 0.0


def test_reduced_barrier_height_accepts_integers():
    """Docstring: any instance of numbers.Real is accepted."""
    assert reduced_barrier_height(10, 2) == pytest.approx(
        reduced_barrier_height(10.0, 2.0), rel=1e-15
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_reduced_barrier_height_raises_on_bad_coupling(bad):
    """Docstring: ValueError if coupling_mev <= 0 or is not finite."""
    with pytest.raises(ValueError):
        reduced_barrier_height(10.0, bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_reduced_barrier_height_raises_on_non_finite_barrier(bad):
    """Docstring: ValueError if either argument is not finite."""
    with pytest.raises(ValueError):
        reduced_barrier_height(bad, 2.0)


@pytest.mark.parametrize("bad", ["10", None, 10 + 0j, [10.0], np.array([10.0])])
def test_reduced_barrier_height_raises_typeerror(bad):
    """Docstring: TypeError if either argument is not a numbers.Real."""
    with pytest.raises(TypeError):
        reduced_barrier_height(bad, 2.0)
    with pytest.raises(TypeError):
        reduced_barrier_height(10.0, bad)
