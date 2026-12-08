"""Site-basis Hueckel Hamiltonian for an excess proton on a water wire.

All quantities are in reduced units with ``hbar = t = 1``: energies are in
units of the nearest-neighbour coupling ``t``, times in units of ``hbar / t``.
"""

import numbers

import numpy as np


def chain_hamiltonian(site_energies: np.ndarray) -> np.ndarray:
    """Build the real symmetric tridiagonal Hamiltonian of a water wire.

    The matrix realizes

    ``H = sum_i eps_i |i><i| - t sum_i (|i><i+1| + |i+1><i|)``

    with the coupling fixed at ``t = 1`` (reduced units), so every
    off-diagonal neighbour element equals ``-1``. Sites are 0-indexed in
    code and correspond to 1-indexed sites ``1, ..., N`` in the write-up.
    The chain is open (no element couples site ``N-1`` to site ``0``).

    Parameters
    ----------
    site_energies : numpy.ndarray
        On-site energies ``eps_i``, shape ``(N,)``, real, in units of ``t``.
        Any finite real values are allowed; ``N >= 1``. Array-likes of real
        numbers are accepted and converted to ``float``. Complex input is
        rejected rather than truncated, even when the imaginary part is
        zero.

    Returns
    -------
    numpy.ndarray
        Hamiltonian matrix, shape ``(N, N)``, dtype ``float64``, in units of
        ``t``. ``H[i, i] == site_energies[i]``, ``H[i, i+1] == H[i+1, i] ==
        -1.0``, and all other entries are exactly ``0.0``.

    Raises
    ------
    ValueError
        If ``site_energies`` is not one-dimensional, has length zero, or
        contains non-finite values after conversion. That last case covers
        ``nan`` and ``inf``, and also ``None``, which NumPy converts to
        ``nan``. A string entry NumPy cannot parse as a number, such as
        ``"a"``, also raises ``ValueError``.
    TypeError
        If ``site_energies`` is complex (never silently truncated to its
        real part), or if an entry is an object NumPy refuses to convert to
        ``float`` at all.

        Apart from the complex check, conversion is delegated to NumPy, so
        anything NumPy accepts as a real number is accepted here: Python
        ``int`` and ``float``, real NumPy scalars, ``decimal.Decimal``, and
        numeric strings such as ``"1.5"``.

    Notes
    -----
    Invariants:

    - The result is exactly symmetric: ``H == H.T``.
    - It is tridiagonal: entries with ``|i - j| > 1`` vanish.
    - ``N = 1`` returns the ``1x1`` matrix ``[[eps_0]]``.
    - For ``N = 2`` and ``site_energies = [0, 0]`` the matrix is the
      symmetric two-level (Rabi) Hamiltonian with eigenvalues ``-1, +1``.
    - With ``site_energies`` all zero the spectrum and eigenvectors are
      those returned by :func:`uniform_chain_spectrum`.
    - Adding a constant ``c`` to every entry of ``site_energies`` shifts the
      whole spectrum by ``c`` and leaves the eigenvectors unchanged.
    """
    energies = _validated_site_energies(site_energies)
    hamiltonian = np.diag(energies)
    hopping = -np.ones(energies.size - 1)
    return hamiltonian + np.diag(hopping, 1) + np.diag(hopping, -1)


def uniform_chain_spectrum(n_sites: int) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form spectrum of the uniform (zero site-energy) chain.

    For ``eps_i = 0`` and ``t = 1`` the open chain of ``N`` sites has the
    analytic eigenvalues and eigenvectors

    ``E_n = -2 cos(pi (n + 1) / (N + 1))``,
    ``v_n(j) = sqrt(2 / (N + 1)) sin(pi (n + 1) (j + 1) / (N + 1))``

    for ``n, j = 0, ..., N - 1``. This is used to validate the numerical
    diagonalization of :func:`chain_hamiltonian`.

    Parameters
    ----------
    n_sites : int
        Number of sites ``N`` in the wire; must satisfy ``N >= 1``. Python
        ``int``, NumPy integer scalars such as ``numpy.int64``, and ``bool``
        (counting as 0 or 1) are all accepted; any other type, including a
        whole-valued ``float`` such as ``3.0``, is rejected.

    Returns
    -------
    energies : numpy.ndarray
        Eigenvalues, shape ``(N,)``, dtype ``float64``, in units of ``t``,
        sorted in strictly ascending order. They lie in the open interval
        ``(-2, 2)``.
    eigenvectors : numpy.ndarray
        Eigenvectors, shape ``(N, N)``, dtype ``float64``, dimensionless.
        Column ``n`` is the eigenvector of ``energies[n]``; element
        ``eigenvectors[j, n]`` is the amplitude on site ``j``. Columns are
        orthonormal (``V.T @ V`` is the identity). The phase is fixed by the
        sine formula above, which gives ``eigenvectors[0, n] > 0`` for every
        ``n``.

    Raises
    ------
    ValueError
        If ``n_sites < 1``.
    TypeError
        If ``n_sites`` is not an integer type (anything that is not an
        instance of ``numbers.Integral``).

    Notes
    -----
    Invariants:

    - ``chain_hamiltonian(np.zeros(N)) @ V`` equals ``V * energies``, and
      ``numpy.linalg.eigh`` of that Hamiltonian reproduces ``energies``
      exactly up to floating-point error (eigenvectors up to a sign per
      column).
    - The spectrum is symmetric about zero: ``energies[n] ==
      -energies[N - 1 - n]``.
    - ``N = 1`` gives the single eigenvalue ``0``.
    - ``N = 2`` gives ``(-1, +1)``, the two-level (Rabi) splitting ``2t``.
    """
    if not isinstance(n_sites, numbers.Integral):
        raise TypeError(f"n_sites must be an integer, got {type(n_sites).__name__}")
    if n_sites < 1:
        raise ValueError(f"n_sites must be at least 1, got {n_sites}")
    modes = np.arange(1, n_sites + 1)
    energies = -2.0 * np.cos(np.pi * modes / (n_sites + 1))
    phases = np.pi * np.outer(modes, modes) / (n_sites + 1)
    eigenvectors = np.sqrt(2.0 / (n_sites + 1)) * np.sin(phases)
    return energies, eigenvectors


def _validated_site_energies(site_energies: np.ndarray) -> np.ndarray:
    """Return the site energies as a finite real 1-D float array."""
    if np.iscomplexobj(np.asarray(site_energies)):
        raise TypeError("site_energies must be real, got complex entries")
    energies = np.asarray(site_energies, dtype=float)
    if energies.ndim != 1:
        raise ValueError(f"site_energies must be 1-D, got shape {energies.shape}")
    if energies.size == 0:
        raise ValueError("site_energies must contain at least one site")
    if not np.all(np.isfinite(energies)):
        raise ValueError("site_energies must be finite")
    return energies
