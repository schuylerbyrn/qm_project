"""Mid-chain site-energy barrier from the channel helix macrodipoles.

In an aquaporin the two helix macrodipoles point roughly at each other
toward the middle of the pore, so the electrostatic potential felt by the
excess proton peaks mid-chain and falls off with distance. The resulting
site-energy profile is modelled as ``1 / (r^2 + b^2)``, where ``r`` is the
distance of a site from the chain centre in units of the site spacing and
``b`` is the fixed offset of the dipole charge from the wire axis.

All energies are in reduced units (units of the coupling ``t``).
"""

import numbers

import numpy as np


def barrier_center(n_sites: int) -> float:
    """Return the 0-indexed centre of a chain of ``n_sites`` sites.

    Parameters
    ----------
    n_sites : int
        Number of sites ``N`` in the wire; must satisfy ``N >= 1``. Python
        ``int``, NumPy integer scalars such as ``numpy.int64``, and ``bool``
        (counting as 0 or 1) are all accepted; any other type, including a
        whole-valued ``float`` such as ``3.0``, is rejected.

    Returns
    -------
    float
        The centre position ``(N - 1) / 2`` on the 0-indexed site axis,
        dimensionless (units of the site spacing). It is an integer-valued
        float for odd ``N`` (a site sits at the centre) and a half-integer
        for even ``N`` (the centre lies between the two middle sites).

    Raises
    ------
    ValueError
        If ``n_sites < 1``.
    TypeError
        If ``n_sites`` is not an integer type (anything that is not an
        instance of ``numbers.Integral``).

    Notes
    -----
    The "far side" of the barrier is defined as the sites strictly beyond
    this centre, i.e. indices ``j`` with ``j > barrier_center(N)``. For even
    ``N`` these are the upper ``N / 2`` sites (for ``N = 8``, 0-indexed
    sites 4-7, i.e. 1-indexed sites 5-8); for odd ``N`` they are the upper
    ``(N - 1) / 2`` sites and the central site belongs to neither side.
    """
    if not isinstance(n_sites, numbers.Integral):
        raise TypeError(f"n_sites must be an integer, got {type(n_sites).__name__}")
    if n_sites < 1:
        raise ValueError(f"n_sites must be at least 1, got {n_sites}")
    return (n_sites - 1) / 2


def dipole_barrier_profile(n_sites: int, b: float) -> np.ndarray:
    """Normalized mid-chain barrier shape ``f(i)`` from a dipole potential.

    The raw potential at 0-indexed site ``j`` is
    ``g(j) = 1 / ((j - c)^2 + b^2)`` with ``c = barrier_center(n_sites)``.
    It is first shifted so that the two end sites have zero energy, then
    rescaled so that its maximum equals one:

    ``f(j) = (g(j) - g(0)) / (max_k g(k) - g(0))``.

    The site energies of the barrier Hamiltonian are ``eps_j = delta *
    f(j)``, so the sweep parameter ``delta`` is exactly the barrier height
    above the chain ends, in units of ``t``.

    Parameters
    ----------
    n_sites : int
        Number of sites ``N`` in the wire; must satisfy ``N >= 3``, since a
        shorter chain has no site between its two ends. The accepted
        integer types are those of :func:`barrier_center`.
    b : float
        Offset of the dipole charge from the wire axis, in units of the
        site spacing. Must be an instance of ``numbers.Real`` (Python
        ``int`` and ``float``, real NumPy scalars, ``fractions.Fraction``,
        and so on), finite and strictly positive; it sets how
        sharply the barrier is peaked (small ``b`` gives a narrow peak,
        large ``b`` a nearly flat profile). A string, even a numeric one
        such as ``"2.0"``, is rejected.

    Returns
    -------
    numpy.ndarray
        Barrier profile ``f``, shape ``(N,)``, dtype ``float64``,
        dimensionless, with values in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``n_sites < 3``, or if ``b`` is not finite or is not strictly
        positive.
    TypeError
        If ``n_sites`` is not an integer type (see :func:`barrier_center`),
        or if ``b`` is not an instance of ``numbers.Real`` (this covers
        strings, ``None``, and complex values).

    Notes
    -----
    Invariants, for every valid ``N`` and ``b``:

    - Endpoints vanish exactly: ``f[0] == f[N - 1] == 0.0``.
    - The maximum is exactly ``1.0``, attained at the single central site
      for odd ``N`` and at both central sites for even ``N``.
    - The profile is mirror-symmetric: ``f[j] == f[N - 1 - j]``.
    - It is strictly increasing across sites ``0`` to ``floor(c)`` and,
      by symmetry, strictly decreasing across sites ``ceil(c)`` to
      ``N - 1``; for even ``N`` the two central sites are equal.
    - The shape depends on ``b`` but the endpoint and maximum values do
      not. As ``b -> infinity`` the profile tends to the ``b``-independent
      parabola

      ``f(j) -> (c^2 - (j - c)^2) / (c^2 - r_min^2)``,

      with ``r_min = 0`` for odd ``N`` and ``r_min = 1 / 2`` for even
      ``N``, i.e. the distance from the centre to the nearest site. The
      deviation from this parabola scales as ``O(b^-2)``: for ``N <= 8``
      the maximum absolute deviation is below ``3e-4`` at ``b = 100`` and
      below ``3e-6`` at ``b = 1000``. For ``N = 3`` and ``N = 4`` the
      profile equals the parabola exactly at every ``b`` (deviation
      ``0.0``): those chains have only two distinct values of
      ``|j - c|``, so fixing the endpoints at zero and the maximum at one
      determines every entry and ``b`` drops out.
    """
    center = barrier_center(n_sites)
    if n_sites < 3:
        raise ValueError(f"n_sites must be at least 3, got {n_sites}")
    b = _validated_offset(b)
    distances = np.arange(n_sites) - center
    potential = 1.0 / (distances**2 + b**2)
    shifted = potential - potential[0]
    return shifted / shifted.max()


def _validated_offset(b: float) -> float:
    """Return ``b`` as a float, raising if it is not a positive real number."""
    if not isinstance(b, numbers.Real):
        raise TypeError(f"b must be a real number, got {type(b).__name__}")
    b = float(b)
    if not np.isfinite(b) or b <= 0.0:
        raise ValueError(f"b must be finite and strictly positive, got {b}")
    return b
