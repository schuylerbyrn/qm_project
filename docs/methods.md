# Methods

Companion notes to `README.md`, which defines the physics and the goals.
This file records what the code does, the conventions it fixes, and the
limits of the numerics. It does not restate the model's motivation.

## Model and units

The excess proton occupies one site per water, `|i⟩` for `i = 1 … N`, and
the Hamiltonian is real, symmetric and tridiagonal:

- on-site energies on the diagonal,
- `−t` on both off-diagonals, with `t > 0` (sign convention),
- open chain: no element couples site `N` back to site `1`.

Everything runs in reduced units, `ħ = t = 1`. Energies are in units of
`t` and times in units of `ħ/t`; `t` is fixed to 1 inside the Hamiltonian
builder and is not a parameter there. Physical units are applied
afterwards from a separate conversion layer.

Sites are 1-based in prose and 0-based in code. Every array index in the
code, and every index in the docstrings, is 0-based.

## Barrier profile

Two helix macrodipoles point roughly at each other toward the middle of
the pore, so the electrostatic potential the proton feels peaks mid-chain
and falls off with distance. The site energies follow

`g(j) = 1 / (r² + b²)`, `r` = distance from the chain centre in site
spacings, `b` = fixed offset of the dipole charge from the wire axis.

The profile is then shifted so the two end sites are at zero, and only
afterwards normalized so its maximum is one. The order matters: it means
the swept parameter `δ` is the barrier height **measured from the chain
ends**, not an absolute potential-of-mean-force value. A literature PMF
quoted relative to bulk must be converted to a centre-minus-end
difference before it is used as `δ`.

For even `N` the profile has two equal maxima at the two central sites;
for odd `N` a single maximum at the central site. For `N ≤ 4` the profile
is independent of `b`, because endpoint-zero plus maximum-one already
determines every entry.

## Conventions fixed by the code

- Eigenvalues ascending; eigenvectors are the **columns** of the returned
  matrix.
- The analytic uniform-chain eigenvectors use the sine convention
  `v_n(j) ∝ sin(π (n+1)(j+1) / (N+1))`, which makes the first component of
  every eigenvector positive. This pins the sign that a numerical
  eigensolver leaves free.
- Time evolution is `ψ(t) = V exp(−i E t) Vᵀ ψ₀`: the phase factor is
  `exp(−iEt)`, and the formula leaves no arbitrary global phase, so
  propagating to `t = 0` returns the initial state itself rather than a
  phase multiple of it.
- The chain centre is the half-integer `c = (N−1)/2`. The **far side** is
  the sites strictly greater than `c`: the upper `N/2` sites for even `N`,
  and for odd `N` the upper `(N−1)/2` sites, with the central site
  belonging to neither half. For odd `N` the two halves therefore do not
  sum to one.
- Propagation is exact at any time by eigendecomposition. There is no time
  stepping, so a long time costs no more than a short one and carries no
  accumulated integration error.

## The reflection-symmetry result

This is a finding of the project rather than an implementation detail.

The barrier profile is mirror-symmetric, so `H` commutes with the
reflection `j → N−1−j`. With the proton started at an end site, the
expansion coefficients satisfy `|c_n|² = |v_n(0)|² = |v_n(N−1)|²`, and the
infinite-time average

`P̄_j = Σ_n |c_n|² |v_n(j)|²`

is therefore exactly mirror-symmetric, `P̄_j = P̄_{N−1−j}`, **at every
barrier height**. Consequences:

- For even `N` the far-side infinite-time average is exactly `1/2`
  regardless of `δ`, so the ratio `P̄_R(δ)/P̄_R(0)` proposed in the README
  is identically one.
- For odd `N` the far side is `(1 − P̄_centre)/2`, which *increases*
  toward `1/2` as `δ` grows and the barrier empties the central site —
  again not a measure of exclusion.

These statements are exact in exact arithmetic and hold to round-off
(~1e-16) in floating point.

The barrier does show up in the time-resolved dynamics. The observable
used for results is the **slow oscillation period**: `2π` divided by the
smallest Bohr frequency `|E_n − E_m|` among the eigenstate pairs the
initial state actually populates, with "populated" meaning weight
`|c_n|² > weight_tol`. That gap is the tunnelling splitting across the
barrier, and it closes rapidly as `δ` grows.

The time-averaged populations remain in the library as a validated
function and as a sanity check against long numerical time averages. They
are not used to produce results.

## Determining `t`

`t` is taken from an isolated O–H–O dimer. A quartic double well
`V(x) = V_b[(x/x₀)² − 1]²` with `x₀ = (R_OO − 2 r_OH)/2` is solved by
finite differences — Dirichlet walls at `±L`, `M` interior points,
`dx = 2L/(M+1)`, three-point second difference, `O(dx²)` error — and the
coupling is read off the tunnelling doublet as `t = (E₁ − E₀)/2`, by
correspondence with the two-level system whose eigenvalues are `±t`.

This is an **approximation**: the splitting is that of an isolated dimer
with two oxygens, whereas interior waters in the chain have two
neighbours each. Using the dimer value as a uniform chain coupling ignores
that difference, as well as any dependence of `t` on the local
environment along the wire.

The finite-difference matrix is tridiagonal with thousands of rows and
only the few lowest states are needed, so a tridiagonal eigensolver is
used there. The chain Hamiltonian, which is at most about 20×20, uses a
dense Hermitian solver.

## Numerical limits

**Double-well round-off floor.** The splitting is the difference of two
nearly equal eigenvalues that sit on the kinetic scale `2κ/dx²` (about
4.2e6 meV for `M = 4000`, `L = 2` Å), so it is lost to round-off below
roughly 1e-16 times that scale. For `x₀ = 0.375` Å it is well resolved up
to about `V_b = 3000` meV and is numerical noise above roughly
`V_b = 5000` meV. In that noise regime the returned value is not
reproducible: it changes with how many eigenstates were requested, because
the solver's bisection takes a different path. Refining the grid *raises*
the floor, so the coarsest converged grid is the right one. When the
splitting collapses to zero the coupling routine raises rather than
returning zero, and the `compute_t.py` script exits with an explanation.

**Chain-side degeneracy limit.** The slow period is `2π` over a tunnelling
splitting that falls off as a power of `δ/t`. For `N = 8`, `b = 1.5` the
splitting underflows double precision at about `δ/t = 300`, beyond which
the time-average and slow-period routines raise a degeneracy error. With a
coupling of order 0.5 meV, literature barriers of 6–30 kcal/mol correspond
to `δ/t` of several hundred to several thousand — that is, **above the
directly resolvable range**. The sweep script therefore fits the resolved
range and extrapolates, labelling every extrapolated number as such.

**The first-peak time stops being a transport time.** At large `δ` the
far-end population still has a first local maximum, but its amplitude is
negligible: at `δ/t = 100`, `N = 8`, the first peak sits at `0.26 ħ/t`
while the largest far-side probability reached anywhere in the window is
about 2e-9. That early maximum is a fast small ripple, not the arrival of
the proton, and the peak time falling with `δ` must not be read as faster
transport. The first-peak time is meaningful only while the far-side
probability is of order one.

**What `1/T_slow` is.** It is the inverse of a coherent beat period in a
closed, frozen, dissipationless chain. It is reported as an
order-of-magnitude upper bound on what coherent tunnelling could
contribute, not as a transport rate.

## Scope exclusions

Carried over from the README, and unchanged by the implementation: frozen
geometry, with no solvent or O–O distance fluctuations; no dissipation or
dephasing; no water reorientation ("turn") step; no applied field; and a
closed chain, so no escape into bulk at either end.
