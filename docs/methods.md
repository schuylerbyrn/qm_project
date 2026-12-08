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

`b` is fixed from the shape of the aquaporin electrostatic profile rather
than fitted. A GlpF profile that has decayed to negligible by about 15 Å
from the centre implies dipole termini roughly 3.4–5.0 Å off the wire
axis, which is 1.25–1.8 site spacings; 1.5 is used. The conclusion is not
sensitive to that choice: across `b` = 1.25 to 1.8 the exclusion factor at
the physical barrier height moves by only about a factor of 4, against the
six orders of magnitude the barrier itself produces.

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
barrier, and it closes rapidly as `δ` grows: `T_slow` follows a power law
`(δ/t)^p` with `p` tracking `N − 2`, as a perturbative picture that picks
up one factor of `t/δ` per intermediate site would predict.

Because that number comes from eigenvalue gaps rather than from the site
probabilities it is meant to summarize, the sweep script also measures the
same period directly off the `P_R(t)` trace, by taking the lowest
significant peak of its power spectrum. The two agree to about 0.01
percent across the whole sweep. The eigenvalue number stays the reported
one; the trace measurement is a cross-check.

### The period is a full cycle; the crossing time is half of it

`slow_oscillation_period` returns `2π/Δ`, the **full** there-and-back
population period. The one-way crossing time — proton at one end to
proton at the other — is `T_slow / 2`. The `N = 2` anchor makes this
plain: `T_slow = π` while complete Rabi transfer happens at `π/2`. At
`N = 8`, `δ/t = 44.7` the far-side probability peaks at `0.4964 T_slow`,
reaching 0.9999.

`T_slow/2` is also, to within about 5 percent, the time at which the
proton actually arrives, once the barrier is high enough for the
tunnelling doublet to dominate. Measured for `N = 8`, `b = 1.5`, taking
the arrival as the time at which `P_R` is largest over one slow period:

| δ/t | `T_slow/2` | measured arrival | ratio | max `P_R` |
| --- | --- | --- | --- | --- |
| 0 | 9.046 | 5.354 | 0.592 | 0.9856 |
| 1 | 28.30 | 30.49 | 1.077 | 0.8753 |
| 2 | 89.25 | 92.47 | 1.036 | 0.8855 |
| 5 | 1176 | 1225 | 1.041 | 0.9888 |
| 10 | 1.951e4 | 1.853e4 | 0.950 | 0.9950 |
| 20 | 6.431e5 | 6.583e5 | 1.024 | 0.9987 |
| 44.7 | 6.238e7 | 6.193e7 | 0.993 | 0.9999 |

How well it agrees depends strongly on the barrier height. Writing
`r = arrival / T_slow`, so that `r = 1/2` is exact agreement, a dense
scan of 21 points per band gives:

| `δ/t` band | max `\|r − 0.5\|` | worst at | mean |
| --- | --- | --- | --- |
| 1 to 2 | 0.161 | 1.15 | 0.0789 |
| 2 to 3 | 0.112 | 2.15 | 0.0512 |
| 3 to 5 | 0.0748 | 3.00 | 0.0362 |
| 5 to 10 | 0.0323 | 8.00 | 0.0148 |
| 10 to 20 | 0.0252 | 10.0 | 0.0112 |
| 20 to 40 | 0.0118 | 20.0 | 0.0047 |
| 40 to 100 | 0.0022 | 49.0 | 0.0008 |

So the few-percent agreement quoted in the table above is a property of
the tall-barrier regime: the deviation is within 0.04 of `r = 1/2` only
from about `δ/t = 5`, and reaches 0.16 between `δ/t` of 1 and 2. At the
physical operating point, `δ/t ≈ 40` to 45, it is under 0.004. The
agreement fails completely at `δ = 0`, where the uniform chain has no
dominant doublet and many Bohr frequencies contribute, so `T_slow/2`
overestimates the true arrival at 5.04 by about 1.8x. Note
also that the proton arrives essentially completely at every barrier
height — max `P_R` never drops below 0.875. The barrier delays the
crossing; given enough time it does not prevent it, in this closed,
dissipationless model.

The **exclusion factor is unaffected** by the factor of two, being a
ratio of two periods.

The arrival in that table is defined as the time of the maximum of
`P_R(t)` over one slow period, not as its first local peak. `P_R` sits on
a broad plateau carrying fast small ripples, so the first peak clearing
any height threshold arrives near the plateau *leading edge* rather than
at its centre — approaching `T_slow/4` for a tall barrier but falling
well short of that at small `δ`.

### What the residual deviation is

The few-percent gap between `T_slow/2` and the measured arrival is
**scatter, not a numerical convergence error**, and it should not be
described as an accuracy figure. The plateau carries hundreds to
thousands of near-equal local maxima — in the band `r = t/T_slow` within
`[0.40, 0.60]` their heights span 0.544 to 0.989 at `δ/t = 5` and 0.892
to 1.000 at `δ/t = 44.7` — and taking the maximum returns whichever one
happens to be tallest. The result is reproducible, stable to about 1e-4
across an eighty-fold range of sampling density, but it is not smooth in
`δ`: scanning `δ/t` from 8 to 12 in steps of 0.5 gives `r` = 0.468,
0.523, 0.507, 0.491, 0.475, 0.521, 0.501, 0.483, 0.519. The 0.475 at
`δ/t = 10` in the table above is therefore typical scatter, not an
outlier.

A bound on a quantity of this kind has to be taken from a dense scan,
never from a handful of sampled points — a sparse sample will understate
it, as the seven-point table above does by a factor of four.

The tightening at large `δ` is real and holds band-wide rather than at
isolated points: over eleven values spanning `δ/t` 40 to 50 the largest
`|r − 0.5|` is 0.0037 with a mean of 0.0022, and over 95 to 105 they are
0.0007 and 0.0003. The mechanism is that the slow beat comes to dominate
the plateau and the ripples shrink relative to it, until by `δ/t` of
about 100 essentially one feature remains.

**A caution for the write-up.** In the summary figure the two left-axis
curves — `T_slow/2` and the measured arrival — appear to lie exactly on
top of each other. Part of that is the axis: it is logarithmic over nine
decades, where a few percent of wobble is invisible. The agreement is
genuine and bounded as stated above, but it is not the pointwise
identity the plot suggests.

The time-averaged populations remain in the library as a validated
function and as a sanity check against long numerical time averages. They
are not used to produce results.

## Parameterization

The confirmed values are

| quantity | value | note |
| --- | --- | --- |
| `R_OO` | 2.7 Å | citation pending |
| `r_OH` | 1.05 Å | citation pending, gives `x₀` = 0.30 Å |
| `V_b` | 5.24 kcal/mol = 227.23 meV | CCSD(T), citation pending |
| `N` | 8 | confirmed |
| `b` | 1.5 site spacings | confirmed, see above |
| `δ` | 8–9 kcal/mol | confirmed, centre minus end |

These give `t` = 8.7382 meV and `ħ/t` = 75.33 fs, and all four README
double-well checks pass: `E₀` = 121.8 and `E₁` = 139.3 meV both below
`V_b` = 227.2; `(E₂−E₁)/Δ` = 9.5; the localized combinations sit at
∓0.2496 Å against `x₀` = 0.30 Å; and `Δ` is converged to eight figures
under both grid refinement and domain enlargement.

`δ` = 8–9 kcal/mol is a **centre-minus-end** height, not the ~10 kcal/mol
peak of the published profile. That profile is about 30 Å wide while the
eight-water wire spans only 19.2 Å, so the terminal waters already sit at
roughly 11–21 percent of the peak, and it is the difference across the
wire that enters the model. In reduced units this is `δ/t` ≈ 40–45, which
is **inside** the directly resolvable sweep range, so the headline numbers
are measured rather than extrapolated. The fit and extrapolation remain in
the sweep script for barrier heights that fall outside the range.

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
the time-average and slow-period routines raise a degeneracy error. With the
confirmed coupling of 8.7382 meV the physical barrier is at `δ/t` ≈ 40–45,
comfortably inside the resolvable range, so the reported numbers are
measured. The sweep script still fits the resolved range and can
extrapolate, labelling any extrapolated number as such, for barriers that
would fall outside.

**Short-time underflow in the far-site population.** For a chain started
at site 1, `P_N(t)` grows as `t^(2(N−1))` at short times — `t^14` for
`N = 8` — which underflows the double-precision cancellation floor. The
opening stretch of such a trace is round-off noise at the 1e-33 level,
and that noise has local maxima of its own. The first-peak routine
therefore requires a maximum to reach a fraction of the trace maximum
before it counts, defaulting to 1e-6 of it. Without that rule the
reported time was grid-dependent: a fine grid put enough samples in the
noise region to form a maximum there while a coarse grid did not, giving
a plausible-looking but wrong answer that changed with the sampling. The
threshold is relative rather than absolute so that it still works for the
heavily suppressed traces at large `δ`, whose true peak may itself be
only ~1e-9 while the noise floor stays absolute.

**The first-peak time stops being a transport time.** At large `δ` the
far-end population still has a first local maximum, but its amplitude is
negligible: at `δ/t = 60`, `N = 8`, the first peak sits below
`0.5 ħ/t` while the largest far-side probability reached anywhere in the
window is about 1e-7. That early maximum is a fast small ripple, not the arrival of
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
