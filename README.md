# Coherent Proton Transport Along a Single-File Water Wire
Here the goal is to apply a simple model from class to a more interesting system. I have chosen to model proton transport through water wires. In particular, I am using a Hückel model of an excess proton on a one-dimensional water wire (gramicidin A–like). Additionally, to understand proton exclusion in aquaporins, another channel protein with ~8-water 1D water wires, I apply a mid-chain energy barrier and observe how transport changes.

> **Status:** code complete. Parameterization is fixed from the literature (citations pending).
> `δ/t` ≈ 40–50 lies inside the numerically resolvable range, so the reported crossing times
> are computed directly rather than extrapolated.

## Scope
The model computes the **coherent, frozen-geometry limit** of excess-charge translocation along a pre-oriented water wire. Not included: solvent and O–O distance fluctuations, dissipation/dephasing, water reorientation (the "turn" step), applied fields, and escape into bulk (the chain is closed). Thus, the model is designed to capture the extent to which proton transport in water wires is controlled by quantum effects, by comparing the timescale of 'transport' to that in the literature.

## Model
We first construct our Hamiltonian in the site-basis. That is, site i represents the excess proton lying on the i-th water molecule in the wire. More precisely, we have

**Basis.** `|i⟩` = excess proton on water `i` (as H₃O⁺), in the ground vibrational state of its well, `i = 1, …, N`. One localized state per site.

**Hamiltonian.**
```
H = Σ_i ε_i |i⟩⟨i|  −  t Σ_i (|i⟩⟨i+1| + |i+1⟩⟨i|)
```
Note that this Hamiltonian is
- Real, symmetric, tridiagonal (Hermitian)
- **Sign convention:** off-diagonals are `−t`, with `t > 0`.
- **Uniform chain:** `ε_i = 0`. As in the two-level system, only energy differences matter, so we can zero the diagonal.
- **Barrier:** `ε_i = δ · f(i)`, a peaked profile centered mid-chain with `max f = 1`. Width set by `b`; height `δ` is swept. Profile form 1/(r^2+b^2), for fixed b representing the distance of the macrodipole from the center of the wire.
- **Initial state:** `|1⟩` (proton enters at one end).

**Reduced units.** `ħ = t = 1`. Energies in units of `t`, times in units of `ħ/t`. All simulations run in reduced units; physical units are applied afterward.

**Indexing.** Sites are 1-based in text, 0-based in code.

## Parameterization
- **N:** 8, from Pomès and Roux 2002.
- **R_OO:** 2.7 Å.
- **b:** 1.5 site spacings (≈4 Å off-axis), from a GlpF potential profile that decays to
  negligible ≈15 Å from the chain centre. The exclusion factor varies only ~4× over the
  defensible range b = 1.25–1.8, so the conclusion is insensitive to this choice.
- **We determine t from a 1D double well (quartic function):**
  - `V(x) = V_b [ (x/x₀)² − 1 ]²`, with `x₀ = (R_OO − 2 r_OH)/2`, `x` along the O–O axis, oxygens fixed.
  - `V_b` = 5.24 kcal/mol (227.23 meV) and `r_OH` = 1.05 Å, from CCSD(T) values (citation pending),
    giving `x₀` = 0.30 Å.
  - Solve the 1D time-independent Schrödinger equation by finite differences (proton mass; `ħ²/2m_p ≈ 2.08 meV·Å²`).
    - TODO: Write up appendix section on this
  - `t = (E₁ − E₀)/2`, backward from the two-level system results in class.
  - Report `t` at one `R_OO` value (t is roughly exponentially sensitive to `R_OO`).
  - **Result:** Δ = 17.48 meV, so `t` = 8.738 meV and `ħ/t` = 75.33 fs.
- **Double-well checks:** Δ converged under grid refinement and domain size; doublet well below the barrier top; `(ψ₀ ± ψ₁)/√2` localized in opposite wells; `E₂ − E₁ ≫ Δ`; implied O–H stretch frequency reasonable.
- **Conversion:** `ħ ≈ 0.658 meV·ps`.
- **Barrier height:** `δ` is the centre-minus-end offset, not the peak PMF. The GlpF profile
  is broader (≈30 Å) than the wire (19.2 Å), so the terminal waters sit at 11–21% of peak;
  a 10 kcal/mol peak gives `δ` ≈ 8–9 kcal/mol, i.e. `δ/t` ≈ 40–50.

## Method
1. Build both hamiltonians in reduced units.
2. Diagonalize (with a Hermitian solver).
3. Expansion coefficients: `c = Vᵀ ψ₀`.
4. Propagate: `ψ(t) = V e^{−iΛt} c`; site populations `P_i(t) = |ψ_i(t)|²`.

Exact at any time; no time-stepping, just like in the cases encountered in class. The uniform chain also has a closed-form solution (sine eigenvectors), used for validation.

## Observables
- **Baseline — first-arrival time of `P_N(t)`.** The uniform-wire crossing time. Not usable
  under a strong barrier, where the earliest peak in `P_N` is a fast low-amplitude ripple
  rather than an arrival.
- **Primary — crossing time `T_slow/2`.** `T_slow = 2π/Δ`, with `Δ` the splitting of the
  lowest (tunnelling-doublet) pair of eigenstates carrying appreciable weight. Note `T_slow`
  is a full there-and-back period, so the one-way crossing is half of it. Report
  `T_slow(δ)/T_slow(0)` as the exclusion factor.
- **Far-side probability `P_R(t) = Σ_{j>m} P_j(t)`** past the barrier centre `m`, reported as
  the maximum reached within a fixed window.
- **Not usable: the infinite-time average.** `P̄_j = Σ_n |c_n|² |v_n(j)|²` is exactly
  mirror-symmetric for this model, so `P̄_R` is exactly 1/2 for even `N` at every `δ` and the
  ratio `P̄_R(δ)/P̄_R(0)` is identically 1. The barrier slows the oscillation without breaking
  its symmetry, so an infinite-time average cannot see it. Retained as a validated sanity
  check only.

## Experiments
We analyze two cases. In the first, we model a uniform water wire containing N waters. The diagonal terms can, without loss of generality, be set to zero as was done in class. The "rate" computed in this experiment will be compared to more sophisticated models (TODO: as well as experiment?) to determine whether quantum mechanical, coherent transport contributes significantly to the proton transport rate. 

In the second case, we attempt to model an amazing phenomenon observed in aquaporins. Such channels are significantly impermeable to hydronium, despite being designed for water conduction. Previous studies identify an NPA-region electrostatic potential due to helix macrodipoles as the root cause of slowed proton transport through the membrane. To this end, we introduce non-uniform potential terms into the diagonal terms of our Hamiltonian matrix. This models a varying attraction or repulsion experienced by the excess proton at each site. Additionally, since the actual value of this potential varies substantially between different species of aquaporins, we sweep values of this potential relative to the coupling parameter. Moreover, we note that due to the proximity of sites, a charge at one site will necessarily impact nearby sites. Thus, we let the potential reach its maximum magnitude in the middle of the chain and decrease with 1/r^2 (as in the dipole potential). Of course, it won't go as 1/r^2 directly, but as 1/(r^2+b^2) for some fixed b. Additionally, the potential will be shifted such that position 1 (in 1-indexing) and N have 0 diagonal terms.

## Sanity checks

All are covered by the test suite.

- Norm equals 1 at all times.
- At `δ = 0`, numerics match the analytic uniform chain.
- `N = 2` matches the two-level (Rabi) result.
- Eigenbasis time average matches a long numerical time average.

## Directory layout

```
.
├── README.md
├── environment.yml         # mamba env: python, numpy, scipy, matplotlib, pytest
├── pyproject.toml
├── src/sim/
│   ├── double_well.py      # quartic potential, finite-difference TISE → t
│   ├── barrier.py          # 1/(r²+b²) site-energy profile f(i)
│   ├── hamiltonian.py      # H from site energies; analytic uniform-chain solution
│   ├── propagate.py        # eigendecomposition propagation, site populations
│   ├── observables.py      # P_R, first-peak time, time averages, slow period
│   └── units.py            # reduced ↔ physical conversions
├── scripts/
│   ├── compute_t.py        # t (meV) and ħ/t (fs), with convergence checks
│   ├── run_uniform.py      # baseline P_i(t)
│   ├── barrier_sweep.py    # observables vs δ
│   └── summary_figure.py   # the combined write-up figure
├── tests/                  # 1035 tests, written against the docstring contracts
├── docs/                   # methods and usage notes
├── results/                # generated data (gitignored)
└── figures/
```

## Usage

```bash
mamba env create -f environment.yml
mamba activate qm_project
pip install -e . --no-deps

python scripts/compute_t.py                      # defaults to the literature values
python scripts/run_uniform.py --coupling-mev 8.73807
python scripts/barrier_sweep.py --coupling-mev 8.73807
python scripts/summary_figure.py                 # writes figures/summary.png

python -m pytest --tb=line --ignore=tests/drafting
```

See `docs/methods.md` for conventions, the symmetry result, and numerical limits, and
`docs/usage.md` for the full command-line options.

## References
- Pomès, R.; Roux, B. *Biophys. J.* **2002**, *82*, 2304: H⁺ conduction in the gramicidin A water wire.
- Rosenberg, P. A.; Finkelstein, A. *J. Gen. Physiol.* **1978**, *72*, 341: number of waters in the gramicidin A pore.
- de Groot, B. L.; Frigato, T.; Helms, V.; Grubmüller, H. *J. Mol. Biol.* **2003**, *333*, 279: electrostatic proton-exclusion barrier in aquaporin-1.
- Scheiner, S. *J. Am. Chem. Soc.* **1981**, *103*, 315: proton-transfer potentials in H⁺(H₂O)ₙ chains.
