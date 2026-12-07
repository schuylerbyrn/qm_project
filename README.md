# Coherent Proton Transport Along a Single-File Water Wire
Here the goal is to apply a simple model from class to a more interesting system. I have chosen to model proton transport through water wires. In particular, I am using a Hückel model of an excess proton on a one-dimensional water wire (gramicidin A–like). Additionally, to understand proton exclusion in aquqporins, another channel protein with ~8-water 1D water wires, I apply a mid-chain energy barrier inspired and observe how transport changes.

> **Status:** in development. The layout below is planned; literature values marked TBD are still being chosen.

## Scope
The model computes the **coherent, frozen-geometry limit** of excess-charge translocation along a pre-oriented water wire. Not included: solvent and O–O distance fluctuations, dissipation/dephasing, water reorientation (the "turn" step), applied fields, and escape into bulk (the chain is closed). Thus, the model is designed to capture the extent to which proton transport in water wires is controlled by quantum effects, by comparing the timescale of 'transport' to that in the literature.

## Model
We first construct our Hamiltonian in the site-basis. That is, site i represents the excess proton lying on the i-th water molecule in the wire. More precisely, we have

**Basis.** `|i⟩` = excess proton on water `i` (as H₃O⁺), in the ground vibrational state of its well, `i = 1, …, N`. One localized state per site.

**Hamiltonian.**
```
H = Σ_i ε_i |i⟩⟨i|  −  t Σ_i (|i⟩⟨i+1| + |i+1⟩⟨i|)
```
Note that this Hamitonian is
- Real, symmetric, tridiagonal (Hermitian)
- **Sign convention:** off-diagonals are `−t`, with `t > 0`.
- **Uniform chain:** `ε_i = 0`. As in the two-level system, only energy differences matter, so we can zero the diagonal.
- **Barrier:** `ε_i = δ · f(i)`, a peaked profile centered mid-chain with `max f = 1`. Width fixed from the aquaporin PMF literature (TBD); height `δ` is swept. Profile form 1/(r^2+b^2), for fixed b representing the distance of the macrodipole from the center of the wire.
- **Initial state:** `|1⟩` (proton enters at one end).

**Reduced units.** `ħ = t = 1`. Energies in units of `t`, times in units of `ħ/t`. All simulations run in reduced units; physical units are applied afterward.

**Indexing.** Sites are 1-based in text, 0-based in code.

## Parameterization
- **N:** 8 from Pomes and Roux 2002 (TODO: Check).
- **R_OO:** 2.75 for Pomes and Roux 1996b (TODO: Check).
- **We determien t from a 1D double well (quartic function):**
  - `V(x) = V_b [ (x/x₀)² − 1 ]²`, with `x₀ = (R_OO − 2 r_OH)/2`, `x` along the O–O axis, oxygens fixed.
  - `V_b` and `r_OH` at the chosen `R_OO` from Scheiner's ab initio H⁺(H₂O)ₙ potentials (TODO: find).
    - It appears that r_OH should be 1.0 based on Pomes and Roux
    - TODO: Still looking for this, though
  - Solve the 1D time-independent Schrödinger equation by finite differences (proton mass; `ħ²/2m_p ≈ 2.08 meV·Å²`).
    - TODO: Write up appendix section on this
  - `t = (E₁ − E₀)/2`, backward from the two-level system results in class.
  - Report `t` at one `R_OO` value (t is roughly exponentially sensitive to `R_OO`).
- **Double-well checks:** Δ converged under grid refinement and domain size; doublet well below the barrier top; `(ψ₀ ± ψ₁)/√2` localized in opposite wells; `E₂ − E₁ ≫ Δ`; implied O–H stretch frequency reasonable.
- **Conversion:** `ħ ≈ 0.658 meV·ps`.
- **Barrier height:** literature range (roughly 6–30 kcal/mol), expressed as `δ/t`.

## Method
1. Build both hamiltonians in reduced units.
2. Diagonalize (with a Hermitian solver).
3. Expansion coefficients: `c = Vᵀ ψ₀`.
4. Propagate: `ψ(t) = V e^{−iΛt} c`; site populations `P_i(t) = |ψ_i(t)|²`.

Exact at any time; no time-stepping, just like in the cases encountered in class. The uniform chain also has a closed-form solution (sine eigenvectors), used for validation.

## Observables
All are computed from `P_i(t)`.
- **Primary — first-peak time of `P_N(t)`.** Meaningful for the baseline and weak barriers.
- **Time-averaged far-side probability.** `P_R(t) = Σ_{j>m} P_j(t)` past the barrier center `m`; infinite-time average `P̄_j = Σ_n |c_n|² |v_n(j)|²` (no degeneracies in a tridiagonal `H`). Report `P̄_R(δ)/P̄_R(0)`.
- **Slow oscillation period of `P_R(t)` at large δ.** Effective crossing time across the barrier.

## Experiments
We analyze two cases. In the first, we model a uniform water wire containing N waters. The diagonal terms can, without loss of generality, be set to zero as was done in class. The "rate" computed in this experiment will be compared to more sophisticated models (TODO: as well as experiment?) to determine whether quantum mechanical, coherent transport contributes significantly to the proton transport rate. 

In the second case, we attempt to model an amazing phenomenon observed in aquaporins. Such chanels are significantly impermeable to hydronium, despite being designed for water conduction. Previous studies identify an NPA-region electrostatic potential due to helix macrodipoles as the root cause of slowed proton transport through the membrane. To this end, we introduce non-uniform potential terms into the diagonal terms of our Hamiltonian matrix. This models a varying attraction or repulsion experienced by the excess proton at each cite. Additionally, since the actual value of this potential varies substantially between different species of aquaporins, we sweep values of this potential relative to the couplling parameter. Moreover, we note that due to the proximity of sites, a charge at one site will necessarily impact nearby sites. Thus, we let the potential reach its maximum magnitude in the middle of the chain and decrease with 1/r^2 (as in the dipole potential). Of course, it won't with with 1/r^2 directy, but with 1/(r^2+b^2) for some fixed b. Additionallly, the potential will be shifted such that position 1 (in 1-indexing) and N have 0 diagonal terms.

## Sanity checks (DELETE LATER, probably)

- Norm equals 1 at all times.
- At `δ = 0`, numerics match the analytic uniform chain.
- `N = 2` matches the two-level (Rabi) result.
- Eigenbasis time average matches a long numerical time average.

## Directory layout (TENTATIVE)

```
.
├── README.md
├── environment.yml         # mamba env: python, numpy, scipy, matplotlib, pytest
├── src/
│   ├── double_well.py      # quartic potential, finite-difference TISE → t
│   ├── barrier.py          # peaked site-energy profiles f(i)
│   ├── hamiltonian.py      # H(N, eps profile), reduced units
│   ├── propagate.py        # eigendecomposition propagation
│   └── observables.py      # P_i, first-peak time, P_R, time averages
├── scripts/
│   ├── compute_t.py        # t (meV) and ħ/t (fs) for chosen R_OO
│   ├── run_uniform.py      # baseline P_i(t)
│   └── barrier_sweep.py    # observables vs δ/t
├── tests/
│   └── test_checks.py      # sanity checks above
└── figures/
```

## Usage (TENTATIVE)

```bash
mamba env create -f environment.yml
mamba activate water-wire
python scripts/compute_t.py --R_OO <angstrom>
python scripts/run_uniform.py --N <N>
python scripts/barrier_sweep.py --N <N> --width <sites>
python -m pytest tests/
```

## References
- Pomès, R.; Roux, B. *Biophys. J.* **2002**, *82*, 2304: H⁺ conduction in the gramicidin A water wire.
- Rosenberg, P. A.; Finkelstein, A. *J. Gen. Physiol.* **1978**, *72*, 341: number of waters in the gramicidin A pore.
- de Groot, B. L.; Frigato, T.; Helms, V.; Grubmüller, H. *J. Mol. Biol.* **2003**, *333*, 279: electrostatic proton-exclusion barrier in aquaporin-1.
- Scheiner, S. *J. Am. Chem. Soc.* **1981**, *103*, 315: proton-transfer potentials in H⁺(H₂O)ₙ chains.
