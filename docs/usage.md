# Usage

Environment and installation are in `CLAUDE.md`; the physics is in
`README.md`; conventions and numerical limits are in `methods.md`.

All three scripts are thin entry points: they parse arguments, call the
`sim` library and save output. Data goes to `results/` (gitignored),
figures to `figures/`. Both directories are created on demand and are
located relative to the repository, not the working directory.

## `scripts/compute_t.py`

Determines the coupling `t` from the O–H–O double well.

```
--r-oo FLOAT      O–O distance (Å)            required
--r-oh FLOAT      O–H bond length (Å)         required
--v-b FLOAT       barrier height (meV)        required
--domain FLOAT    half width L (Å)            default 2.0
--n-points INT    interior grid points M      default 4000
--n-states INT    states to compute           default 4
```

Prints `x₀`, the lowest levels, a five-row convergence table (grid
refinement at fixed domain, then domain enlargement at fixed `dx`), the
splitting, `t` in meV, and `ħ/t` in ps and fs. It **exits with an error**
if the splitting collapsed to zero or if it still drifts by more than 1%
between `M` and `2M`.

Writes `results/double_well.npz` (grid, levels, wavefunctions, `t`) and
`figures/double_well.png`: the potential with the doublet marked on top,
`ψ₀` and `ψ₁` below. The two doublet levels overlap visually because the
splitting is ~1 meV on a ~700 meV scale; the legend gives its value.
`ψ₀` even and `ψ₁` odd is the parity check from the README.

## `scripts/run_uniform.py`

Baseline dynamics on a uniform wire.

```
--n-sites INT        number of waters N        default 8
--t-max FLOAT        window in ħ/t             default 50
--n-times INT        time samples              default 5001
--coupling-mev FLOAT t in meV, optional        default none
```

Starts the proton on site 1, prints the first-peak time of `P_N`, and
with `--coupling-mev` also prints it in ps. Writes `results/uniform.npz`
and `figures/uniform.png`, which overlays all `N` site populations
against time with the first far-end peak marked. The pulse crossing the
wire roughly intact, then recurring, is the expected picture.

## `scripts/barrier_sweep.py`

The main experiment.

```
--n-sites INT         number of waters N              default 8
--b FLOAT             dipole offset in site spacings  default 1.5
--delta-min FLOAT     lowest δ/t                      default 0.1
--delta-max FLOAT     highest δ/t                     default 100
--n-delta INT         sweep points                    default 40
--log-spaced          log spacing (use --no-log-spaced for linear)
--t-max FLOAT         window in ħ/t                   default 200
--n-times INT         time samples                    default 20001
--fit-min-delta FLOAT lowest δ/t in the fit           default δ_max/5
--barrier-kcal FLOAT… barriers to extrapolate to      default 6 30
--coupling-mev FLOAT  t in meV, optional              default none
```

Prints a table of δ/t, the slow period, and the exclusion factor relative
to the `δ = 0` baseline; then the fitted power law with its `R²` and
largest residual, together with the `R²` a pure exponential would give
over the same window for comparison; then, if `--coupling-mev` is
supplied, the **extrapolated** crossing time and `1/T_slow` at each
requested barrier height. Without `--coupling-mev` the output stays in
reduced units and says so.

Writes `results/barrier_sweep.npz` (including the fit coefficients and a
note recording that anything beyond `δ_max` is extrapolated) and
`figures/barrier_sweep.png`:

- **top, the result**: slow period against δ/t on log–log, with the
  fitted power law and the `δ = 0` baseline;
- middle: first-peak time of `P_N`, which is only a transport time while
  the bottom panel is of order one — see `methods.md`;
- bottom: largest far-side probability reached inside the window.

Sweeping past about δ/t = 300 at `N = 8` exits with an explanation rather
than a traceback: the tunnelling doublet has underflowed double
precision.

## Reference case — PLACEHOLDER PARAMETERIZATION

These numbers exercise the pipeline end to end. **They are not the final
literature values** and every figure below will move once the
parameterization is settled.

```
python scripts/compute_t.py --r-oo 2.75 --r-oh 1.0 --v-b 500
```

| quantity | value |
| --- | --- |
| `x₀` | 0.375 Å |
| `E₀`, `E₁` | 163.164, 164.141 meV |
| `Δ = E₁ − E₀` | 0.9766 meV |
| `t` | 0.4883 meV |
| `ħ/t` | 1.348 ps |

With that coupling, the uniform `N = 8` wire gives a first-peak time of
5.04 ħ/t = 6.79 ps, and the barrier sweep gives an exclusion factor of
8.2e8 at δ/t = 100, with a fitted exponent near 5.8.

## Outstanding literature values

Everything in this list is currently supplied as a command-line argument,
so nothing is hardcoded and nothing blocks on it. When a value lands, set
it on the command line and the numbers above regenerate.

| value | used for | status |
| --- | --- | --- |
| `V_b` | double-well barrier height, `--v-b` | **TBD** — Scheiner ab initio H⁺(H₂O)ₙ potentials; 500 meV is a placeholder |
| `r_OH` | well half separation, `--r-oh` | **TBD** — 1.0 Å provisionally, from Pomès & Roux |
| `R_OO` | well half separation, `--r-oo` | **to confirm** — 2.75 Å from Pomès & Roux 1996b |
| `N` | chain length, `--n-sites` | **to confirm** — 8 from Pomès & Roux 2002 |
| barrier width / `b` | barrier profile, `--b` | **TBD** — to be fixed from the aquaporin PMF literature; 1.5 site spacings is a placeholder |
| barrier height range | sweep target, `--barrier-kcal` | roughly 6–30 kcal/mol; narrow once chosen |

What changes when these land: `t` and `ħ/t` scale with `V_b` and `x₀`
(roughly exponentially in `x₀`), which rescales **every** physical time in
the project, including the baseline crossing time and all extrapolated
numbers. The reduced-unit results — the exclusion factor against δ/t, the
fitted exponent, the shape of every figure — depend only on `N` and `b`,
so they survive a change of `V_b` or `R_OO` unchanged.
