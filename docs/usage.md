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
--r-oo FLOAT      O–O distance (Å)            default 2.7
--r-oh FLOAT      O–H bond length (Å)         default 1.05
--v-b FLOAT       barrier height (meV)        default 227.23
--domain FLOAT    half width L (Å)            default 2.0
--n-points INT    interior grid points M      default 4000
--n-states INT    states to compute           default 4
```

The three physical defaults are the confirmed parameterization, so
`python scripts/compute_t.py` with no arguments reproduces the values
used for the results.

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
--delta-max FLOAT     highest δ/t                     default 60
--n-delta INT         sweep points                    default 40
--log-spaced          log spacing (use --no-log-spaced for linear)
--t-max FLOAT         window in ħ/t                   default 200
--n-times INT         time samples                    default 20001
--fit-min-delta FLOAT lowest δ/t in the fit           default δ_max/5
--barrier-kcal FLOAT… barrier heights to report at    default 8 9
--trace-periods FLOAT beat periods for the cross-check default 20
--coupling-mev FLOAT  t in meV, optional              default none
```

Prints a table of δ/t, the slow period, the exclusion factor relative to
the `δ = 0` baseline, and the same period measured independently off the
`P_R(t)` spectrum with their ratio; then the fitted power law with its
`R²` and largest residual, together with the `R²` a pure exponential
would give over the same window for comparison; then, if
`--coupling-mev` is supplied, the crossing time and `1/T_slow` at each
requested barrier height, marked `MEASURED` when the point lies inside
the swept range and `EXTRAPOLATED` when it does not. With the confirmed
parameterization both requested heights are measured. Without
`--coupling-mev` the output stays in reduced units and says so.

Writes `results/barrier_sweep.npz` (including the fit coefficients and a
note recording that anything beyond `δ_max` is extrapolated) and
`figures/barrier_sweep.png`:

- **top, the result**: slow period against δ/t on log–log, with the
  `P_R(t)` cross-check overlaid as crosses, the fitted power law, and the
  `δ = 0` baseline;
- middle: first-peak time of `P_N`, which is only a transport time while
  the bottom panel is of order one — see `methods.md`;
- bottom: largest far-side probability reached inside the window.

Sweeping past about δ/t = 300 at `N = 8` exits with an explanation rather
than a traceback: the tunnelling doublet has underflowed double
precision. The physical point sits at δ/t ≈ 40–45, well inside that
limit.

## Confirmed parameterization and results

```
python scripts/compute_t.py
python scripts/run_uniform.py --coupling-mev 8.73807
python scripts/barrier_sweep.py --coupling-mev 8.73807
```

| quantity | value |
| --- | --- |
| `R_OO`, `r_OH` | 2.7 Å, 1.05 Å, giving `x₀` = 0.30 Å |
| `V_b` | 5.24 kcal/mol = 227.23 meV |
| `E₀`, `E₁` | 121.832, 139.308 meV (both below `V_b`) |
| `Δ = E₁ − E₀` | 17.476 meV |
| `t` | 8.7381 meV |
| `ħ/t` | 75.33 fs |
| `N`, `b` | 8, 1.5 site spacings |
| `δ` | 8–9 kcal/mol centre minus end, i.e. δ/t ≈ 39.7–44.7 |

Baseline uniform wire: first peak of `P_8` at 5.041 ħ/t = 0.380 ps.

Barrier at the physical height: `T_slow` = 6.2e7 to 1.2e8 ħ/t, that is
4.7 to 9.4 µs for the full there-and-back period, so a **one-way crossing
time of 2.3 to 4.7 µs**. The exclusion factor against the uniform wire is
3.4e6 to 6.9e6 and is unaffected by that factor of two. Both values are
measured, not extrapolated. The fitted exponent over the upper range is
5.63. See `methods.md` on the period-versus-crossing-time distinction.

These are order-of-magnitude statements about a frozen, closed,
dissipationless chain; `1/T_slow` is an upper bound on what coherent
tunnelling could contribute, not a transport rate. See `methods.md`.

## Outstanding items

The values are settled; only their citations are still to be added, and
the user is supplying those.

| value | used for | status |
| --- | --- | --- |
| `V_b` = 227.23 meV | `--v-b` | value confirmed (CCSD(T)); **citation pending** |
| `r_OH` = 1.05 Å | `--r-oh` | value confirmed; **citation pending** |
| `R_OO` = 2.7 Å | `--r-oo` | value confirmed; **citation pending** |
| `N` = 8 | `--n-sites` | confirmed |
| `b` = 1.5 | `--b` | confirmed, derived from the GlpF profile decay length |
| `δ` = 8–9 kcal/mol | `--barrier-kcal` | confirmed, centre minus end |

Nothing is hardcoded in `src/`; every one of these reaches the library
through a command-line argument. If a value is revised, `t` and `ħ/t`
rescale with `V_b` and `x₀` (roughly exponentially in `x₀`), which moves
every physical time in the project. The reduced-unit results — the
exclusion factor against δ/t, the fitted exponent, the shape of every
figure — depend only on `N` and `b` and are unaffected.
