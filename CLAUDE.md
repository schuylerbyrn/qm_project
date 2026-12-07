# QM final project

The project definition (physics, goals, deliverables) is in the README, imported here: @README.md

`README.md` is mine. Don't edit it unless I ask.

Stack: Python 3.12, NumPy, Matplotlib, pytest.

## Environment and commands
- Environment: the mamba env `qm_project`, defined in `environment.yml` and activated before Claude Code starts. Don't create other environments, and don't use plain `pip install` for dependencies.
- Add a dependency: `mamba install -n qm_project -c conda-forge <pkg>`, then add it to `environment.yml`.
- Install this package (once): `pip install -e . --no-deps` (the package lives in `src/sim/`)
- Run a simulation: `python scripts/<name>.py`
- Run the test suite: `python -m pytest --tb=line --ignore=tests/drafting`
- View a module's interface: `python -m pydoc sim.<module>`

## Layout
- `src/sim/`: library code. All physics and numerics live here.
- `scripts/`: thin entry points that set parameters, call `sim`, and save output. No physics logic.
- `tests/`: the real test suite, written only by the tester agent.
- `tests/drafting/`: the writer's temporary scratch tests. Gitignored, deleted at the end of each writer run, and never read by the tester.
- `docs/`: brief methods and usage notes. Describe behavior and assumptions, never paste implementation code.
- `results/`: generated data (gitignored). `figures/`: final figures (committed).

## Code style
Lean simple. When two designs are both clear, pick the one with fewer classes, layers, and lines.
- Use a class only when it bundles state with the behavior that operates on it, e.g. a Hamiltonian that holds its parameters. Otherwise write a plain function. Prefer `@dataclass` for classes that mostly hold data.
- Use inheritance only when at least two concrete variants exist now, not hypothetically, and keep it one level deep (one abstract base plus its implementations).
- Don't write an abstract base with a single implementation, and don't add factories, registries, or other patterns for their own sake.
- Each function works at a single level of abstraction. A reader should understand it from the names it calls without opening them. Keep function bodies to about 15 lines or fewer; extract a well-named helper instead of nesting logic.
- Names state intent: `ground_state_energy()`, not `calc()`.
- Readability comes first, but don't be wasteful. Matrices are at most about 20x20, so:
  - use `numpy.linalg.eigh` for Hermitian matrices;
  - don't rebuild a matrix inside a loop when it doesn't change;
  - use a NumPy call instead of a Python loop when it's equally readable;
  - add no caching, numba, or Cython.
- Type hints on every public signature.
- No hardcoded absolute paths. Scripts write only to `results/` and `figures/`. Seed every RNG explicitly.

## Docstrings are the specification
The tester agent never sees implementations, only signatures and docstrings, which it reads with pydoc. Every public docstring is therefore a contract and must be complete enough to test against. Use NumPy style and include:
- Parameters: type, shape, units, valid range.
- Returns: type, shape, units, ordering (e.g. "eigenvalues ascending"), and normalization or phase conventions.
- Raises: which exceptions, and under what conditions.
- Invariants and known limits (e.g. "reduces to the harmonic oscillator spectrum when coupling = 0").

Write or update the docstring before the implementation. If behavior changes, update the docstring in the same commit.

## Agents and workflow
Two subagents live in `.claude/agents/`. `writer` implements `src/` and `scripts/`, and `tester` writes and runs `tests/`. The main session orchestrates and never writes code or tests itself.

1. Delegate an iteration of implementation to `writer`.
2. After every writer iteration, delegate to `tester`. The tester writes or extends tests for the changed modules and runs the full suite. The writer's drafting tests are not a substitute for this step.
3. Relay the tester's report to `writer` unedited. Never pass source code or test code between the agents. The only messages passed between them are failure reports (tester to writer) and interface-level change summaries (writer to tester).
4. Repeat until all tests pass. If the tester reports an ambiguous docstring, the writer fixes the docstring first.
5. Run the agents one at a time, never in parallel, because they share one git working tree.

## Commits
- Commit after each coherent, working unit (a class, a group of related functions, a test file), not one large commit at the end.
- Start messages with `feat:`, `fix:`, `docs:`, or `test:`, followed by a one-line summary.
- Stage specific paths. Never `git add -A` or `git add .`.
- Never commit `tests/drafting/`, `results/` data, `CLAUDE.local.md`, or `.claude/settings.local.json`.
- Never push. I push manually.
