"""Sweep the mid-chain barrier height and measure proton exclusion.

Builds the aquaporin-like dipole barrier on an N-site wire, sweeps its
height delta in units of the coupling t, and reports the slow oscillation
period of the dynamics -- the primary observable. The ratio of that period
to its delta = 0 value is the proton-exclusion factor.

Secondary diagnostics: the first-peak time of the far-end population where
one exists inside the window, and the largest far-side probability reached
inside the window.

Usage:
    python scripts/barrier_sweep.py --n-sites 8 --b 1.5
"""

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _output import figure_path, results_path
from sim.barrier import dipole_barrier_profile
from sim.hamiltonian import chain_hamiltonian
from sim.observables import far_side_probability, first_peak_time, slow_oscillation_period
from sim.propagate import localized_state, propagate, site_populations


def parse_args() -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sites", type=int, default=8, help="number of waters N")
    parser.add_argument("--b", type=float, default=1.5, help="dipole offset in site spacings")
    parser.add_argument("--delta-min", type=float, default=0.1, help="lowest delta/t")
    parser.add_argument("--delta-max", type=float, default=100.0, help="highest delta/t")
    parser.add_argument("--n-delta", type=int, default=40, help="sweep points")
    parser.add_argument(
        "--log-spaced", action=argparse.BooleanOptionalAction, default=True,
        help="space delta logarithmically (default) or linearly",
    )
    parser.add_argument("--t-max", type=float, default=200.0, help="window in units of hbar/t")
    parser.add_argument("--n-times", type=int, default=20001, help="time samples")
    return parser.parse_args()


def delta_grid(args: argparse.Namespace) -> np.ndarray:
    """Return the swept barrier heights, log-spaced unless asked otherwise."""
    if args.log_spaced:
        return np.logspace(np.log10(args.delta_min), np.log10(args.delta_max), args.n_delta)
    return np.linspace(args.delta_min, args.delta_max, args.n_delta)


def observables_at(args: argparse.Namespace, delta: float, times: np.ndarray) -> tuple:
    """Return (slow period, first-peak time or nan, max far-side probability) for one delta."""
    profile = dipole_barrier_profile(args.n_sites, args.b)
    hamiltonian = chain_hamiltonian(delta * profile)
    initial = localized_state(args.n_sites, 0)
    populations = site_populations(propagate(hamiltonian, initial, times))
    period = slow_oscillation_period(hamiltonian, initial)
    return period, _peak_time_or_nan(times, populations[:, -1]), float(
        far_side_probability(populations).max()
    )


def _peak_time_or_nan(times: np.ndarray, trace: np.ndarray) -> float:
    """Return the first-peak time, or nan when the window contains no peak."""
    try:
        return first_peak_time(times, trace)
    except ValueError:
        return float("nan")


def reference_period(args: argparse.Namespace) -> float:
    """Return the slow oscillation period of the uniform chain, delta = 0."""
    return slow_oscillation_period(
        chain_hamiltonian(np.zeros(args.n_sites)), localized_state(args.n_sites, 0)
    )


def report(deltas: np.ndarray, periods: np.ndarray, baseline: float) -> None:
    """Print the exclusion factor across the sweep."""
    print(f"slow period at delta = 0: {baseline:.6g} hbar/t")
    print("\n  delta/t      T_slow (hbar/t)   exclusion factor")
    for delta, period in zip(deltas, periods):
        print(f"  {delta:10.4g}   {period:15.6g}   {period / baseline:15.6g}")
    print(f"\nproton-exclusion factor at delta/t = {deltas[-1]:.4g}: "
          f"{periods[-1] / baseline:.6g}")


def save_figure(deltas, periods, peak_times, max_far, baseline, args) -> None:
    """Plot the slow period, the first-peak time and the far-side maximum."""
    figure, axes = plt.subplots(3, 1, figsize=(6, 9), sharex=True)
    axes[0].loglog(deltas, periods, "o-", ms=3)
    axes[0].axhline(baseline, color="k", ls=":", lw=1, label=r"$\delta = 0$ baseline")
    axes[0].set_ylabel(r"slow period $T$ ($\hbar/t$)")
    axes[0].set_title(f"barrier sweep, N = {args.n_sites}, b = {args.b} (reduced units)")
    axes[0].legend()
    finite = np.isfinite(peak_times)
    axes[1].loglog(deltas[finite], peak_times[finite], "s-", ms=3, color="C1")
    axes[1].set_ylabel(r"first peak of $P_N$ ($\hbar/t$)")
    axes[1].annotate(
        f"undefined for {np.sum(~finite)} of {deltas.size} points "
        f"(no peak within t_max = {args.t_max:g}).\n"
        "Only a transport time while max $P_R$ (below) is of order one;\n"
        "at large $\\delta$ it is a negligible ripple, not arrival.",
        xy=(0.03, 0.06), xycoords="axes fraction", fontsize="small",
    )
    axes[2].loglog(deltas, max_far, "^-", ms=3, color="C2")
    axes[2].set_ylabel(r"max $P_R$ in window")
    axes[2].set_xlabel(r"barrier height $\delta / t$")
    figure.tight_layout()
    figure.savefig(figure_path("barrier_sweep.png"), dpi=150)


def main() -> None:
    """Run the barrier sweep and write the data and figure."""
    args = parse_args()
    deltas = delta_grid(args)
    times = np.linspace(0.0, args.t_max, args.n_times)
    periods, peak_times, max_far = np.array(
        [observables_at(args, delta, times) for delta in deltas]
    ).T
    baseline = reference_period(args)
    report(deltas, periods, baseline)
    np.savez(
        results_path("barrier_sweep.npz"),
        deltas=deltas, periods=periods, first_peak_times=peak_times,
        max_far_side=max_far, baseline_period=baseline,
        n_sites=args.n_sites, b=args.b,
    )
    save_figure(deltas, periods, peak_times, max_far, baseline, args)
    print(f"\nwrote {results_path('barrier_sweep.npz')}")
    print(f"wrote {figure_path('barrier_sweep.png')}")


if __name__ == "__main__":
    main()
