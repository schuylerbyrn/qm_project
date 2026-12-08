"""Baseline coherent transport along a uniform water wire.

Propagates the excess proton from site 1 along a uniform N-site chain in
reduced units, reports the first-peak time of the far-end population, and
plots every site population against time.

Usage:
    python scripts/run_uniform.py --n-sites 8
    python scripts/run_uniform.py --n-sites 8 --coupling-mev 0.4883
"""

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _output import figure_path, results_path
from sim.hamiltonian import chain_hamiltonian
from sim.observables import first_peak_time
from sim.propagate import localized_state, propagate, site_populations
from sim.units import time_unit_ps


def parse_args() -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sites", type=int, default=8, help="number of waters N")
    parser.add_argument("--t-max", type=float, default=50.0, help="window in units of hbar/t")
    parser.add_argument("--n-times", type=int, default=5001, help="time samples")
    parser.add_argument("--coupling-mev", type=float, default=None, help="t in meV, for ps output")
    return parser.parse_args()


def report(args: argparse.Namespace, peak_time: float) -> None:
    """Print the first-peak time in reduced units and, if asked, in picoseconds."""
    print(f"uniform chain, N = {args.n_sites}, window [0, {args.t_max}] hbar/t")
    print(f"first-peak time of P_N: {peak_time:.6g} hbar/t")
    if args.coupling_mev is not None:
        unit_ps = time_unit_ps(args.coupling_mev)
        print(f"  with t = {args.coupling_mev} meV: hbar/t = {unit_ps:.6g} ps")
        print(f"  first-peak time: {peak_time * unit_ps:.6g} ps")


def save_figure(times: np.ndarray, populations: np.ndarray, peak_time: float, n_sites: int) -> None:
    """Plot every site population against time, marking the far-end first peak."""
    figure, axes = plt.subplots(figsize=(7, 4))
    for site in range(n_sites):
        axes.plot(times, populations[:, site], lw=1.2, label=f"site {site + 1}")
    axes.axvline(peak_time, color="k", ls=":", lw=1, label="first peak of $P_N$")
    axes.set_xlabel(r"time ($\hbar/t$, reduced units)")
    axes.set_ylabel("site population $P_i$")
    axes.set_title(f"uniform water wire, N = {n_sites}")
    axes.legend(ncol=2, fontsize="small")
    figure.tight_layout()
    figure.savefig(figure_path("uniform.png"), dpi=150)


def main() -> None:
    """Propagate the uniform chain and write the data and figure."""
    args = parse_args()
    hamiltonian = chain_hamiltonian(np.zeros(args.n_sites))
    times = np.linspace(0.0, args.t_max, args.n_times)
    populations = site_populations(
        propagate(hamiltonian, localized_state(args.n_sites, 0), times)
    )
    peak_time = first_peak_time(times, populations[:, -1])
    report(args, peak_time)
    np.savez(
        results_path("uniform.npz"),
        times=times, populations=populations,
        n_sites=args.n_sites, first_peak_time=peak_time,
    )
    save_figure(times, populations, peak_time, args.n_sites)
    print(f"\nwrote {results_path('uniform.npz')}")
    print(f"wrote {figure_path('uniform.png')}")


if __name__ == "__main__":
    main()
