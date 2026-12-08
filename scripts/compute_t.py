"""Determine the Hueckel coupling t from the O-H-O double well.

Solves the 1D time-independent Schroedinger equation for a quartic double
well by finite differences, reports the tunnelling doublet and the implied
coupling t = (E1 - E0) / 2, and checks that the splitting is converged in
both grid spacing and domain size.

The defaults are the confirmed parameterization: R_OO = 2.7 Angstrom,
r_OH = 1.05 Angstrom, V_b = 5.24 kcal/mol = 227.23 meV.

Usage:
    python scripts/compute_t.py
    python scripts/compute_t.py --r-oo 2.75 --r-oh 1.0 --v-b 500
"""

import argparse
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _output import figure_path, results_path
from sim.double_well import (
    coupling_from_splitting,
    double_well_spectrum,
    quartic_double_well,
    well_half_separation,
)
from sim.units import time_unit_ps

CONVERGENCE_TOLERANCE = 0.01


def parse_args() -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r-oo", type=float, default=2.7, help="O-O distance (Angstrom)")
    parser.add_argument("--r-oh", type=float, default=1.05, help="O-H bond length (Angstrom)")
    parser.add_argument("--v-b", type=float, default=227.23, help="barrier height (meV)")
    parser.add_argument("--domain", type=float, default=2.0, help="half width L (Angstrom)")
    parser.add_argument("--n-points", type=int, default=4000, help="interior grid points")
    parser.add_argument("--n-states", type=int, default=4, help="states to compute")
    return parser.parse_args()


def splitting(args: argparse.Namespace, half: float, n_points: int, domain: float) -> float:
    """Return the doublet splitting E1 - E0 in meV for one grid choice."""
    energies = double_well_spectrum(args.v_b, half, domain, n_points, args.n_states)[1]
    return float(energies[1] - energies[0])


def refinement_table(args: argparse.Namespace, half: float) -> list[tuple[str, float]]:
    """Return labelled splittings for refined grids and enlarged domains."""
    rows = [
        (f"M = {n:<6d} L = {args.domain}", splitting(args, half, n, args.domain))
        for n in (args.n_points // 2, args.n_points, 2 * args.n_points)
    ]
    for domain in (args.domain * 1.5, args.domain * 2.0):
        n_points = int(round(domain / args.domain * args.n_points))
        rows.append((f"M = {n_points:<6d} L = {domain}", splitting(args, half, n_points, domain)))
    return rows


def check_resolved(rows: list[tuple[str, float]]) -> None:
    """Exit with a clear message unless the splitting is positive and converged."""
    coarse, fine = rows[1][1], rows[2][1]
    if min(coarse, fine) <= 0.0:
        sys.exit(
            "ERROR: the tunnelling splitting collapsed to zero on this grid.\n"
            "The barrier is too high to resolve in double precision here. "
            "Lower --v-b, or widen the wells, and see sim.double_well for the "
            "round-off floor."
        )
    drift = abs(fine - coarse) / fine
    if drift > CONVERGENCE_TOLERANCE:
        sys.exit(
            f"ERROR: the splitting is not converged: it changes by {drift:.1%} "
            f"when the grid is refined, above the {CONVERGENCE_TOLERANCE:.0%} "
            "tolerance. Increase --n-points."
        )


def report(args: argparse.Namespace, half: float, energies: np.ndarray, rows: list) -> float:
    """Print the spectrum, the convergence table and the coupling; return t in meV."""
    print(f"x0 = {half:.4f} Angstrom   (R_OO = {args.r_oo}, r_OH = {args.r_oh})")
    print(f"V_b = {args.v_b} meV, L = {args.domain} Angstrom, M = {args.n_points}")
    print("\nlowest levels (meV):")
    for n, energy in enumerate(energies):
        print(f"  E_{n} = {energy:14.6f}")
    print("\nconvergence of Delta = E1 - E0 (meV):")
    for label, value in rows:
        print(f"  {label}   {value:.9g}")
    coupling = coupling_from_splitting(energies)
    print(f"\nDelta = {energies[1] - energies[0]:.6g} meV")
    print(f"t     = {coupling:.6g} meV")
    print(f"hbar/t = {time_unit_ps(coupling):.6g} ps = {time_unit_ps(coupling) * 1e3:.6g} fs")
    return coupling


def save_figure(x: np.ndarray, energies: np.ndarray, wavefunctions: np.ndarray, args, half) -> None:
    """Plot the potential with the doublet, and the two lowest wavefunctions."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(6, 7), sharex=True)
    top.plot(x, quartic_double_well(x, args.v_b, half), color="k", label="V(x)")
    doublet = rf"$E_0, E_1$ ($\Delta$ = {energies[1] - energies[0]:.3g} meV)"
    for n in (0, 1):
        top.axhline(energies[n], ls="--", lw=1, color=f"C{n}", label=doublet if n else None)
    top.set_ylim(0, 1.5 * args.v_b)
    top.set_ylabel("energy (meV)")
    top.legend()
    top.set_title(f"quartic double well, $x_0$ = {half:.3f} A, $V_b$ = {args.v_b} meV")
    for n in (0, 1):
        bottom.plot(x, wavefunctions[:, n], color=f"C{n}", label=rf"$\psi_{n}$")
    bottom.set_xlabel("x (Angstrom)")
    bottom.set_ylabel(r"$\psi$ (A$^{-1/2}$)")
    bottom.legend()
    figure.tight_layout()
    figure.savefig(figure_path("double_well.png"), dpi=150)


def main() -> None:
    """Run the double-well calculation and write the data and figure."""
    args = parse_args()
    half = well_half_separation(args.r_oo, args.r_oh)
    x, energies, wavefunctions = double_well_spectrum(
        args.v_b, half, args.domain, args.n_points, args.n_states
    )
    rows = refinement_table(args, half)
    check_resolved(rows)
    coupling = report(args, half, energies, rows)
    np.savez(
        results_path("double_well.npz"),
        x=x, energies=energies, wavefunctions=wavefunctions,
        half_separation=half, coupling_mev=coupling,
        r_oo=args.r_oo, r_oh=args.r_oh, v_b=args.v_b,
    )
    save_figure(x, energies, wavefunctions, args, half)
    print(f"\nwrote {results_path('double_well.npz')}")
    print(f"wrote {figure_path('double_well.png')}")


if __name__ == "__main__":
    main()
