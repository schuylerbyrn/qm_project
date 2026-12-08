"""Consolidated summary figure for the write-up, in physical units.

Three stacked panels: the uniform-wire dynamics in femtoseconds, then the
slow oscillation period and the largest far-side probability against the
barrier height in kcal/mol. Every axis carries a physical unit; nothing
is left in reduced units.

Usage:
    python scripts/summary_figure.py
    python scripts/summary_figure.py --coupling-mev 8.73807 --n-sites 8
"""

import argparse
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _output import figure_path, results_path
from sim.barrier import dipole_barrier_profile
from sim.hamiltonian import chain_hamiltonian
from sim.observables import far_side_probability, first_peak_time, slow_oscillation_period
from sim.propagate import localized_state, propagate, site_populations
from sim.units import reduced_barrier_height, time_unit_ps

SHOWN_SITES = (1, 2, 4, 8)
CROSSING_COLOR = "C0"
ARRIVAL_COLOR = "navy"
FAR_SIDE_COLOR = "C2"
LITERATURE_BARRIER_KCAL = (8.0, 9.0)



def parse_args() -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sites", type=int, default=8, help="number of waters N")
    parser.add_argument("--b", type=float, default=1.5, help="dipole offset in site spacings")
    parser.add_argument("--coupling-mev", type=float, default=8.73807, help="t in meV")
    parser.add_argument("--t-max-fs", type=float, default=1500.0, help="top-panel window (fs)")
    parser.add_argument("--n-times", type=int, default=20001, help="time samples")
    parser.add_argument("--kcal-min", type=float, default=0.1, help="lowest barrier (kcal/mol)")
    parser.add_argument("--kcal-max", type=float, default=20.0, help="highest barrier (kcal/mol)")
    parser.add_argument("--n-delta", type=int, default=40, help="sweep points")
    parser.add_argument("--arrival-samples", type=int, default=40001,
                        help="samples per slow period for the measured arrival")
    return parser.parse_args()


def uniform_dynamics(args: argparse.Namespace, fs_per_unit: float) -> tuple:
    """Return (times in fs, site populations) for the uniform wire."""
    times = np.linspace(0.0, args.t_max_fs / fs_per_unit, args.n_times)
    populations = site_populations(
        propagate(
            chain_hamiltonian(np.zeros(args.n_sites)),
            localized_state(args.n_sites, 0),
            times,
        )
    )
    return times, populations


def barrier_observables(
    args: argparse.Namespace, delta: float, window: float
) -> tuple[float, float, float]:
    """Return (slow period, measured first arrival, max far-side probability).

    Times are in reduced units. The far-side maximum is taken over a fixed
    observation window, the same one as the top panel, so it says how much
    of the proton reaches the far side on that timescale rather than over
    infinite time. The arrival time is measured separately, over one full
    slow period.
    """
    hamiltonian = chain_hamiltonian(delta * dipole_barrier_profile(args.n_sites, args.b))
    initial = localized_state(args.n_sites, 0)
    period = _period_or_exit(hamiltonian, initial, delta)
    times = np.linspace(0.0, window, args.n_times)
    populations = site_populations(propagate(hamiltonian, initial, times))
    return (period, measured_arrival(args, hamiltonian, initial, period),
            float(far_side_probability(populations).max()))


def measured_arrival(args: argparse.Namespace, hamiltonian: np.ndarray,
                     initial: np.ndarray, period: float) -> float:
    """Return the time at which P_R(t) is largest over one slow period.

    This is the arrival of the proton on the far side read off the site
    populations, independently of the eigenvalue spectrum. The maximum is
    used rather than the first local peak because P_R sits on a broad
    plateau carrying fast small ripples, and the first ripple to clear any
    height threshold precedes the plateau centre.
    """
    times = np.linspace(0.0, period, args.arrival_samples)
    far_side = far_side_probability(
        site_populations(propagate(hamiltonian, initial, times))
    )
    return float(times[far_side.argmax()])


def _period_or_exit(hamiltonian: np.ndarray, initial: np.ndarray, delta: float) -> float:
    """Return the slow period, exiting with an explanation past the resolvable range."""
    try:
        return slow_oscillation_period(hamiltonian, initial)
    except ValueError as error:
        sys.exit(
            f"ERROR at delta/t = {delta:g}: {error}\n"
            "The tunnelling doublet has underflowed double precision. Lower "
            "--kcal-max so the whole sweep stays inside the resolvable range."
        )


def report(peak_time_units: float, peak_value: float, fs_per_unit: float) -> None:
    """Print the uniform-wire first-arrival time in both unit systems."""
    print("uniform wire first arrival at site N:")
    print(f"  {peak_time_units:.6g} hbar/t = {peak_time_units * fs_per_unit:.6g} fs")
    print(f"  peak population reached there: {peak_value:.6g}")


def report_barrier_times(kcal: np.ndarray, periods: np.ndarray, arrivals: np.ndarray,
                         seconds_per_unit: float) -> None:
    """Print the full period, the one-way crossing time and the measured arrival."""
    print("\nbarrier sweep (the slow period is a full there-and-back cycle,")
    print("so the one-way crossing time is half of it):")
    print("  kcal/mol   T_slow (s)   crossing T_slow/2 (s)   measured arrival (s)")
    for barrier, period, arrival in zip(kcal, periods, arrivals):
        print(f"  {barrier:8.3g}   {period * seconds_per_unit:10.4g}   "
              f"{period * seconds_per_unit / 2:21.4g}   {arrival * seconds_per_unit:20.4g}")


def plot_dynamics(axes, times_fs: np.ndarray, populations: np.ndarray,
                  peak_fs: float, peak_value: float, n_sites: int) -> None:
    """Draw the uniform-wire populations for the selected sites."""
    for site in SHOWN_SITES:
        axes.plot(times_fs, populations[:, site - 1], lw=1.8, label=f"site {site}")
    axes.plot(peak_fs, peak_value, "ko", ms=6)
    axes.annotate(f"first arrival at site {n_sites}\n{peak_fs:.0f} fs, $P$ = {peak_value:.2f}",
                  xy=(peak_fs, peak_value), xytext=(peak_fs + 60, peak_value - 0.08),
                  fontsize=11)
    axes.set_xlabel("time (fs)", fontsize=12)
    axes.set_ylabel("site population $P_i$", fontsize=12)
    axes.set_xlim(times_fs[0], times_fs[-1])
    axes.set_ylim(0.0, 1.05)
    axes.set_title(f"uniform wire, N = {n_sites}: proton started on site 1", fontsize=13)
    axes.legend(ncol=4, fontsize=11, loc="upper right")


def plot_times(axes, kcal: np.ndarray, crossing_s: np.ndarray, arrival_s: np.ndarray) -> None:
    """Draw the crossing time and the measured arrival on the left-hand axis."""
    axes.loglog(kcal, crossing_s, "o-", ms=4, color=CROSSING_COLOR,
                label=r"crossing time $T_{slow}/2$ (left)")
    axes.loglog(kcal, arrival_s, "x--", ms=6, lw=1.4, color=ARRIVAL_COLOR,
                label=r"measured first arrival of $P_R$ (left)")
    axes.set_xlabel("barrier height, centre minus end (kcal/mol)", fontsize=12)
    axes.set_ylabel("crossing time (s)", fontsize=12, color=CROSSING_COLOR)
    _color_y_axis(axes, CROSSING_COLOR, "left")
    axes.grid(True, which="major", axis="both", alpha=0.3)


def plot_far_side(axes, kcal: np.ndarray, max_far: np.ndarray, window_fs: float) -> None:
    """Draw the largest far-side probability on the right-hand axis."""
    axes.loglog(kcal, max_far, "^-", ms=4, color=FAR_SIDE_COLOR,
                label=f"max $P_R$ within {window_fs:.0f} fs (right)")
    axes.set_ylabel(f"max $P_R$ reached within {window_fs:.0f} fs", fontsize=12,
                    color=FAR_SIDE_COLOR)
    _color_y_axis(axes, FAR_SIDE_COLOR, "right")
    axes.grid(False)


def _color_y_axis(axes, color: str, side: str) -> None:
    """Tint one y-axis spine, ticks and tick labels to match its curve."""
    axes.tick_params(axis="y", colors=color, which="both")
    axes.spines[side].set_color(color)


def mark_literature_window(span_axes, line_axes) -> None:
    """Shade the literature barrier range once, behind both curves.

    The dashed centre line is drawn on the upper (twinned) axes so that it
    sits above both curves, while the shaded span is drawn on the lower one
    so that it sits below them.
    """
    span_axes.axvspan(*LITERATURE_BARRIER_KCAL, color="0.75", alpha=0.7, zorder=0,
                      label="literature barrier, 8-9 kcal/mol")
    line_axes.axvline(np.mean(LITERATURE_BARRIER_KCAL), color="k", ls="--", lw=1.4,
                      zorder=5)


def combined_legend(left_axes, right_axes) -> None:
    """Build one legend from the handles of both twinned axes."""
    handles, labels = left_axes.get_legend_handles_labels()
    extra = right_axes.get_legend_handles_labels()
    left_axes.legend(handles + extra[0], labels + extra[1], fontsize=11,
                     loc="center left", framealpha=0.95).set_zorder(10)


def add_reduced_axis(axes, coupling_mev: float) -> None:
    """Add a top axis showing the same barrier heights as delta/t."""
    scale = reduced_barrier_height(1.0, coupling_mev)
    top = axes.secondary_xaxis("top", functions=(lambda k: k * scale, lambda d: d / scale))
    top.set_xlabel(r"barrier height $\delta / t$ (reduced units)", fontsize=12)


def save_figure(args, times_fs, populations, peak_fs, peak_value, kcal,
                crossing_s, arrival_s, max_far) -> None:
    """Assemble and write the two-panel summary figure."""
    figure = plt.figure(figsize=(13, 6))
    grid = figure.add_gridspec(2, 1, height_ratios=(1.0, 1.15), hspace=0.62,
                               top=0.93, bottom=0.11, left=0.07, right=0.92)
    dynamics = figure.add_subplot(grid[0])
    periods = figure.add_subplot(grid[1])
    far_side = periods.twinx()
    plot_dynamics(dynamics, times_fs, populations, peak_fs, peak_value, args.n_sites)
    plot_times(periods, kcal, crossing_s, arrival_s)
    plot_far_side(far_side, kcal, max_far, args.t_max_fs)
    periods.set_xlim(kcal[0], kcal[-1])
    mark_literature_window(periods, far_side)
    combined_legend(periods, far_side)
    add_reduced_axis(periods, args.coupling_mev)
    figure.savefig(figure_path("summary.png"), dpi=150)


def main() -> None:
    """Compute the summary quantities, print the arrival time and write the figure."""
    args = parse_args()
    fs_per_unit = time_unit_ps(args.coupling_mev) * 1e3
    times, populations = uniform_dynamics(args, fs_per_unit)
    peak_time_units = first_peak_time(times, populations[:, -1])
    peak_value = float(np.interp(peak_time_units, times, populations[:, -1]))
    report(peak_time_units, peak_value, fs_per_unit)
    kcal = np.logspace(np.log10(args.kcal_min), np.log10(args.kcal_max), args.n_delta)
    deltas = np.array([reduced_barrier_height(k, args.coupling_mev) for k in kcal])
    window = args.t_max_fs / fs_per_unit
    periods, arrivals, max_far = np.array(
        [barrier_observables(args, delta, window) for delta in deltas]
    ).T
    seconds_per_unit = time_unit_ps(args.coupling_mev) * 1e-12
    report_barrier_times(kcal, periods, arrivals, seconds_per_unit)
    crossing_s = periods * seconds_per_unit / 2.0
    arrival_s = arrivals * seconds_per_unit
    np.savez(
        results_path("summary.npz"),
        times_fs=times * fs_per_unit, populations=populations,
        first_arrival_fs=peak_time_units * fs_per_unit, first_arrival_population=peak_value,
        kcal=kcal, deltas=deltas, periods_seconds=periods * seconds_per_unit,
        crossing_seconds=crossing_s, measured_arrival_seconds=arrival_s,
        max_far_side=max_far,
        n_sites=args.n_sites, b=args.b, coupling_mev=args.coupling_mev,
    )
    save_figure(args, times * fs_per_unit, populations,
                peak_time_units * fs_per_unit, peak_value, kcal,
                crossing_s, arrival_s, max_far)
    print(f"\nwrote {results_path('summary.npz')}")
    print(f"wrote {figure_path('summary.png')}")


if __name__ == "__main__":
    main()
