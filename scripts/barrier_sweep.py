"""Sweep the mid-chain barrier height and measure proton exclusion.

Builds the aquaporin-like dipole barrier on an N-site wire, sweeps its
height delta in units of the coupling t, and reports the slow oscillation
period of the dynamics -- the primary observable. That period is a full
there-and-back cycle, so the one-way crossing time is half of it, and both
are printed. The ratio of the period to its delta = 0 value is the
proton-exclusion factor, which is unaffected by that factor of two.

The sweep is capped where the tunnelling doublet is still resolvable in
double precision. Requested literature barrier heights inside the swept
range are reported as measured values; any that fall outside are taken
from a power-law fit and labelled as extrapolated.

The slow period is also measured directly off the P_R(t) trace, by
spectrum, as a cross-check on the eigenvalue-gap number that is reported.

Secondary diagnostics: the first-peak time of the far-end population where
one exists inside the window, and the largest far-side probability reached
inside the window.

Usage:
    python scripts/barrier_sweep.py --n-sites 8 --b 1.5
    python scripts/barrier_sweep.py --coupling-mev 8.73807 --barrier-kcal 8 9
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

SPECTRAL_PEAK_FRACTION = 0.05


def parse_args() -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sites", type=int, default=8, help="number of waters N")
    parser.add_argument("--b", type=float, default=1.5, help="dipole offset in site spacings")
    parser.add_argument("--delta-min", type=float, default=0.1, help="lowest delta/t")
    parser.add_argument("--delta-max", type=float, default=60.0, help="highest delta/t")
    parser.add_argument("--n-delta", type=int, default=40, help="sweep points")
    parser.add_argument(
        "--log-spaced", action=argparse.BooleanOptionalAction, default=True,
        help="space delta logarithmically (default) or linearly",
    )
    parser.add_argument("--t-max", type=float, default=200.0, help="window in units of hbar/t")
    parser.add_argument("--n-times", type=int, default=20001, help="time samples")
    parser.add_argument("--fit-min-delta", type=float, default=None,
                        help="lowest delta/t in the power-law fit (default delta-max/5)")
    parser.add_argument("--barrier-kcal", type=float, nargs="+", default=[8.0, 9.0],
                        help="literature barrier heights to extrapolate to (kcal/mol)")
    parser.add_argument("--coupling-mev", type=float, default=None,
                        help="t in meV; without it, results stay in reduced units")
    parser.add_argument("--trace-periods", type=float, default=20.0,
                        help="beat periods sampled for the trace cross-check")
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
    period = _period_or_exit(hamiltonian, initial, delta)
    return period, _peak_time_or_nan(times, populations[:, -1]), float(
        far_side_probability(populations).max()
    )


def _period_or_exit(hamiltonian: np.ndarray, initial: np.ndarray, delta: float) -> float:
    """Return the slow period, exiting with an explanation past the resolvable range."""
    try:
        return slow_oscillation_period(hamiltonian, initial)
    except ValueError as error:
        sys.exit(
            f"ERROR at delta/t = {delta:g}: {error}\n"
            "The tunnelling doublet has underflowed double precision, so the "
            "slow period cannot be measured here. Lower --delta-max (the limit "
            "is near delta/t = 300 for N = 8, b = 1.5) and rely on the "
            "extrapolation for higher barriers."
        )


def trace_period(args: argparse.Namespace, delta: float, eigen_period: float) -> float:
    """Measure the slow period directly off the P_R(t) trace, as a cross-check.

    The far-side probability is sampled over a window of several beat
    periods and its power spectrum taken; the lowest significant spectral
    peak is the beat frequency. Only the window length is taken from the
    eigenvalue result -- the measurement itself comes from the populations.
    """
    hamiltonian = chain_hamiltonian(delta * dipole_barrier_profile(args.n_sites, args.b))
    times = np.linspace(0.0, args.trace_periods * eigen_period, args.n_times)
    far_side = far_side_probability(
        site_populations(propagate(hamiltonian, localized_state(args.n_sites, 0), times))
    )
    spectrum = np.abs(np.fft.rfft(far_side - far_side.mean())) ** 2
    frequencies = np.fft.rfftfreq(times.size, times[1] - times[0])
    try:
        return 1.0 / first_peak_time(frequencies, spectrum, SPECTRAL_PEAK_FRACTION)
    except ValueError:
        return float("nan")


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


def power_law_fit(deltas: np.ndarray, periods: np.ndarray, min_delta: float) -> dict:
    """Fit log10 T = slope * log10 delta + intercept above min_delta, with fit quality."""
    window = deltas >= min_delta
    log_delta, log_period = np.log10(deltas[window]), np.log10(periods[window])
    slope, intercept = np.polyfit(log_delta, log_period, 1)
    residuals = log_period - (slope * log_delta + intercept)
    exponential = np.polyfit(deltas[window], log_period, 1)
    exponential_residuals = log_period - np.polyval(exponential, deltas[window])
    return {
        "slope": float(slope), "intercept": float(intercept),
        "r2": float(1.0 - np.var(residuals) / np.var(log_period)),
        "max_residual_decades": float(np.max(np.abs(residuals))),
        "exponential_r2": float(
            1.0 - np.var(exponential_residuals) / np.var(log_period)
        ),
        "min_delta": float(min_delta), "n_points": int(window.sum()),
    }


def extrapolated_period(fit: dict, delta: float) -> float:
    """Return the fitted slow period at a barrier height outside the swept range."""
    return float(10.0 ** (fit["slope"] * np.log10(delta) + fit["intercept"]))


def report_fit(fit: dict) -> None:
    """Print the fitted power law and how well it describes the resolved range."""
    print(f"\npower-law fit over delta/t >= {fit['min_delta']:g} "
          f"({fit['n_points']} points):")
    print(f"  T_slow = 10^{fit['intercept']:.4g} * (delta/t)^{fit['slope']:.4f} hbar/t")
    print(f"  R^2 = {fit['r2']:.6f}, largest residual "
          f"{fit['max_residual_decades']:.3g} decades")
    print(f"  for contrast, a pure exponential in delta/t over the same window "
          f"gives R^2 = {fit['exponential_r2']:.4f}")


def report_physical_points(args: argparse.Namespace, fit: dict, baseline: float) -> None:
    """Print the crossing time at each requested barrier height, measured if possible."""
    print("\nat the literature barrier heights (centre minus end):")
    if args.coupling_mev is None:
        print("  no --coupling-mev given, so reduced units only and no kcal/mol mapping")
        return
    unit_ps = time_unit_ps(args.coupling_mev)
    print(f"  t = {args.coupling_mev} meV, hbar/t = {unit_ps:.6g} ps")
    for kcal in args.barrier_kcal:
        delta = reduced_barrier_height(kcal, args.coupling_mev)
        inside = delta <= args.delta_max
        period = (
            _period_at(args, delta) if inside else extrapolated_period(fit, delta)
        )
        label = "MEASURED" if inside else "EXTRAPOLATED beyond the swept range"
        seconds = period * unit_ps * 1e-12
        print(f"  {kcal:g} kcal/mol -> delta/t = {delta:.4g} ({label})")
        print(f"      T_slow (full period)  = {period:.4g} hbar/t = {seconds:.4g} s")
        print(f"      crossing time T_slow/2 = {period / 2:.4g} hbar/t "
              f"= {seconds / 2:.4g} s")
        print(f"      2 / T_slow = {2.0 / seconds:.4g} per s "
              f"(upper bound on a coherent crossing frequency)")
        print(f"      exclusion factor vs delta = 0: {period / baseline:.4g} "
              "(a ratio, so unaffected by the factor of two)")


def _period_at(args: argparse.Namespace, delta: float) -> float:
    """Return the measured slow period at one barrier height."""
    hamiltonian = chain_hamiltonian(delta * dipole_barrier_profile(args.n_sites, args.b))
    return _period_or_exit(hamiltonian, localized_state(args.n_sites, 0), delta)


def report(deltas: np.ndarray, periods: np.ndarray, traces: np.ndarray,
           baseline: float) -> None:
    """Print the exclusion factor across the sweep, with the trace cross-check."""
    print(f"slow period at delta = 0: {baseline:.6g} hbar/t")
    print("\n  delta/t      T_slow (hbar/t)   exclusion factor"
          "   T from P_R(t)   trace/eigen")
    for delta, period, trace in zip(deltas, periods, traces):
        print(f"  {delta:10.4g}   {period:15.6g}   {period / baseline:15.6g}"
              f"   {trace:13.6g}   {trace / period:11.5f}")
    print(f"\nproton-exclusion factor at delta/t = {deltas[-1]:.4g}: "
          f"{periods[-1] / baseline:.6g}")
    print("T_slow is the full there-and-back population period; the one-way "
          "crossing time is T_slow / 2.")
    ratios = traces[np.isfinite(traces)] / periods[np.isfinite(traces)]
    print(f"trace cross-check: the period measured from P_R(t) matches the "
          f"eigenvalue gap to within {np.max(np.abs(ratios - 1.0)):.2%} "
          f"over the sweep")


def save_figure(deltas, periods, traces, peak_times, max_far, baseline, args, fit) -> None:
    """Plot the slow period with its fit, the first-peak time and the far-side maximum."""
    figure, axes = plt.subplots(3, 1, figsize=(6, 9), sharex=True)
    axes[0].loglog(deltas, periods, "o-", ms=3, label="from eigenvalue gaps")
    axes[0].loglog(deltas, traces, "x", ms=5, color="C3",
                   label=r"cross-check from $P_R(t)$")
    fit_deltas = np.logspace(np.log10(fit["min_delta"]), np.log10(deltas[-1]), 50)
    axes[0].loglog(fit_deltas, [extrapolated_period(fit, d) for d in fit_deltas],
                   "k--", lw=1,
                   label=(rf"fit $\propto (\delta/t)^{{{fit['slope']:.2f}}}$, "
                          rf"$R^2$ = {fit['r2']:.4f}" "\n(extrapolated beyond the axis)"))
    axes[0].axhline(baseline, color="k", ls=":", lw=1, label=r"$\delta = 0$ baseline")
    axes[0].set_ylabel(r"slow period $T$ ($\hbar/t$)")
    axes[0].set_title(f"barrier sweep, N = {args.n_sites}, b = {args.b} (reduced units)")
    axes[0].legend(fontsize="small")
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
    traces = np.array(
        [trace_period(args, delta, period) for delta, period in zip(deltas, periods)]
    )
    baseline = reference_period(args)
    fit = power_law_fit(deltas, periods, args.fit_min_delta or args.delta_max / 5.0)
    report(deltas, periods, traces, baseline)
    report_fit(fit)
    report_physical_points(args, fit, baseline)
    np.savez(
        results_path("barrier_sweep.npz"),
        deltas=deltas, periods=periods, trace_periods=traces,
        first_peak_times=peak_times,
        max_far_side=max_far, baseline_period=baseline,
        n_sites=args.n_sites, b=args.b,
        fit_slope=fit["slope"], fit_intercept=fit["intercept"], fit_r2=fit["r2"],
        fit_min_delta=fit["min_delta"],
        extrapolation_note=(
            "fit_slope/fit_intercept give log10 T_slow = slope*log10(delta/t) + "
            "intercept, valid over the swept range; any value beyond delta_max "
            "is EXTRAPOLATED, not measured"
        ),
    )
    save_figure(deltas, periods, traces, peak_times, max_far, baseline, args, fit)
    print(f"\nwrote {results_path('barrier_sweep.npz')}")
    print(f"wrote {figure_path('barrier_sweep.png')}")


if __name__ == "__main__":
    main()
