"""Run the market comparisons and generate the sweep reports."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .algorithms import algorithm_suite
from .analysis import SWEEP_METRICS, audit_results, plot_sweep
from .scaled_design import PROFILES, configured_design, describe_design
from .reporting import write_report_tables
from .parallel_study import load_or_run_study_parallel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--students", type=int,
                        help="Override student count; large defaults to 2000 (20 institutions).")
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent independent markets (1 = serial).")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    plt.style.use("seaborn-v0_8-whitegrid")
    scenarios, count, directory = configured_design(
        args.profile, num_students=args.students, repetitions=args.repetitions, base_seed=args.seed,
    )
    output = args.output or Path(__file__).resolve().parent / "results" / directory
    suites = {regime: algorithm_suite(regime) for regime in ("indian", "overlapping")}
    describe_design(scenarios, count, args.workers, output, suites)
    result = load_or_run_study_parallel(scenarios, count, base_seed=args.seed, suites=suites,
                               output_dir=output / "main", resume=not args.no_resume, workers=args.workers)
    report = output / "reports"
    print(audit_results(result))
    write_report_tables(result, report)
    sweeps = result.outcomes[["regime", "axis"]].drop_duplicates()
    for regime, axis in sweeps.itertuples(index=False, name=None):
        for metrics in SWEEP_METRICS.values():
            figure = plot_sweep(result.outcomes, regime, axis, metrics, output_dir=report / "figures")
            plt.close(figure)
    print(f"Saved reports to {report}")


if __name__ == "__main__":
    main()
