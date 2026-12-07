"""Command line entry point.

    python -m grokking train                 # train every run in the registry (cached)
    python -m grokking analyze               # run every analysis experiment
    python -m grokking report                # figures, tables and explorer data
    python -m grokking all                   # the three steps above, in order
    python -m grokking list                  # show runs and their outcomes
"""
from __future__ import annotations

import argparse
from pathlib import Path

from grokking.registry import all_runs
from grokking.runner import run_all
from grokking.store import Store

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="grokking", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "analyze", "report", "all", "list"])
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="restrict `train` to these groups, or `analyze` to these experiments")
    args = ap.parse_args(argv)

    results = Path(args.results_dir)
    store = Store(results / "results.sqlite")
    if args.command in ("train", "all"):
        groups = all_runs()
        if args.only and args.command == "train":
            groups = {g: runs for g, runs in groups.items() if g in args.only}
        run_all(groups, args.runs_dir, store, workers=args.workers)
    if args.command in ("analyze", "all"):
        from grokking.experiments import run_experiments

        run_experiments(store, Path(args.runs_dir), only=args.only if args.command == "analyze" else None)
    if args.command in ("report", "all"):
        from grokking.report import build_report

        build_report(store, Path(args.runs_dir), results)
    if args.command == "list":
        print(f"{'run':<12} {'group':<15} {'memorised':>10} {'generalised':>12} {'test acc':>9} {'epochs':>7}")
        for r in store.runs():
            s = r["summary"]
            print(f"{r['name']:<12} {r['group']:<15} {str(s['memorise_epoch']):>10} {str(s['grok_epoch']):>12} "
                  f"{s['final_test_acc']:>9.3f} {s['epochs_run']:>7}")


if __name__ == "__main__":
    main()
