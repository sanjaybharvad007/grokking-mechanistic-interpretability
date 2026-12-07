"""The experiments, in the order the paper presents them.

Each experiment reads trained runs and writes its measurements to the results
store under its own name, so any one of them can be re-run alone.
"""
from __future__ import annotations

import time
from pathlib import Path

from grokking.experiments import mechanism as mech
from grokking.experiments import operations as ops
from grokking.experiments import training
from grokking.experiments.common import single_thread
from grokking.store import Store

EXPERIMENTS = {
    "grokking_curve": training.grokking_curve,      # E1
    "seeds": training.seeds,                        # E2
    "weight_decay": training.weight_decay,          # E3
    "train_fraction": training.train_fraction,      # E4
    "mechanism": mech.mechanism,                    # E5
    "progress": mech.progress,                      # E6
    "interventions": mech.interventions,            # E7
    "operations": ops.operations,                   # E8
    "probes": mech.probes,                          # E9
    "sae": mech.sae,                                # E10
}


def run_experiments(store: Store, runs_dir: Path, only: list[str] | None = None, quiet: bool = False) -> list[str]:
    single_thread()
    names = [n for n in EXPERIMENTS if not only or n in only]
    unknown = set(only or []) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f"unknown experiments {sorted(unknown)}; choose from {list(EXPERIMENTS)}")
    for name in names:
        started = time.perf_counter()
        EXPERIMENTS[name](store, Path(runs_dir))
        if not quiet:
            print(f"experiment {name} done in {time.perf_counter() - started:.1f}s", flush=True)
    return names
