"""Export the data behind the interactive explorer (explorer/) as one JSON file.

The explorer lets you drag through training and watch the embedding's
spectrum change while the loss curves sit still, which is the clearest way to
see that the circuit forms long before the test loss drops.
"""
from __future__ import annotations

import json
from pathlib import Path

from grokking.experiments.common import natural_view
from grokking.spectrum import embedding_spectrum
from grokking.store import Store
from grokking.train import Run

MAIN = "main"


def _sig(value: float, digits: int = 4) -> float:
    """Round to significant digits, so losses near 1e-7 survive the export."""
    return float(f"{float(value):.{digits}g}")


def explorer_data(store: Store, runs_dir: Path) -> dict:
    run = Run.load(runs_dir / MAIN)
    view = natural_view(run)
    measures = {m["epoch"]: m for m in store.get("progress", MAIN, "measures")}
    mechanism = store.experiment("mechanism", MAIN)
    snapshots = []
    for epoch in run.snapshot_epochs():
        spectrum = embedding_spectrum(run.model(epoch).W_E.detach(), view)
        waves = spectrum[1:] / spectrum[1:].sum()
        m = measures[epoch]
        snapshots.append({"epoch": epoch, "spectrum": [round(float(v), 5) for v in waves],
                          **{k: _sig(m[k]) for k in ("train_loss", "test_loss", "restricted_loss", "excluded_loss",
                                                         "train_acc", "test_acc", "key_share", "clock_explained", "weight_norm")}})
    h = run.history
    return {
        "p": run.config.task.p, "operation": run.config.task.operation,
        "train_fraction": run.config.task.train_fraction,
        "memorise_epoch": run.summary["memorise_epoch"], "grok_epoch": run.summary["grok_epoch"],
        "key_frequencies": sorted(mechanism["key_frequencies"]),
        "history": {k: [_sig(v) for v in h[k]] for k in ("epoch", "train_loss", "test_loss", "train_acc", "test_acc")},
        "snapshots": snapshots,
        "neurons": {"best_frequency": mechanism["neurons"]["best_frequency"], "best_share": mechanism["neurons"]["best_share"]},
    }


def write_explorer_data(store: Store, runs_dir: Path, results: Path) -> None:
    (results / "explorer_data.json").write_text(json.dumps(explorer_data(store, runs_dir)))
