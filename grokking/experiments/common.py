"""Helpers shared by the experiments."""
from __future__ import annotations

from pathlib import Path

import torch

from grokking.spectrum import spectrum_summary
from grokking.store import Store
from grokking.train import Run
from grokking.views import GroupView, view_for


def load(store: Store, runs_dir: Path, name: str) -> Run:
    store.run(name)  # raises a clear error if the run was never trained
    return Run.load(runs_dir / name)


def natural_view(run: Run) -> GroupView:
    return view_for(run.config.task.operation, run.config.task.p)


def keys_of(run: Run, view: GroupView | None = None) -> list[int]:
    """Key frequencies of the final model in the given (default: natural) view."""
    view = view or natural_view(run)
    return spectrum_summary(run.model().W_E.detach(), view)["key_frequencies"]


def delay_ratio(summary: dict) -> float | None:
    """How many times longer generalising took than memorising."""
    if summary["grok_epoch"] is None or not summary["memorise_epoch"]:
        return None
    return summary["grok_epoch"] / summary["memorise_epoch"]


def single_thread() -> None:
    torch.set_num_threads(1)
