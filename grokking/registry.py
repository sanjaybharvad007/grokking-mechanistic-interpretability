"""The training runs behind every experiment, defined in one place.

Each sweep varies exactly one thing relative to the baseline, so any
difference in outcome can be attributed to that thing.
"""
from __future__ import annotations

from dataclasses import replace

from grokking.model import ModelConfig
from grokking.tasks import TaskConfig
from grokking.train import RunConfig, TrainConfig

P = 67
BASE_TASK = TaskConfig(p=P, operation="add", train_fraction=0.5, seed=0)
BASE_MODEL = ModelConfig(p=P, d_model=128, n_heads=4, d_mlp=512, seed=0)
BASE_TRAIN = TrainConfig(epochs=6000, lr=1e-3, weight_decay=1.0, eval_every=25, n_snapshots=60, stop_after_grok=1500)

MAIN = "main"


def _run(name: str, *, task: dict | None = None, model: dict | None = None, train: dict | None = None) -> RunConfig:
    return RunConfig(name, replace(BASE_TASK, **(task or {})), replace(BASE_MODEL, **(model or {})),
                     replace(BASE_TRAIN, **(train or {})))


def all_runs() -> dict[str, list[RunConfig]]:
    """``{group: [runs]}``. The baseline run appears once, in the ``main`` group."""
    return {
        "main": [_run(MAIN)],
        # same setup, different initialisation and data split
        "seeds": [_run(f"seed{s}", task={"seed": s}, model={"seed": s}) for s in (1, 2, 3, 4)],
        # weight decay: the baseline uses 1.0
        "weight_decay": [_run(f"wd{wd:g}", train={"weight_decay": wd}) for wd in (0.0, 0.1, 0.3, 3.0)],
        # fraction of all pairs used for training: the baseline uses 0.5
        "train_fraction": [_run(f"frac{f:g}", task={"train_fraction": f}) for f in (0.3, 0.4, 0.6, 0.8)],
        # other operations; `quad` is not a group operation and serves as a control
        "operation": [_run(f"op_{op}", task={"operation": op}) for op in ("sub", "mul", "quad")],
    }


def group_with_baseline(group: str) -> list[RunConfig]:
    """A sweep's runs plus the baseline, which is one more point on the same axis."""
    runs = all_runs()
    return runs[group] if group == "main" else runs["main"] + runs[group]
