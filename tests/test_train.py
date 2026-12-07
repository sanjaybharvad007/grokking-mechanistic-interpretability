import json

import pytest
import torch

from grokking.model import ModelConfig
from grokking.tasks import TaskConfig
from grokking.train import Run, RunConfig, TrainConfig, first_sustained, snapshot_epochs, train


def tiny(name="t", **train_kwargs) -> RunConfig:
    return RunConfig(name, TaskConfig(p=11, train_fraction=0.6), ModelConfig(p=11, d_model=32, n_heads=2, d_mlp=64),
                     TrainConfig(**{"epochs": 60, "eval_every": 10, "n_snapshots": 6, **train_kwargs}))


def test_snapshot_schedule_is_log_spaced_and_includes_both_ends():
    epochs = snapshot_epochs(10_000, 30)
    assert epochs[0] == 0 and epochs[-1] == 10_000 and epochs == sorted(set(epochs))
    assert sum(e <= 100 for e in epochs) >= sum(e > 5_000 for e in epochs)      # denser early
    assert snapshot_epochs(500, 1) == [500]


def test_first_sustained_ignores_blips():
    epochs = [0, 10, 20, 30, 40, 50, 60]
    assert first_sustained(epochs, [0, 1, 0, 0, 1, 1, 1], 0.99) == 40           # the spike at 10 does not count
    assert first_sustained(epochs, [0, 0, 0, 0, 0, 1, 1], 0.99) is None         # not yet sustained for 3 evaluations
    assert first_sustained(epochs, [1] * 7, 0.99) == 0


def test_training_memorises_and_writes_artifacts(tmp_path):
    result = train(tiny(epochs=300), tmp_path / "run")
    s, h = result["summary"], result["history"]
    assert h["epoch"][0] == 0 and h["epoch"][-1] == s["epochs_run"]
    assert h["train_loss"][-1] < 0.05 * h["train_loss"][0]
    assert s["memorise_epoch"] is not None and s["final_train_acc"] == 1.0
    assert len({len(v) for v in h.values()}) == 1                                # all series are the same length
    for name in ("config.json", "history.json", "snapshots.pt", "final.pt"):
        assert (tmp_path / "run" / name).exists()
    assert json.loads((tmp_path / "run" / "history.json").read_text())["summary"] == s


def test_runs_are_reproducible_and_seeds_matter():
    a, b = train(tiny()), train(tiny())
    assert a["history"] == {**b["history"]}
    other = RunConfig("t", TaskConfig(p=11, train_fraction=0.6), ModelConfig(p=11, d_model=32, n_heads=2, d_mlp=64, seed=1),
                      TrainConfig(epochs=60, eval_every=10, n_snapshots=6))
    assert train(other)["history"]["train_loss"] != a["history"]["train_loss"]


def test_weight_decay_shrinks_the_weights():
    with_decay = train(tiny(epochs=200, weight_decay=1.0))["summary"]["final_weight_norm"]
    without = train(tiny(epochs=200, weight_decay=0.0))["summary"]["final_weight_norm"]
    assert with_decay < 0.8 * without


def test_run_loads_final_and_snapshot_models(tmp_path):
    train(tiny(epochs=100), tmp_path / "run")
    run = Run.load(tmp_path / "run")
    assert run.config.to_dict() == tiny(epochs=100).to_dict()
    epochs = run.snapshot_epochs()
    assert epochs[0] == 0 and epochs[-1] == 100
    x, y = run.dataset().train()
    first, last = run.model(0), run.model(100)
    assert torch.equal(last(x), run.model()(x))                                  # the last snapshot is the final model
    assert (last(x).argmax(-1) == y).float().mean() > (first(x).argmax(-1) == y).float().mean()
    with pytest.raises(KeyError):
        run.model(7)


def test_early_stop_after_generalising(grokked_run):
    s = grokked_run.summary
    assert s["memorise_epoch"] is not None and s["grok_epoch"] is not None
    assert s["memorise_epoch"] <= s["grok_epoch"]
    assert s["epochs_run"] == s["grok_epoch"] + 300                              # stopped 300 epochs after generalising
    assert s["final_test_acc"] >= 0.95


def test_mismatched_p_is_rejected():
    with pytest.raises(ValueError):
        train(RunConfig("bad", TaskConfig(p=11), ModelConfig(p=13)))
