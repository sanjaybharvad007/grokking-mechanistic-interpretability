import pytest

from grokking.model import ModelConfig
from grokking.registry import BASE_TRAIN, MAIN, all_runs, group_with_baseline
from grokking.runner import is_complete, run_all
from grokking.store import Store
from grokking.tasks import TaskConfig
from grokking.train import RunConfig, TrainConfig


def tiny(name: str, seed: int = 0) -> RunConfig:
    return RunConfig(name, TaskConfig(p=11, train_fraction=0.6, seed=seed), ModelConfig(p=11, d_model=32, n_heads=2, d_mlp=64, seed=seed),
                     TrainConfig(epochs=40, eval_every=10, n_snapshots=4))


def test_store_roundtrips_runs_and_measurements(tmp_path):
    store = Store(tmp_path / "db" / "results.sqlite")
    store.put_run("a", "main", {"x": 1}, {"grok_epoch": 2500}, tmp_path / "a")
    store.put_run("b", "seeds", {"x": 2}, {"grok_epoch": None}, tmp_path / "b")
    store.put_run("a", "main", {"x": 1}, {"grok_epoch": 2600}, tmp_path / "a")          # upsert, not duplicate
    assert [r["name"] for r in store.runs()] == ["a", "b"]
    assert store.run("a")["summary"] == {"grok_epoch": 2600} and [r["name"] for r in store.runs("seeds")] == ["b"]
    with pytest.raises(KeyError):
        store.run("zzz")

    store.put("spectrum", "a", "gini", value=0.93)
    store.put_many("spectrum", "a", {"key_frequencies": [4, 11, 19], "top5_fraction": 0.97, "nested": {"k": 1}})
    store.put("spectrum", "a", "gini", value=0.95)                                       # overwrite
    assert store.get("spectrum", "a", "gini") == 0.95
    assert store.get("spectrum", "a", "key_frequencies") == [4, 11, 19]
    assert store.experiment("spectrum", "a") == {"gini": 0.95, "key_frequencies": [4, 11, 19], "top5_fraction": 0.97,
                                                 "nested": {"k": 1}}
    assert store.experiment("spectrum") == {"a": store.experiment("spectrum", "a")}
    assert store.experiment("nothing", "a") == {}
    with pytest.raises(KeyError):
        store.get("spectrum", "a", "missing")

    assert store.query("SELECT run, value FROM measurements WHERE key = ?", ("gini",)) == [("a", 0.95)]
    with pytest.raises(ValueError):
        store.query("DELETE FROM runs")
    store.db.execute("DELETE FROM runs WHERE name = 'a'")                                # measurements follow their run
    assert store.experiment("spectrum") == {}


def test_runner_trains_in_parallel_then_skips_finished_runs(tmp_path):
    store = Store(tmp_path / "results.sqlite")
    groups = {"main": [tiny("m")], "seeds": [tiny("s1", 1), tiny("s2", 2)]}
    trained = run_all(groups, tmp_path / "runs", store, workers=2, quiet=True)
    assert sorted(trained) == ["m", "s1", "s2"]
    assert all(is_complete(tmp_path / "runs" / n) for n in ("m", "s1", "s2"))
    assert {r["name"]: r["group"] for r in store.runs()} == {"m": "main", "s1": "seeds", "s2": "seeds"}
    assert store.run("s1")["summary"]["epochs_run"] == 40

    assert run_all(groups, tmp_path / "runs", store, workers=2, quiet=True) == []        # nothing left to do
    changed = {"main": [RunConfig("m", tiny("m").task, tiny("m").model, TrainConfig(epochs=41))]}
    with pytest.raises(ValueError, match="different config"):
        run_all(changed, tmp_path / "runs", quiet=True)


def test_registry_varies_one_thing_per_sweep():
    runs = all_runs()
    names = [c.name for group in runs.values() for c in group]
    assert len(names) == len(set(names)) == 16 and runs["main"][0].name == MAIN
    base = runs["main"][0]
    for cfg in runs["weight_decay"]:
        assert cfg.task == base.task and cfg.model == base.model and cfg.train.weight_decay != base.train.weight_decay
    for cfg in runs["train_fraction"]:
        assert cfg.model == base.model and cfg.train == base.train and cfg.task.train_fraction != base.task.train_fraction
    for cfg in runs["operation"]:
        assert cfg.train == base.train and cfg.task.operation != "add"
    for cfg in runs["seeds"]:
        assert cfg.task.seed == cfg.model.seed != 0 and cfg.train == BASE_TRAIN
    assert [c.name for c in group_with_baseline("weight_decay")][0] == MAIN and len(group_with_baseline("main")) == 1
