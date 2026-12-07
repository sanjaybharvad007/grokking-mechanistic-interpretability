"""End to end: train a miniature version of every sweep, run all ten experiments, build the report."""
import json

import pytest
import torch

from grokking.cli import main as cli_main
from grokking.experiments import EXPERIMENTS, run_experiments
from grokking.model import ModelConfig
from grokking.report import build_report
from grokking.runner import run_all
from grokking.store import Store
from grokking.tasks import TaskConfig
from grokking.train import RunConfig, TrainConfig

P = 31


def mini(name, *, op="add", frac=0.9, seed=0, wd=2.0, epochs=900) -> RunConfig:
    return RunConfig(name, TaskConfig(p=P, operation=op, train_fraction=frac, seed=seed),
                     ModelConfig(p=P, d_model=64, n_heads=2, d_mlp=256, seed=seed),
                     TrainConfig(epochs=epochs, eval_every=20, n_snapshots=8, stop_after_grok=200, weight_decay=wd,
                                 grok_threshold=0.95))


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("pipeline")
    store = Store(root / "results" / "results.sqlite")
    groups = {
        "main": [mini("main")],
        "seeds": [mini("seed1", seed=1)],
        "weight_decay": [mini("wd0", wd=0.0, epochs=300)],
        "train_fraction": [mini("frac0.5", frac=0.5, epochs=300)],
        "operation": [mini("op_sub", op="sub"), mini("op_mul", op="mul"), mini("op_quad", op="quad", epochs=300)],
    }
    run_all(groups, root / "runs", store, workers=2, quiet=True)
    names = run_experiments(store, root / "runs", quiet=True)
    figures = build_report(store, root / "runs", root / "results", quiet=True)
    return root, store, names, figures


def test_every_experiment_ran_and_stored_measurements(pipeline):
    _, store, names, _ = pipeline
    assert names == list(EXPERIMENTS) and len(names) == 10
    for name in names:
        assert store.experiment(name), f"{name} stored nothing"
    assert store.get("grokking_curve", "main", "grok_epoch") is not None
    assert set(store.experiment("seeds")) == {"main", "seed1"}
    assert store.get("seeds", "main", "aggregate")["runs"] == 2
    assert sorted(v["setting"] for v in store.experiment("weight_decay").values()) == [0.0, 2.0]
    assert sorted(v["setting"] for v in store.experiment("train_fraction").values()) == [0.5, 0.9]


def test_mechanism_measurements_are_coherent(pipeline):
    _, store, _, _ = pipeline
    m = store.experiment("mechanism", "main")
    assert m["gini"] > m["initial_gini"] and m["key_share"] > 0.5
    assert m["fidelity"]["variance_explained"] == pytest.approx(m["clock_attribution"]["total_explained"])
    assert m["non_key_explained"] < 0.05 < m["fidelity"]["variance_explained"]
    layers = m["sum_dependence_by_layer"]
    assert layers["hook_resid_mid"] < layers["hook_resid_post"]              # the sum emerges through the MLP
    f = store.get("interventions", "main", "frequencies")
    assert f["remove_all_key"]["acc"] < f["remove_random_non_key"]["acc_mean"]
    assert len(store.get("progress", "main", "measures")) >= 5
    probes = store.get("probes", "main", "key")
    assert probes["hook_mlp_post"]["sum_mean"] > probes["hook_resid_mid"]["sum_mean"]
    assert len(store.get("sae", "main", "settings")) == 2 and "median_key_span_share" in store.get("sae", "main", "neuron_reference")


def test_operations_are_analysed_in_the_right_basis(pipeline):
    _, store, _, _ = pipeline
    ops = store.experiment("operations")
    assert {v["operation"] for v in ops.values()} == {"add", "sub", "mul", "quad"}
    mul = ops["op_mul"]
    assert mul["discrete_log"]["group_order"] == P - 1 and mul["additive"]["group_order"] == P
    assert "discrete_log" not in ops["op_sub"] and ops["op_sub"]["additive"]["view"] == "additive"
    if mul["grok_epoch"] is not None:                                        # when it generalises, the structure
        assert mul["discrete_log"]["gini"] > mul["additive"]["gini"]         # shows up only in the discrete-log basis


def test_report_files(pipeline):
    root, _, _, figures = pipeline
    results = root / "results"
    assert len(figures) == 9
    for name in figures:
        assert (results / "figures" / name).stat().st_size > 5_000
    tables = (results / "tables.md").read_text()
    for heading in ("## Runs", "## Seeds", "## Weight decay", "## Training fraction", "## Operations"):
        assert heading in tables
    assert "| wd0 |" in tables and "never" in tables                         # a run that did not generalise
    summary = json.loads((results / "summary.json").read_text())
    assert set(summary["experiments"]) == set(EXPERIMENTS) and "main" in summary["runs"]
    data = json.loads((results / "explorer_data.json").read_text())
    assert data["p"] == P and len(data["snapshots"]) >= 5
    snap = data["snapshots"][-1]
    assert len(snap["spectrum"]) == P // 2 and abs(sum(snap["spectrum"]) - 1) < 1e-3
    assert len(data["neurons"]["best_frequency"]) == 256
    assert data["history"]["epoch"][0] == 0 and len(data["history"]["epoch"]) == len(data["history"]["test_acc"])


def test_unknown_experiment_is_rejected(pipeline):
    root, store, _, _ = pipeline
    with pytest.raises(ValueError, match="unknown experiments"):
        run_experiments(store, root / "runs", only=["nope"])
    assert run_experiments(store, root / "runs", only=["grokking_curve"], quiet=True) == ["grokking_curve"]


def test_cli_lists_runs(pipeline, capsys):
    root, _, _, _ = pipeline
    cli_main(["list", "--runs-dir", str(root / "runs"), "--results-dir", str(root / "results")])
    out = capsys.readouterr().out
    assert "main" in out and "op_mul" in out and "weight_decay" in out
