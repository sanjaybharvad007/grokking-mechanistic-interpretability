"""Experiments about *when* generalisation happens: the main curve, seeds and two sweeps."""
from __future__ import annotations

from pathlib import Path

from grokking.algorithm import fidelity
from grokking.experiments.common import delay_ratio, load, natural_view
from grokking.neurons import neuron_summary
from grokking.progress import view_train_mask
from grokking.spectrum import spectrum_summary
from grokking.stats import summarise
from grokking.store import Store
from grokking.views import activation_grid, logit_grid

MAIN = "main"


def grokking_curve(store: Store, runs_dir: Path) -> None:
    """E1. The headline phenomenon on the baseline run."""
    s = store.run(MAIN)["summary"]
    store.put_many("grokking_curve", MAIN, {
        "memorise_epoch": s["memorise_epoch"], "grok_epoch": s["grok_epoch"], "delay_ratio": delay_ratio(s),
        "epochs_run": s["epochs_run"], "final_train_loss": s["final_train_loss"], "final_test_loss": s["final_test_loss"],
        "final_test_acc": s["final_test_acc"], "seconds": s["seconds"],
    })


def seeds(store: Store, runs_dir: Path) -> None:
    """E2. Is the result specific to one initialisation and data split?"""
    rows = store.runs("main") + store.runs("seeds")
    for r in rows:
        run = load(store, runs_dir, r["name"])
        view = natural_view(run)
        model = run.model()
        spectrum = spectrum_summary(model.W_E.detach(), view)
        keys = spectrum["key_frequencies"]
        values = {"memorise_epoch": r["summary"]["memorise_epoch"], "grok_epoch": r["summary"]["grok_epoch"],
                  "delay_ratio": delay_ratio(r["summary"]), "final_test_acc": r["summary"]["final_test_acc"],
                  "key_frequencies": sorted(keys), "n_key_frequencies": len(keys), "key_share": spectrum["key_share"],
                  "gini": spectrum["gini"]}
        if keys:
            neurons = neuron_summary(activation_grid(model, view, "hook_mlp_post"), keys)
            fid = fidelity(logit_grid(model, view), view, keys, ~view_train_mask(run, view))
            values.update(clean_neuron_fraction=neurons["clean_fraction"], variance_explained=fid["variance_explained"])
        store.put_many("seeds", r["name"], values)
    grokked = [r for r in rows if r["summary"]["grok_epoch"] is not None]
    aggregate = {"runs": len(rows), "generalised": len(grokked)}
    for key in ("memorise_epoch", "grok_epoch", "delay_ratio", "key_share", "n_key_frequencies", "variance_explained",
                "clean_neuron_fraction"):
        values = [v for v in (store.experiment("seeds", r["name"]).get(key) for r in grokked) if v is not None]
        if values:
            aggregate[key] = summarise(values)
    store.put("seeds", MAIN, "aggregate", detail=aggregate)


def _sweep(store: Store, experiment: str, group: str, value_of) -> None:
    for r in store.runs("main") + store.runs(group):
        s = r["summary"]
        store.put_many(experiment, r["name"], {
            "setting": value_of(r["config"]), "memorise_epoch": s["memorise_epoch"], "grok_epoch": s["grok_epoch"],
            "delay_ratio": delay_ratio(s), "epochs_run": s["epochs_run"], "final_train_acc": s["final_train_acc"],
            "final_test_acc": s["final_test_acc"], "final_test_loss": s["final_test_loss"],
            "final_weight_norm": s["final_weight_norm"],
        })


def weight_decay(store: Store, runs_dir: Path) -> None:
    """E3. Does generalisation need weight decay, and does more of it come sooner?"""
    _sweep(store, "weight_decay", "weight_decay", lambda c: c["train"]["weight_decay"])


def train_fraction(store: Store, runs_dir: Path) -> None:
    """E4. How does the amount of training data change the delay?"""
    _sweep(store, "train_fraction", "train_fraction", lambda c: c["task"]["train_fraction"])
