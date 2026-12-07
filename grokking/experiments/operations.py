"""E8. Does the explanation transfer to other operations?

Prediction: a model that learns a cyclic-group operation represents its inputs
in the Fourier basis *of that group*. Subtraction shares addition's group, so
the same analysis should work unchanged. Multiplication mod p is cyclic too,
but in the discrete-log ordering of the non-zero residues; its embedding
should look unstructured in the additive basis and sparse in the discrete-log
basis. ``quad`` is not a group operation and is included as a control.
"""
from __future__ import annotations

from pathlib import Path

from grokking.algorithm import fidelity
from grokking.experiments.common import delay_ratio, load
from grokking.neurons import neuron_summary
from grokking.progress import view_train_mask
from grokking.spectrum import spectrum_summary
from grokking.store import Store
from grokking.views import activation_grid, logit_grid, view_for


def _analyse(run, view) -> dict:
    model = run.model()
    spectrum = spectrum_summary(model.W_E.detach(), view)
    keys = spectrum["key_frequencies"]
    out = {"view": view.name, "group_order": view.n, "spectrum": spectrum["spectrum"], "key_frequencies": sorted(keys),
           "key_share": spectrum["key_share"], "top5_share": spectrum["top5_share"],
           "uniform_top5_share": spectrum["uniform_top5_share"], "gini": spectrum["gini"]}
    if keys:
        fid = fidelity(logit_grid(model, view), view, keys, ~view_train_mask(run, view))
        neurons = neuron_summary(activation_grid(model, view, "hook_mlp_post"), keys)
        out.update(variance_explained=fid["variance_explained"], formula_agreement=fid["agreement"],
                   clean_neuron_fraction=neurons["clean_fraction"])
    return out


def operations(store: Store, runs_dir: Path) -> None:
    for r in store.runs("main") + store.runs("operation"):
        run = load(store, runs_dir, r["name"])
        op, p = run.config.task.operation, run.config.task.p
        s = r["summary"]
        store.put_many("operations", r["name"], {
            "operation": op, "memorise_epoch": s["memorise_epoch"], "grok_epoch": s["grok_epoch"],
            "delay_ratio": delay_ratio(s), "final_test_acc": s["final_test_acc"], "epochs_run": s["epochs_run"],
        })
        store.put("operations", r["name"], "additive", detail=_analyse(run, view_for(op, p, "additive")))
        if op == "mul":
            store.put("operations", r["name"], "discrete_log", detail=_analyse(run, view_for(op, p, "natural")))
