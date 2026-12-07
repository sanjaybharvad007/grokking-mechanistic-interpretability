"""Check the shipped model against the published numbers, without retraining anything.

    python scripts/inspect_model.py

Loads results/main_model.pt, re-derives the headline measurements from the
weights alone and prints them next to the values stored in results/summary.json.
Exits non-zero if any of them disagree.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grokking.algorithm import fidelity  # noqa: E402
from grokking.interventions import evaluate, patched_parameter, remove_frequencies  # noqa: E402
from grokking.model import Transformer  # noqa: E402
from grokking.neurons import neuron_summary  # noqa: E402
from grokking.spectrum import spectrum_summary  # noqa: E402
from grokking.tasks import make_dataset  # noqa: E402
from grokking.train import RunConfig  # noqa: E402
from grokking.views import activation_grid, logit_grid, view_for  # noqa: E402


def measure(results: Path = ROOT / "results") -> dict:
    cfg = RunConfig.from_dict(json.loads((results / "main_config.json").read_text()))
    model = Transformer(cfg.model)
    model.load_state_dict(torch.load(results / "main_model.pt", weights_only=True))
    view = view_for(cfg.task.operation, cfg.task.p)
    held_out = ~make_dataset(cfg.task).train_mask()[view.tokens][:, view.tokens]
    spectrum = spectrum_summary(model.W_E.detach(), view)
    keys = spectrum["key_frequencies"]
    fid = fidelity(logit_grid(model, view), view, keys, held_out)
    with patched_parameter(model, "W_E", remove_frequencies(model.W_E.detach(), view, keys)):
        without = evaluate(model, view, held_out)
    return {
        "key_frequencies": sorted(keys),
        "key_share": spectrum["key_share"],
        "test_accuracy": fid["network_test_acc"],
        "logit_variance_explained": fid["variance_explained"],
        "clean_neuron_fraction": neuron_summary(activation_grid(model, view, "hook_mlp_post"), keys)["clean_fraction"],
        "accuracy_without_key_frequencies": without["acc"],
    }


def published(results: Path = ROOT / "results") -> dict:
    e = json.loads((results / "summary.json").read_text())["experiments"]
    m = e["mechanism"]["main"]
    return {
        "key_frequencies": sorted(m["key_frequencies"]),
        "key_share": m["key_share"],
        "test_accuracy": m["fidelity"]["network_test_acc"],
        "logit_variance_explained": m["fidelity"]["variance_explained"],
        "clean_neuron_fraction": m["neurons"]["clean_fraction"],
        "accuracy_without_key_frequencies": e["interventions"]["main"]["frequencies"]["remove_all_key"]["acc"],
    }


def main() -> int:
    torch.set_num_threads(1)
    got, want = measure(), published()
    ok = True
    for key in want:
        same = got[key] == want[key] if isinstance(want[key], list) else abs(got[key] - want[key]) < 1e-4
        ok &= same
        shown = got[key] if isinstance(got[key], list) else f"{got[key]:.4f}"
        print(f"{'ok ' if same else 'BAD'} {key:<34} {shown}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
