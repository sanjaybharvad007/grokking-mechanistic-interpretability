"""Progress measures: what is changing while the test loss is flat?

Evaluated at every saved snapshot of a run, using the key frequencies of the
*final* model:

* **restricted loss**: the loss if only the clock part of the logits is kept.
  It falls as the generalising circuit forms, before test loss moves.
* **excluded loss**: the training loss if the clock part is removed. It rises
  as the model comes to rely on the circuit even for examples it had memorised.
* **key share**, **gini**: how concentrated the embedding is in the key frequencies.
* **weight norm**: what weight decay is reducing throughout.

Together they show that grokking is gradual: the circuit is built during the
plateau, and the sudden drop in test loss is the last step (removing the
memorised solution), not the first.
"""
from __future__ import annotations

import torch

from grokking.algorithm import grid_loss
from grokking.logits import centre, clock_attribution, project_onto_clock
from grokking.spectrum import embedding_spectrum, gini
from grokking.train import Run
from grokking.views import GroupView, logit_grid


def view_train_mask(run: Run, view: GroupView) -> torch.Tensor:
    """``[n, n]`` training mask in the view's group order."""
    mask = run.dataset().train_mask()
    return mask[view.tokens][:, view.tokens]


def measures_at(model, view: GroupView, key_frequencies: list[int], train_mask: torch.Tensor) -> dict:
    logits = logit_grid(model, view)
    clock = project_onto_clock(logits, view, key_frequencies)
    spectrum = embedding_spectrum(model.W_E.detach(), view)
    waves = spectrum[1:] / spectrum[1:].sum()
    train_loss, train_acc = grid_loss(logits, view, train_mask)
    test_loss, test_acc = grid_loss(logits, view, ~train_mask)
    return {
        "train_loss": train_loss, "test_loss": test_loss, "train_acc": train_acc, "test_acc": test_acc,
        "restricted_loss": grid_loss(clock, view)[0],
        "excluded_loss": grid_loss(centre(logits) - clock, view, train_mask)[0],
        "clock_explained": clock_attribution(logits, view, key_frequencies)["total_explained"],
        "key_share": float(sum(waves[k - 1] for k in key_frequencies)),
        "gini": gini(waves),
        "weight_norm": model.weight_norm(),
    }


def progress_measures(run: Run, view: GroupView, key_frequencies: list[int]) -> list[dict]:
    """One dict per snapshot, in training order, each with its ``epoch``."""
    mask = view_train_mask(run, view)
    return [{"epoch": epoch, **measures_at(run.model(epoch), view, key_frequencies, mask)}
            for epoch in run.snapshot_epochs()]


def phases(measures: list[dict], memorise_epoch: int | None, grok_epoch: int | None) -> dict:
    """Split training into the three phases described by Nanda et al. (2023).

    memorisation       until training accuracy is (sustainedly) perfect
    circuit formation  until test accuracy is perfect: restricted loss falls, excluded loss rises
    cleanup            afterwards: weight decay removes what is left of the memorised solution
    """
    def at(epoch):
        return min(measures, key=lambda m: abs(m["epoch"] - epoch)) if epoch is not None else None

    start, mem, grok, end = measures[0], at(memorise_epoch), at(grok_epoch), measures[-1]
    out = {"memorise_epoch": memorise_epoch, "grok_epoch": grok_epoch}
    for name, m in (("start", start), ("memorised", mem), ("generalised", grok), ("end", end)):
        if m is not None:
            out[name] = {k: m[k] for k in ("epoch", "train_loss", "test_loss", "restricted_loss", "excluded_loss",
                                           "key_share", "weight_norm")}
    return out
