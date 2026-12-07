"""Causal tests: change one thing inside the model and see what breaks.

Observing that the embedding is sparse in the Fourier basis shows a
correlation. These interventions test the causal claims:

* **necessity**: removing the key frequencies from the embedding should
  destroy performance; removing the same number of other frequencies should not.
* **sufficiency**: keeping *only* the key frequencies should preserve it.
* **components**: replacing one attention head's output by its average shows
  how much the model depends on that head.
* **patching**: running the model on one input with an activation taken from
  another shows what information that activation carries.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from grokking.algorithm import grid_loss
from grokking.fourier import fourier_basis, n_frequencies, row_frequencies
from grokking.hooks import HookedModule
from grokking.views import GroupView, activation_grid, logit_grid


@contextmanager
def patched_parameter(model: torch.nn.Module, name: str, value: torch.Tensor):
    """Temporarily replace a parameter's value; restored on exit even if an error occurs."""
    param = dict(model.named_parameters())[name]
    original = param.data.clone()
    try:
        param.data = value.to(param.dtype)
        yield model
    finally:
        param.data = original


def remove_frequencies(W_E: torch.Tensor, view: GroupView, frequencies: list[int]) -> torch.Tensor:
    """A copy of the embedding with the given frequencies projected out of the view's token rows."""
    basis = fourier_basis(view.n)
    rows = torch.isin(row_frequencies(view.n), torch.tensor(frequencies, dtype=torch.long))
    waves = basis[rows]                                         # the cos and sin rows to remove
    tokens = W_E[view.tokens].double()
    out = W_E.clone()
    out[view.tokens] = (tokens - waves.T @ (waves @ tokens)).to(W_E.dtype)
    return out


def keep_only_frequencies(W_E: torch.Tensor, view: GroupView, frequencies: list[int]) -> torch.Tensor:
    """A copy of the embedding containing only the given frequencies (and the mean embedding)."""
    others = [k for k in range(1, n_frequencies(view.n) + 1) if k not in frequencies]
    return remove_frequencies(W_E, view, others)


@torch.no_grad()
def evaluate(model: HookedModule, view: GroupView, mask: torch.Tensor | None = None) -> dict:
    loss, acc = grid_loss(logit_grid(model, view), view, mask)
    return {"loss": loss, "acc": acc}


@torch.no_grad()
def frequency_ablations(model: HookedModule, view: GroupView, key_frequencies: list[int],
                        mask: torch.Tensor | None = None, n_random: int = 20, seed: int = 0) -> dict:
    """Necessity and sufficiency of the key frequencies, with a matched random control."""
    W_E = model.W_E.detach().clone()
    non_key = [k for k in range(1, n_frequencies(view.n) + 1) if k not in key_frequencies]

    def with_embedding(new: torch.Tensor) -> dict:
        with patched_parameter(model, "W_E", new):
            return evaluate(model, view, mask)

    out = {
        "baseline": evaluate(model, view, mask),
        "remove_all_key": with_embedding(remove_frequencies(W_E, view, key_frequencies)),
        "remove_all_non_key": with_embedding(remove_frequencies(W_E, view, non_key)),
        "keep_only_key": with_embedding(keep_only_frequencies(W_E, view, key_frequencies)),
        "remove_each_key": {str(k): with_embedding(remove_frequencies(W_E, view, [k])) for k in key_frequencies},
    }
    # control: remove as many non-key frequencies as there are key ones, chosen at random
    g = torch.Generator().manual_seed(seed)
    size = min(len(key_frequencies), len(non_key))
    losses, accs = [], []
    for _ in range(n_random if size else 0):
        pick = [non_key[i] for i in torch.randperm(len(non_key), generator=g)[:size].tolist()]
        r = with_embedding(remove_frequencies(W_E, view, pick))
        losses.append(r["loss"])
        accs.append(r["acc"])
    out["remove_random_non_key"] = {
        "n_frequencies": size, "trials": len(losses),
        "loss_mean": float(sum(losses) / max(len(losses), 1)), "loss_max": float(max(losses, default=0.0)),
        "acc_mean": float(sum(accs) / max(len(accs), 1)), "acc_min": float(min(accs, default=0.0)),
    }
    return out
