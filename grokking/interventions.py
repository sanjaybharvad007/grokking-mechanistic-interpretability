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


def mean_ablation_hook(mean: torch.Tensor, index: int | None = None):
    """Hook that replaces an activation (or one slice along axis 1) by its dataset mean."""
    def hook(act: torch.Tensor, name: str) -> torch.Tensor:
        out = act.clone()
        if index is None:
            out[:] = mean
        else:
            out[:, index] = mean[index]
        return out
    return hook


@torch.no_grad()
def head_ablations(model: HookedModule, view: GroupView, mask: torch.Tensor | None = None) -> dict:
    """Effect of mean-ablating each attention head, and where each head attends."""
    inputs = view.inputs(model.cfg.p)
    head_out = activation_grid(model, view, "hook_head_out").reshape(-1, model.cfg.n_heads, model.cfg.d_model)
    pattern = activation_grid(model, view, "hook_attn_pattern").reshape(-1, model.cfg.n_heads, 3)
    mean = head_out.mean(dim=0)
    out = {"baseline": evaluate(model, view, mask), "heads": {}}
    for h in range(model.cfg.n_heads):
        logits = model.run_with_hooks(inputs, hooks=[("hook_head_out", mean_ablation_hook(mean, h))])
        grid = logits[:, view.tokens].reshape(view.n, view.n, view.n)
        loss, acc = grid_loss(grid, view, mask)
        attention = pattern[:, h].mean(dim=0)
        out["heads"][str(h)] = {"loss": loss, "acc": acc, "attention_to_a": float(attention[0]),
                                "attention_to_b": float(attention[1]), "attention_to_eq": float(attention[2])}
    logits = model.run_with_hooks(inputs, hooks=[("hook_head_out", mean_ablation_hook(mean))])
    loss, acc = grid_loss(logits[:, view.tokens].reshape(view.n, view.n, view.n), view, mask)
    out["all_heads"] = {"loss": loss, "acc": acc}
    return out


@torch.no_grad()
def activation_patch(model: HookedModule, clean: torch.Tensor, corrupt: torch.Tensor, hook: str,
                     index: int | None = None) -> torch.Tensor:
    """Logits on ``corrupt`` inputs with the activation at ``hook`` copied from the ``clean`` run.

    If patching an activation makes the model answer as it would on the clean
    input, that activation carries the information that distinguishes the two.
    """
    _, cache = model.run_with_cache(clean, names=[hook])
    source = cache[hook]

    def patch(act: torch.Tensor, name: str) -> torch.Tensor:
        if index is None:
            return source
        out = act.clone()
        out[:, index] = source[:, index]
        return out

    return model.run_with_hooks(corrupt, hooks=[(hook, patch)])
