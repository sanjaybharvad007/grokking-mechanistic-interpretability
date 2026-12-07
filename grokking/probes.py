"""Linear probes: where in the network is the *sum* represented?

The clock algorithm needs cos(w(a+b)) and sin(w(a+b)). By the angle-addition
identities these are products, such as cos(wa)cos(wb) - sin(wa)sin(wb), of
quantities that are each linear in one input. Attention can only add the two
inputs' embeddings, so right after attention the sum should NOT be linearly
readable; the MLP's non-linearity has to multiply. A probe before and after
the MLP tests exactly that.

Probes are ridge regressions fitted on training pairs and scored (R^2) on
held-out pairs, so a high score cannot come from memorising the probe's data.
"""
from __future__ import annotations

import math

import torch

from grokking.views import GroupView, activation_grid


def sum_targets(view: GroupView, k: int) -> torch.Tensor:
    """``[n * n, 2]``: cos and sin of ``w_k (a + sign*b)`` for every input pair, in group order."""
    i = torch.arange(view.n, dtype=torch.float64)
    angle = 2 * math.pi * k / view.n * (i[:, None] + view.sign_b * i[None, :])
    return torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1).reshape(-1, 2)


def input_targets(view: GroupView, k: int) -> torch.Tensor:
    """``[n * n, 2]``: cos and sin of ``w_k a`` alone."""
    i = torch.arange(view.n, dtype=torch.float64)
    angle = (2 * math.pi * k / view.n * i)[:, None].expand(view.n, view.n)
    return torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1).reshape(-1, 2)


def symmetric_targets(view: GroupView, k: int) -> torch.Tensor:
    """``[n * n, 2]``: ``cos(w a) + cos(w b)`` and ``sin(w a) + sign * sin(w b)``.

    These are what a model needs from its two inputs when it does not care
    which is which, and they are linear in the two embeddings, so attention
    can deliver them without any non-linearity.
    """
    i = torch.arange(view.n, dtype=torch.float64)
    w = 2 * math.pi * k / view.n
    cos = torch.cos(w * i)[:, None] + torch.cos(w * i)[None, :]
    sin = torch.sin(w * i)[:, None] + view.sign_b * torch.sin(w * i)[None, :]
    return torch.stack([cos, sin], dim=-1).reshape(-1, 2)


def ridge_r2(x: torch.Tensor, y: torch.Tensor, train: torch.Tensor, ridge: float = 1e-3) -> float:
    """Fit ``y ~ x`` on the ``train`` rows, return R^2 on the remaining rows."""
    x, y = x.double(), y.double()
    mean, std = x[train].mean(0), x[train].std(0).clamp(min=1e-8)
    x = (x - mean) / std
    x = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], dim=1)
    xt, yt = x[train], y[train]
    gram = xt.T @ xt + ridge * len(xt) * torch.eye(x.shape[1], dtype=torch.float64)
    weights = torch.linalg.solve(gram, xt.T @ yt)
    held = ~train
    residual = y[held] - x[held] @ weights
    total = y[held] - yt.mean(0)
    return float(1 - residual.pow(2).sum() / total.pow(2).sum())


def probe_sum(model, view: GroupView, frequencies: list[int], train_mask: torch.Tensor,
              hooks: tuple[str, ...] = ("hook_resid_mid", "hook_mlp_post", "hook_resid_post")) -> dict:
    """R^2 of three probes at several points in the network.

    ``input_a``    cos/sin of one input alone
    ``symmetric``  the two inputs' waves added together (linear in the embeddings)
    ``sum``        cos/sin of the *sum* of the inputs (needs a multiplication)
    """
    train = train_mask.reshape(-1)
    targets = {"sum": sum_targets, "symmetric": symmetric_targets, "input_a": input_targets}
    out: dict = {}
    for hook in hooks:
        act = activation_grid(model, view, hook).reshape(view.n * view.n, -1)
        out[hook] = {}
        for kind, make in targets.items():
            scores = {str(k): ridge_r2(act, make(view, k), train) for k in frequencies}
            out[hook][kind] = scores
            out[hook][f"{kind}_mean"] = float(sum(scores.values()) / max(len(scores), 1))
    return out
