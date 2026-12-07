"""Do the logits have the form the clock algorithm predicts?

If the model computes the answer by clock arithmetic, the logit for candidate
answer c on input (a, b) should be a sum over key frequencies of

    cos(w_k * (a + b - c)),        w_k = 2 pi k / n

which is largest exactly when c = a + b. Each such function is a direction in
the space of all ``[n, n, n]`` logit tables, and directions for different k
are orthogonal, so "how much of the logits is explained by frequency k" is a
projection.
"""
from __future__ import annotations

import math

import torch

from grokking.views import GroupView


def clock_direction(view: GroupView, k: int) -> torch.Tensor:
    """Unit-norm ``[n, n, n]`` table of ``cos(w_k (a + sign*b - c))`` in group order."""
    n = view.n
    i = torch.arange(n, dtype=torch.float64)
    angle = 2 * math.pi * k / n * (i[:, None, None] + view.sign_b * i[None, :, None] - i[None, None, :])
    u = torch.cos(angle)
    return u / u.norm()


def centre(logits: torch.Tensor) -> torch.Tensor:
    """Subtract each input's mean logit: adding a constant to all answers changes no prediction."""
    return logits.double() - logits.double().mean(dim=-1, keepdim=True)


def clock_attribution(logits: torch.Tensor, view: GroupView, frequencies: list[int]) -> dict:
    """Project centred logits onto the clock directions of ``frequencies``.

    Returns the coefficient and the fraction of logit variance explained per
    frequency, and the total fraction explained by all of them together.
    """
    centred = centre(logits)
    total = float((centred ** 2).sum())
    out = {"coefficients": {}, "explained": {}}
    for k in frequencies:
        coef = float((centred * clock_direction(view, k)).sum())
        out["coefficients"][str(k)] = coef
        out["explained"][str(k)] = coef ** 2 / total
    out["total_explained"] = float(sum(out["explained"].values()))
    return out


def project_onto_clock(logits: torch.Tensor, view: GroupView, frequencies: list[int]) -> torch.Tensor:
    """The part of the (centred) logits that lies in the span of the clock directions."""
    centred = centre(logits)
    out = torch.zeros_like(centred)
    for k in frequencies:
        u = clock_direction(view, k)
        out += (centred * u).sum() * u
    return out
