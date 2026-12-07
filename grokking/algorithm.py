"""The algorithm, written down without the network.

The strongest test of a mechanistic explanation is to replace the network by
the explanation. The claim is that the trained model computes

    logit(c | a, b)  =  sum over key frequencies k of   alpha_k * cos(w_k (a + b - c))

so this module builds exactly that table from a handful of numbers (one
amplitude per key frequency) and compares it with the network's own logits.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from grokking.logits import centre, clock_attribution, clock_direction
from grokking.views import GroupView


def clock_logits(view: GroupView, coefficients: dict[str, float]) -> torch.Tensor:
    """``[n, n, n]`` logits of the closed-form algorithm with the given amplitude per frequency."""
    out = torch.zeros(view.n, view.n, view.n, dtype=torch.float64)
    for k, coef in coefficients.items():
        out += coef * clock_direction(view, int(k))
    return out


def grid_loss(logits: torch.Tensor, view: GroupView, mask: torch.Tensor | None = None) -> tuple[float, float]:
    """Cross-entropy and accuracy of an ``[n, n, n]`` logit table, optionally on a subset of input pairs."""
    target = view.target_index()
    if mask is None:
        mask = torch.ones(view.n, view.n, dtype=torch.bool)
    flat, labels = logits[mask].double(), target[mask]
    return float(F.cross_entropy(flat, labels)), float((flat.argmax(-1) == labels).float().mean())


def fidelity(network_logits: torch.Tensor, view: GroupView, key_frequencies: list[int],
             test_mask: torch.Tensor | None = None) -> dict:
    """How well the closed-form algorithm stands in for the network.

    * ``variance_explained``: share of the network's (centred) logit variance the formula reproduces
    * ``agreement``: fraction of inputs where both pick the same answer
    * the formula's own accuracy and loss on held-out pairs, next to the network's
    """
    attribution = clock_attribution(network_logits, view, key_frequencies)
    formula = clock_logits(view, attribution["coefficients"])
    net_loss, net_acc = grid_loss(network_logits, view, test_mask)
    formula_loss, formula_acc = grid_loss(formula, view, test_mask)
    residual = centre(network_logits) - formula
    return {
        "frequencies": key_frequencies,
        "amplitudes": attribution["coefficients"],
        "variance_explained": attribution["total_explained"],
        "agreement": float((formula.argmax(-1) == network_logits.argmax(-1)).float().mean()),
        "network_test_loss": net_loss, "network_test_acc": net_acc,
        "formula_test_loss": formula_loss, "formula_test_acc": formula_acc,
        "residual_rms": float(residual.pow(2).mean().sqrt()),
        "logit_rms": float(centre(network_logits).pow(2).mean().sqrt()),
    }
