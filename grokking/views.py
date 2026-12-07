"""Group views: how each operation looks as addition on a cyclic group.

Every analysis in this project asks "is the model doing clock arithmetic?".
For that question to make sense the task must be written as
``index(c) = index(a) + sign * index(b)  (mod n)`` for some relabelling of
tokens by group elements:

    add   identity labelling, n = p,     a + b
    sub   identity labelling, n = p,     a - b
    mul   discrete-log labelling of the non-zero residues, n = p - 1,   log a + log b

A view bundles that relabelling so the same code analyses all three. The
``additive`` view applied to a multiplication model is the control: the
structure should not be visible in the wrong basis.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from grokking.fourier import discrete_log_tokens
from grokking.hooks import HookedModule


@dataclass(frozen=True)
class GroupView:
    name: str
    n: int                 # group order
    tokens: torch.Tensor   # tokens[i] = the token playing the role of group element i
    sign_b: int = 1        # +1 for a + b, -1 for a - b

    def target_index(self) -> torch.Tensor:
        """``[n, n]`` group index of the correct answer for inputs (i, j)."""
        i = torch.arange(self.n)
        return (i[:, None] + self.sign_b * i[None, :]) % self.n

    def inputs(self, eq_token: int) -> torch.Tensor:
        """Token sequences for every (i, j) in group order: ``[n * n, 3]``."""
        a = self.tokens.repeat_interleave(self.n)
        b = self.tokens.repeat(self.n)
        return torch.stack([a, b, torch.full_like(a, eq_token)], dim=1)


def view_for(operation: str, p: int, kind: str = "natural") -> GroupView:
    """The view in which ``operation`` is cyclic addition.

    ``kind="additive"`` forces the identity labelling (used as a control for
    multiplication); ``kind="natural"`` picks the right one for the operation.
    """
    if operation == "mul" and kind == "natural":
        return GroupView("discrete-log", p - 1, discrete_log_tokens(p), 1)
    if operation == "sub":
        return GroupView("additive", p, torch.arange(p), -1)
    return GroupView("additive", p, torch.arange(p), 1)


@torch.no_grad()
def activation_grid(model: HookedModule, view: GroupView, hook: str) -> torch.Tensor:
    """Activations at ``hook`` for every input pair, arranged as ``[n, n, ...]`` in group order."""
    _, cache = model.run_with_cache(view.inputs(model.cfg.p), names=[hook])
    act = cache[hook]
    return act.reshape(view.n, view.n, *act.shape[1:])


@torch.no_grad()
def logit_grid(model: HookedModule, view: GroupView) -> torch.Tensor:
    """Logits as ``[n, n, n]``: inputs (i, j) and candidate answers, all in group order."""
    logits = model(view.inputs(model.cfg.p))
    return logits[:, view.tokens].reshape(view.n, view.n, view.n)
