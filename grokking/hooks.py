"""A small hook system for reading and editing activations.

Every interesting intermediate value in the model passes through a named
``HookPoint``. Reading activations (caching), replacing them (ablation,
patching) and editing them (steering) are then all the same operation:
attach a function to a hook point for the duration of one forward pass.

This is the idea behind TransformerLens, reduced to what this project needs.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterable

import torch
import torch.nn as nn

# A hook receives (activation, hook_name). Returning a tensor replaces the
# activation; returning None leaves it unchanged.
HookFn = Callable[[torch.Tensor, str], "torch.Tensor | None"]


class HookPoint(nn.Module):
    """Identity module whose output can be observed or replaced."""

    def __init__(self):
        super().__init__()
        self.name = ""
        self._hooks: list[HookFn] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for fn in self._hooks:
            out = fn(x, self.name)
            if out is not None:
                x = out
        return x


class HookedModule(nn.Module):
    """Base class: names every HookPoint and provides cached / hooked forward passes."""

    def setup_hooks(self) -> None:
        self.hook_points: dict[str, HookPoint] = {}
        for name, module in self.named_modules():
            if isinstance(module, HookPoint):
                module.name = name
                self.hook_points[name] = module

    @contextmanager
    def hooks(self, hooks: Iterable[tuple[str, HookFn]]):
        """Attach hooks for the duration of a ``with`` block; always removed afterwards."""
        attached: list[tuple[HookPoint, HookFn]] = []
        try:
            for name, fn in hooks:
                if name not in self.hook_points:
                    raise KeyError(f"no hook point named {name!r}; available: {sorted(self.hook_points)}")
                self.hook_points[name]._hooks.append(fn)
                attached.append((self.hook_points[name], fn))
            yield self
        finally:
            for point, fn in attached:
                point._hooks.remove(fn)

    def run_with_hooks(self, *args, hooks: Iterable[tuple[str, HookFn]] = (), **kwargs) -> torch.Tensor:
        with self.hooks(hooks):
            return self(*args, **kwargs)

    def run_with_cache(self, *args, names: Iterable[str] | None = None, **kwargs):
        """Forward pass that also returns ``{hook_name: activation}`` (detached)."""
        wanted = list(self.hook_points) if names is None else list(names)
        cache: dict[str, torch.Tensor] = {}

        def save(act: torch.Tensor, name: str) -> None:
            cache[name] = act.detach()

        out = self.run_with_hooks(*args, hooks=[(n, save) for n in wanted], **kwargs)
        return out, cache
