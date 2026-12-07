"""Modular arithmetic tasks.

Every task is "given a and b in {0..p-1}, predict a (op) b mod p". The input
is the three-token sequence ``[a, b, =]`` and the label is the answer. The
full dataset is all p^2 pairs; a random fraction is used for training and the
rest is held out, which is what makes memorisation and generalisation
distinguishable.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

OPERATIONS = {
    "add": lambda a, b, p: (a + b) % p,
    "sub": lambda a, b, p: (a - b) % p,
    "mul": lambda a, b, p: (a * b) % p,
    # not a group operation: a control with no Fourier-friendly structure in either basis
    "quad": lambda a, b, p: (a * a + a * b + b * b) % p,
}


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % d for d in range(2, int(n ** 0.5) + 1))


@dataclass(frozen=True)
class TaskConfig:
    p: int = 67
    operation: str = "add"
    train_fraction: float = 0.4
    seed: int = 0  # controls the train/test split only

    def __post_init__(self):
        if not is_prime(self.p):
            raise ValueError(f"p must be prime, got {self.p}")
        if self.operation not in OPERATIONS:
            raise ValueError(f"unknown operation {self.operation!r}; choose from {sorted(OPERATIONS)}")
        if not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be strictly between 0 and 1")


@dataclass
class Dataset:
    """All p^2 examples in a fixed order (index = a * p + b) and a train/test split."""

    config: TaskConfig
    inputs: torch.Tensor      # [p*p, 3] token ids; the last token is "=" with id p
    labels: torch.Tensor      # [p*p]
    train_idx: torch.Tensor
    test_idx: torch.Tensor

    @property
    def p(self) -> int:
        return self.config.p

    def train(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[self.train_idx], self.labels[self.train_idx]

    def test(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[self.test_idx], self.labels[self.test_idx]

    def train_mask(self) -> torch.Tensor:
        """Boolean ``[p, p]`` grid, True where (a, b) is a training example."""
        mask = torch.zeros(self.p * self.p, dtype=torch.bool)
        mask[self.train_idx] = True
        return mask.view(self.p, self.p)


def make_dataset(config: TaskConfig) -> Dataset:
    p = config.p
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    inputs = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    labels = OPERATIONS[config.operation](a, b, p)
    perm = torch.randperm(p * p, generator=torch.Generator().manual_seed(config.seed))
    n_train = int(round(config.train_fraction * p * p))
    return Dataset(config, inputs, labels, perm[:n_train].sort().values, perm[n_train:].sort().values)
