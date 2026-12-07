"""What does each MLP neuron compute?

Treat a neuron's activation as a function of the two inputs, a ``[n, n]``
grid, and take its 2-D Fourier transform. If the model does clock arithmetic
at frequency k, a neuron in that circuit is built from waves of frequency k
in a and in b only: the terms cos/sin(ka), cos/sin(kb) and their products.
The share of the neuron's (non-constant) variance in those terms says how
cleanly it belongs to frequency k.
"""
from __future__ import annotations

import torch

from grokking.fourier import fourier_2d, n_frequencies, row_frequencies


def neuron_frequency_shares(grid: torch.Tensor) -> torch.Tensor:
    """``grid [n, n, m]`` of activations -> ``[m, n/2]`` share of each neuron's variance at each frequency.

    Entry (neuron, k-1) is the fraction of the neuron's non-constant squared
    norm carried by terms that involve only frequency k (in a, in b, or both).
    Mixed terms (frequency k in a, a different frequency in b) count for no
    single frequency, so rows need not sum to 1.
    """
    n = grid.shape[0]
    coeffs = fourier_2d(grid) ** 2                      # [n, n, m]
    freq = row_frequencies(n)
    total = coeffs.sum(dim=(0, 1)) - coeffs[0, 0]        # exclude the constant term
    shares = torch.zeros(grid.shape[2], n_frequencies(n), dtype=torch.float64)
    for k in range(1, n_frequencies(n) + 1):
        rows = (freq == k) | (freq == 0)                # frequency k or constant, on each axis
        block = coeffs[rows][:, rows].sum(dim=(0, 1)) - coeffs[0, 0]
        shares[:, k - 1] = block / total.clamp(min=1e-30)
    return shares


def neuron_summary(grid: torch.Tensor, key_frequencies: list[int], clean_threshold: float = 0.85) -> dict:
    """How many neurons are single-frequency, and whether their frequencies are the embedding's key ones."""
    shares = neuron_frequency_shares(grid)
    best_share, best = shares.max(dim=1)
    best_freq = best + 1
    alive = grid.reshape(-1, grid.shape[2]).abs().max(dim=0).values > 1e-6
    clean = alive & (best_share >= clean_threshold)
    in_key = torch.tensor([int(f) in key_frequencies for f in best_freq])
    counts: dict[int, int] = {}
    for f in best_freq[clean].tolist():
        counts[f] = counts.get(f, 0) + 1
    return {
        "neurons": int(grid.shape[2]),
        "alive": int(alive.sum()),
        "clean_threshold": clean_threshold,
        "clean_fraction": float(clean.sum() / max(int(alive.sum()), 1)),       # of live neurons
        "clean_in_key_fraction": float((clean & in_key).sum() / max(int(clean.sum()), 1)),
        "median_best_share": float(best_share[alive].median()) if alive.any() else 0.0,
        "neurons_per_frequency": {str(k): v for k, v in sorted(counts.items())},
        "best_frequency": best_freq.tolist(),
        "best_share": [round(float(s), 4) for s in best_share],
    }


def key_span_shares(grid: torch.Tensor, key_frequencies: list[int]) -> torch.Tensor:
    """``[m]`` share of each unit's variance in terms whose a- and b-frequency are both key (or constant).

    Weaker than being single-frequency: a unit may mix several key
    frequencies and still score 1. It asks only whether the unit lives in the
    subspace the circuit uses.
    """
    n = grid.shape[0]
    coeffs = fourier_2d(grid) ** 2
    freq = row_frequencies(n)
    rows = torch.isin(freq, torch.tensor([0] + list(key_frequencies)))
    total = coeffs.sum(dim=(0, 1)) - coeffs[0, 0]
    inside = coeffs[rows][:, rows].sum(dim=(0, 1)) - coeffs[0, 0]
    return inside / total.clamp(min=1e-30)


def sum_dependence(grid: torch.Tensor, sign_b: int = 1) -> torch.Tensor:
    """``[m]`` share of each unit's variance explained by ``a + sign*b mod n`` alone.

    1 means the unit is a function of the answer only (it no longer knows the
    individual inputs); 0 means the answer tells you nothing about it.
    """
    n = grid.shape[0]
    i = torch.arange(n)
    s = ((i[:, None] + sign_b * i[None, :]) % n).reshape(-1)
    flat = grid.reshape(n * n, -1).double()
    centred = flat - flat.mean(dim=0)
    sums = torch.zeros(n, flat.shape[1], dtype=torch.float64).index_add_(0, s, centred)
    between = (sums / n) ** 2 * n                     # n inputs share each value of the sum
    return between.sum(dim=0) / centred.pow(2).sum(dim=0).clamp(min=1e-30)
