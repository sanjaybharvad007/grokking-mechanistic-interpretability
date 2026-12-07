"""Which frequencies does the embedding use?

A randomly initialised embedding spreads its norm evenly over all
frequencies. The claim to test is that a generalising model concentrates it
in a handful ("key frequencies").
"""
from __future__ import annotations

import torch

from grokking.fourier import frequency_power, to_fourier
from grokking.views import GroupView


def embedding_spectrum(W_E: torch.Tensor, view: GroupView) -> torch.Tensor:
    """Share of the embedding's squared norm at each frequency: ``[n/2 + 1]``, sums to 1.

    Index 0 is the constant component (the mean embedding); k >= 1 is frequency k.
    """
    power = frequency_power(to_fourier(W_E[view.tokens]))
    return power / power.sum()


def key_frequencies(spectrum: torch.Tensor, min_share: float = 0.05) -> list[int]:
    """Frequencies (k >= 1) holding more than ``min_share`` of the non-constant norm, strongest first."""
    waves = spectrum[1:] / spectrum[1:].sum()
    order = torch.argsort(waves, descending=True)
    return [int(k) + 1 for k in order if waves[k] > min_share]


def gini(values: torch.Tensor) -> float:
    """Inequality of a non-negative vector: 0 = perfectly even, towards 1 = concentrated in one entry."""
    x = torch.sort(values.double().flatten()).values
    n = len(x)
    if n == 0 or float(x.sum()) == 0:
        return 0.0
    index = torch.arange(1, n + 1, dtype=torch.float64)
    return float((2 * (index * x).sum() / (n * x.sum())) - (n + 1) / n)


def spectrum_summary(W_E: torch.Tensor, view: GroupView, min_share: float = 0.05) -> dict:
    spectrum = embedding_spectrum(W_E, view)
    waves = spectrum[1:] / spectrum[1:].sum()
    keys = key_frequencies(spectrum, min_share)
    top5 = torch.sort(waves, descending=True).values[:5].sum()
    return {
        "view": view.name,
        "spectrum": [round(float(v), 6) for v in spectrum],
        "key_frequencies": keys,
        "key_share": float(sum(waves[k - 1] for k in keys)),       # share of non-constant norm in the key frequencies
        "top5_share": float(top5),
        "uniform_top5_share": 5 / len(waves),                      # what an even spread would give
        "gini": gini(waves),
    }
