"""Sparse autoencoders on the MLP's neuron activations.

The Fourier analysis works because we guessed the right basis in advance. A
sparse autoencoder makes no such assumption: it learns an overcomplete set of
directions such that each activation vector is a sparse, non-negative
combination of them. If the features it finds turn out to be
single-frequency, the Fourier structure was discovered rather than assumed.

    features = ReLU(W_enc (x - b_dec) + b_enc)
    x_hat    = W_dec features + b_dec            (decoder columns have unit norm)
    loss     = |x - x_hat|^2 + l1 * sum(features)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from grokking.neurons import key_span_shares, neuron_frequency_shares, sum_dependence


class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dec = torch.randn(d_in, d_hidden, generator=g)
        self.W_dec = nn.Parameter(dec / dec.norm(dim=0, keepdim=True))
        self.W_enc = nn.Parameter(self.W_dec.detach().T.clone())     # tied at initialisation
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return features @ self.W_dec.T + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(x)
        return self.decode(features), features

    @torch.no_grad()
    def normalise_decoder(self) -> None:
        """Keep decoder columns at unit norm, so the L1 penalty cannot be dodged by scaling."""
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp(min=1e-8)


def train_sae(activations: torch.Tensor, d_hidden: int, l1: float = 3e-3, steps: int = 2000, lr: float = 1e-3,
              seed: int = 0) -> tuple[SparseAutoencoder, dict]:
    """Full-batch training on ``activations [N, d]``, rescaled so the mean vector norm is 1."""
    scale = float(activations.norm(dim=1).mean())
    x = activations.float() / scale
    sae = SparseAutoencoder(x.shape[1], d_hidden, seed)
    sae.b_dec.data = x.mean(dim=0)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        x_hat, features = sae(x)
        loss = (x - x_hat).pow(2).sum(dim=1).mean() + l1 * features.sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        sae.normalise_decoder()
    with torch.no_grad():
        x_hat, features = sae(x)
        variance = (x - x.mean(dim=0)).pow(2).sum()
        stats = {
            "d_in": x.shape[1], "d_hidden": d_hidden, "l1": l1, "steps": steps, "activation_scale": scale,
            "variance_explained": float(1 - (x - x_hat).pow(2).sum() / variance),
            "mean_active_features": float((features > 1e-6).float().sum(dim=1).mean()),   # "L0"
            "dead_features": int(((features > 1e-6).sum(dim=0) == 0).sum()),
        }
    return sae, stats


@torch.no_grad()
def feature_frequencies(sae: SparseAutoencoder, activations: torch.Tensor, n: int, key_frequencies: list[int],
                        scale: float, clean_threshold: float = 0.85, sign_b: int = 1) -> dict:
    """How do the learned features relate to the Fourier structure of the inputs?

    Reports, over live features: how many are single-frequency, how much of
    their variance lies in the subspace spanned by the key frequencies, and
    how much is determined by the sum of the inputs alone.
    """
    features = sae.encode(activations.float() / scale).reshape(n, n, -1)
    alive = features.reshape(-1, features.shape[-1]).max(dim=0).values > 1e-6
    live = features[..., alive]
    if live.shape[-1] == 0:
        return {"alive_features": 0, "clean_fraction": 0.0, "median_best_share": 0.0, "median_key_span_share": 0.0,
                "median_sum_dependence": 0.0}
    best_share = neuron_frequency_shares(live).max(dim=1).values
    return {
        "alive_features": int(alive.sum()),
        "clean_fraction": float((best_share >= clean_threshold).float().mean()),
        "median_best_share": float(best_share.median()),
        "median_key_span_share": float(key_span_shares(live, key_frequencies).median()),
        "median_sum_dependence": float(sum_dependence(live, sign_b).median()),
    }
