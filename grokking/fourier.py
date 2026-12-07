"""Fourier analysis on the cyclic group Z_n.

The functions on {0, ..., n-1} have an orthonormal basis of waves:

    constant,  cos(2 pi k x / n),  sin(2 pi k x / n)   for k = 1 .. n/2

(for even n the highest frequency has only a cosine). A model that solves
modular addition by "clock arithmetic" should represent its inputs in a few
of these waves, so every analysis here starts by changing to this basis.

Row 0 of the basis is the constant; frequency k >= 1 occupies rows 2k-1 (cos)
and 2k (sin).
"""
from __future__ import annotations

import math

import torch


def n_frequencies(n: int) -> int:
    """Number of non-constant frequencies on Z_n."""
    return n // 2


def fourier_basis(n: int) -> torch.Tensor:
    """Orthonormal ``[n, n]`` matrix whose rows are the Fourier waves on Z_n."""
    x = torch.arange(n, dtype=torch.float64)
    rows = [torch.full((n,), 1.0 / math.sqrt(n), dtype=torch.float64)]
    for k in range(1, n // 2 + 1):
        angle = 2 * math.pi * k * x / n
        if n % 2 == 0 and k == n // 2:  # Nyquist frequency: sin vanishes, cos alternates +1, -1
            rows.append(torch.cos(angle) / math.sqrt(n))
        else:
            rows.append(torch.cos(angle) * math.sqrt(2.0 / n))
            rows.append(torch.sin(angle) * math.sqrt(2.0 / n))
    return torch.stack(rows)


def row_frequencies(n: int) -> torch.Tensor:
    """Frequency of each basis row: ``[0, 1, 1, 2, 2, ...]``."""
    return torch.tensor([0] + [(i + 1) // 2 for i in range(1, n)])


def to_fourier(x: torch.Tensor) -> torch.Tensor:
    """Change the first axis of ``x [n, ...]`` to the Fourier basis."""
    basis = fourier_basis(x.shape[0])
    return torch.einsum("fx,x...->f...", basis, x.double())


def frequency_power(coefficients: torch.Tensor) -> torch.Tensor:
    """Squared norm per frequency, combining cos and sin: ``[n/2 + 1]``, index 0 is the constant."""
    n = coefficients.shape[0]
    power = (coefficients.double() ** 2).reshape(n, -1).sum(dim=1)
    out = torch.zeros(n_frequencies(n) + 1, dtype=torch.float64)
    out.index_add_(0, row_frequencies(n), power)
    return out


def fourier_2d(grid: torch.Tensor) -> torch.Tensor:
    """Change both leading axes of ``grid [n, n, ...]`` to the Fourier basis."""
    basis = fourier_basis(grid.shape[0])
    return torch.einsum("fa,gb,ab...->fg...", basis, basis, grid.double())


def primitive_root(p: int) -> int:
    """Smallest generator of the multiplicative group mod a prime p."""
    order = p - 1
    factors = {q for q in range(2, order + 1) if order % q == 0 and all(q % d for d in range(2, int(q ** 0.5) + 1))}
    for g in range(2, p):
        if all(pow(g, order // q, p) != 1 for q in factors):
            return g
    raise ValueError(f"{p} has no primitive root (is it prime?)")


def discrete_log_tokens(p: int) -> torch.Tensor:
    """``tokens[i] = g^i mod p`` for i = 0 .. p-2: the non-zero residues in order of their discrete log.

    Multiplication mod p on non-zero residues is addition of these exponents
    mod p-1, so in this ordering a multiplicative task becomes an additive one.
    """
    g = primitive_root(p)
    return torch.tensor([pow(g, i, p) for i in range(p - 1)])
