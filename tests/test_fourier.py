import math

import pytest
import torch

from grokking.fourier import (discrete_log_tokens, fourier_2d, fourier_basis, frequency_power, n_frequencies, primitive_root,
                              row_frequencies, to_fourier)


@pytest.mark.parametrize("n", [5, 6, 31, 66, 67])
def test_basis_is_orthonormal_for_odd_and_even_n(n):
    basis = fourier_basis(n)
    assert basis.shape == (n, n)
    assert torch.allclose(basis @ basis.T, torch.eye(n, dtype=torch.float64), atol=1e-10)
    freq = row_frequencies(n)
    assert freq[0] == 0 and int(freq.max()) == n_frequencies(n) and len(freq) == n


def test_a_pure_wave_has_all_its_power_at_one_frequency():
    n, k = 31, 4
    x = torch.arange(n, dtype=torch.float64)
    wave = 3 * torch.cos(2 * math.pi * k * x / n + 0.7) + 5            # phase-shifted cosine plus an offset
    power = frequency_power(to_fourier(wave))
    assert power.shape == (n_frequencies(n) + 1,)
    assert power[k] / power[1:].sum() > 1 - 1e-10                        # only frequency k among the waves
    assert power[0] == pytest.approx(25 * n)                             # the offset is the constant component
    assert power.sum() == pytest.approx(float((wave ** 2).sum()))        # Parseval: the transform preserves norm


def test_transform_acts_on_the_first_axis_only():
    x = torch.randn(31, 7, 3)
    coeffs = to_fourier(x)
    assert coeffs.shape == (31, 7, 3)
    assert torch.allclose(coeffs[:, 2, 1], to_fourier(x[:, 2, 1]))
    assert torch.allclose(torch.einsum("fx,f...->x...", fourier_basis(31), coeffs), x.double(), atol=1e-9)   # invertible


def test_2d_transform_separates_product_waves():
    n = 23
    a = torch.arange(n, dtype=torch.float64)[:, None]
    b = torch.arange(n, dtype=torch.float64)[None, :]
    w = 2 * math.pi / n
    grid = torch.cos(3 * w * a) * torch.cos(3 * w * b) - torch.sin(3 * w * a) * torch.sin(3 * w * b)   # cos(3w(a+b))
    coeffs = fourier_2d(grid) ** 2
    freq = row_frequencies(n)
    block = coeffs[freq == 3][:, freq == 3].sum()
    assert block / coeffs.sum() > 1 - 1e-10                              # everything is at (frequency 3, frequency 3)


def test_discrete_log_turns_multiplication_into_addition():
    for p in (7, 31, 67):
        g = primitive_root(p)
        tokens = discrete_log_tokens(p)
        assert sorted(tokens.tolist()) == list(range(1, p))              # every non-zero residue exactly once
        assert tokens[0] == 1 and tokens[1] == g
        i, j = 5, p - 3
        assert (tokens[i] * tokens[j]) % p == tokens[(i + j) % (p - 1)]
    assert primitive_root(7) == 3 and primitive_root(67) == 2
