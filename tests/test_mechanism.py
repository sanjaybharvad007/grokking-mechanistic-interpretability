"""Spectrum, neuron and logit analyses: first on synthetic inputs with known answers, then on a trained model."""
import math

import pytest
import torch

from grokking.logits import centre, clock_attribution, clock_direction, project_onto_clock
from grokking.model import ModelConfig, Transformer
from grokking.neurons import neuron_frequency_shares, neuron_summary
from grokking.spectrum import embedding_spectrum, gini, key_frequencies, spectrum_summary
from grokking.views import activation_grid, logit_grid, view_for

N = 31
ADD = view_for("add", N)


def waves(k: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.arange(N, dtype=torch.float64) * 2 * math.pi * k / N
    return torch.cos(x), torch.sin(x)


# ---------------------------------------------------------------------------- views
def test_views_describe_each_operation_as_cyclic_addition():
    p = 31
    for op, fn in (("add", lambda a, b: (a + b) % p), ("sub", lambda a, b: (a - b) % p), ("mul", lambda a, b: (a * b) % p)):
        view = view_for(op, p)
        target = view.target_index()
        for i, j in ((0, 0), (3, 7), (view.n - 1, view.n - 2)):
            a, b = int(view.tokens[i]), int(view.tokens[j])
            assert int(view.tokens[target[i, j]]) == fn(a, b), op
    assert view_for("mul", p).n == p - 1 and view_for("mul", p, "additive").n == p
    inputs = view_for("mul", p).inputs(eq_token=p)
    assert inputs.shape == ((p - 1) ** 2, 3) and (inputs[:, 2] == p).all() and (inputs[:, :2] > 0).all()


# ---------------------------------------------------------------------------- spectrum
def test_spectrum_finds_planted_frequencies():
    d = 16
    W_E = torch.zeros(N + 1, d, dtype=torch.float64)
    for col, k in enumerate((3, 3, 11, 11, 14)):                         # frequencies 3 and 11 twice, 14 once
        W_E[:N, col] = waves(k)[col % 2] * (2.0 if k != 14 else 1.0)
    W_E[:N] += 0.01 * torch.randn(N, d, dtype=torch.float64)
    summary = spectrum_summary(W_E, ADD)
    assert set(summary["key_frequencies"]) == {3, 11, 14}
    assert summary["key_frequencies"][-1] == 14                          # weakest last
    assert summary["key_share"] > 0.99 and summary["top5_share"] > 0.99
    assert abs(sum(summary["spectrum"]) - 1) < 1e-5 and len(summary["spectrum"]) == N // 2 + 1


def test_random_embeddings_have_a_flat_spectrum():
    W_E = torch.randn(N + 1, 512)
    spectrum = embedding_spectrum(W_E, ADD)
    assert key_frequencies(spectrum, min_share=0.2) == []
    assert gini(spectrum[1:]) < 0.1
    summary = spectrum_summary(W_E, ADD)
    assert summary["top5_share"] < 1.3 * summary["uniform_top5_share"]


def test_gini_extremes():
    assert gini(torch.ones(10)) == pytest.approx(0.0, abs=1e-9)
    assert gini(torch.tensor([0.0] * 9 + [1.0])) == pytest.approx(0.9)
    assert gini(torch.zeros(4)) == 0.0


# ---------------------------------------------------------------------------- neurons
def test_neuron_shares_identify_single_frequency_neurons():
    ca, sa = waves(5)
    one = torch.relu(ca[:, None] * ca[None, :] - sa[:, None] * sa[None, :])       # ReLU(cos(5w(a+b))): one frequency plus harmonics
    pure = ca[:, None] * ca[None, :] + 0.5 * sa[:, None] + 2.0                    # only frequency 5 terms and a constant
    mixed = waves(2)[0][:, None] * waves(9)[0][None, :]                           # frequency 2 in a, 9 in b
    noise = torch.randn(N, N, dtype=torch.float64)
    grid = torch.stack([pure, one, mixed, noise, torch.zeros(N, N, dtype=torch.float64)], dim=-1)
    shares = neuron_frequency_shares(grid)
    assert shares.shape == (5, N // 2)
    assert shares[0, 4] == pytest.approx(1.0) and shares[0].argmax() == 4
    assert shares[1].argmax() == 4 and shares[1, 4] > 0.6                         # harmonics take some of the variance
    assert shares[2].max() < 1e-9                                                 # a mixed term belongs to no single frequency
    assert shares[3].max() < 0.3

    summary = neuron_summary(grid, key_frequencies=[5])
    assert summary["alive"] == 4 and summary["neurons"] == 5                      # the all-zero neuron is dead
    assert summary["best_frequency"][0] == 5
    assert summary["clean_fraction"] == pytest.approx(0.25)                       # only the pure neuron passes 0.85
    assert summary["clean_in_key_fraction"] == 1.0 and summary["neurons_per_frequency"] == {"5": 1}


# ---------------------------------------------------------------------------- logits
def test_clock_directions_are_orthonormal_and_peak_at_the_answer():
    u3, u7 = clock_direction(ADD, 3), clock_direction(ADD, 7)
    assert u3.norm() == pytest.approx(1.0) and abs(float((u3 * u7).sum())) < 1e-10
    target = ADD.target_index()
    assert torch.equal(u3.argmax(dim=-1), target)                                 # largest exactly at c = a + b
    sub = view_for("sub", N)
    assert torch.equal(clock_direction(sub, 3).argmax(dim=-1), sub.target_index())


def test_attribution_recovers_planted_clock_terms():
    logits = 4.0 * clock_direction(ADD, 2) + 3.0 * clock_direction(ADD, 9) + 100.0   # +100: a per-table constant
    logits = logits + torch.randn(N, N, 1, dtype=torch.float64)                       # per-input offsets do not matter
    result = clock_attribution(logits, ADD, [2, 9, 12])
    assert result["coefficients"]["2"] == pytest.approx(4.0) and result["coefficients"]["9"] == pytest.approx(3.0)
    assert result["explained"]["2"] == pytest.approx(16 / 25) and result["explained"]["12"] < 1e-12
    assert result["total_explained"] == pytest.approx(1.0)
    projected = project_onto_clock(logits, ADD, [2])
    assert torch.allclose(projected, 4.0 * clock_direction(ADD, 2), atol=1e-9)
    assert torch.allclose(centre(logits).mean(-1), torch.zeros(N, N, dtype=torch.float64), atol=1e-9)


# ---------------------------------------------------------------------------- on a trained model
def test_grids_are_in_group_order():
    model = Transformer(ModelConfig(p=11, d_model=32, n_heads=2, d_mlp=64))
    view = view_for("mul", 11)
    grid = activation_grid(model, view, "hook_mlp_post")
    logits = logit_grid(model, view)
    assert grid.shape == (10, 10, 64) and logits.shape == (10, 10, 10)
    i, j = 3, 8
    tokens = torch.tensor([[int(view.tokens[i]), int(view.tokens[j]), 11]])
    _, cache = model.run_with_cache(tokens)
    assert torch.allclose(grid[i, j], cache["hook_mlp_post"][0])
    assert torch.allclose(logits[i, j], model(tokens)[0, view.tokens])


def test_a_grokked_model_shows_the_clock_mechanism(grokked_run):
    """The headline claims, checked on a small model trained in the test session."""
    model = grokked_run.model()
    p = model.cfg.p
    view = view_for("add", p)
    trained = spectrum_summary(model.W_E.detach(), view)
    initial = spectrum_summary(grokked_run.model(0).W_E.detach(), view)

    keys = trained["key_frequencies"]
    assert 1 <= len(keys) <= 8
    assert trained["gini"] > initial["gini"] + 0.3                                # sparse now, flat at initialisation
    assert trained["key_share"] > 0.6                                            # most of the norm (a random matrix: about 0.25)

    neurons = neuron_summary(activation_grid(model, view, "hook_mlp_post"), keys)
    assert neurons["clean_fraction"] > 0.4 and neurons["clean_in_key_fraction"] > 0.9

    logits = logit_grid(model, view)
    assert (logits.argmax(-1) == view.target_index()).float().mean() > 0.98        # correct on (almost) every pair
    attribution = clock_attribution(logits, view, keys)
    assert attribution["total_explained"] > 0.8
    others = [k for k in range(1, p // 2 + 1) if k not in keys]
    assert clock_attribution(logits, view, others)["total_explained"] < 0.1       # the rest explain almost nothing
