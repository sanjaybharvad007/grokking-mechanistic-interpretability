import math

import pytest
import torch

from grokking.probes import input_targets, probe_sum, ridge_r2, sum_targets, symmetric_targets
from grokking.progress import view_train_mask
from grokking.neurons import key_span_shares, sum_dependence
from grokking.sae import SparseAutoencoder, feature_frequencies, train_sae
from grokking.spectrum import spectrum_summary
from grokking.stats import bootstrap_ci, summarise
from grokking.views import activation_grid, view_for


# ---------------------------------------------------------------------------- probes
def test_probe_targets():
    view = view_for("add", 11)
    t = sum_targets(view, 2)
    assert t.shape == (121, 2)
    a, b = 4, 9
    angle = 2 * math.pi * 2 * (a + b) / 11
    assert t[a * 11 + b].tolist() == pytest.approx([math.cos(angle), math.sin(angle)])
    sub = sum_targets(view_for("sub", 11), 2)
    assert sub[a * 11 + b, 0].item() == pytest.approx(math.cos(2 * math.pi * 2 * (a - b) / 11))
    assert input_targets(view, 3)[a * 11 + b, 0].item() == pytest.approx(math.cos(2 * math.pi * 3 * a / 11))
    w = 2 * math.pi * 3 / 11
    assert symmetric_targets(view, 3)[a * 11 + b].tolist() == pytest.approx(
        [math.cos(w * a) + math.cos(w * b), math.sin(w * a) + math.sin(w * b)])
    assert symmetric_targets(view_for("sub", 11), 3)[a * 11 + b, 1].item() == pytest.approx(math.sin(w * a) - math.sin(w * b))


def test_ridge_finds_linear_structure_and_only_linear_structure():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(600, 5, generator=g)
    train = torch.rand(600, generator=g) < 0.7
    linear = x @ torch.randn(5, 2, generator=g) + 3.0
    assert ridge_r2(x, linear, train) > 0.999
    product = (x[:, 0] * x[:, 1])[:, None]
    assert ridge_r2(x, product, train) < 0.2                                # a product is not linearly readable
    assert ridge_r2(x, torch.randn(600, 1, generator=g), train) < 0.05


def test_the_mlp_is_where_the_sum_appears(grokked_run):
    """Before the MLP the residual stream knows a and b but not a + b; after it, it knows a + b."""
    model = grokked_run.model()
    view = view_for("add", model.cfg.p)
    keys = spectrum_summary(model.W_E.detach(), view)["key_frequencies"]
    result = probe_sum(model, view, keys, view_train_mask(grokked_run, view))
    assert result["hook_resid_mid"]["symmetric_mean"] > 0.9                  # the two inputs' waves, added: linear after attention
    assert 0.3 < result["hook_resid_mid"]["input_a_mean"] < 0.7              # one input alone: only half recoverable,
    #                                                                          because addition does not care which is which
    assert result["hook_resid_mid"]["sum_mean"] < 0.2                        # the wave of the sum: not there yet
    assert result["hook_mlp_post"]["sum_mean"] > 0.8                         # ...computed by the MLP
    assert result["hook_resid_post"]["sum_mean"] > 0.8
    assert set(result["hook_mlp_post"]["sum"]) == {str(k) for k in keys}


# ---------------------------------------------------------------------------- sparse autoencoder
def test_sae_recovers_planted_sparse_directions():
    g = torch.Generator().manual_seed(0)
    directions = torch.linalg.qr(torch.randn(12, 12, generator=g)).Q[:, :6]          # 6 orthonormal directions in 12-d
    codes = torch.rand(2000, 6, generator=g) * (torch.rand(2000, 6, generator=g) < 0.25)
    x = codes @ directions.T
    sae, stats = train_sae(x, d_hidden=12, l1=0.1, steps=1500, lr=3e-3)
    assert stats["variance_explained"] > 0.95
    assert stats["mean_active_features"] < 3                                 # sparse: about 1.5 directions are on per input
    # every planted direction is matched by some decoder column
    similarity = (directions.T @ sae.W_dec.detach()).abs().max(dim=1).values
    assert similarity.min() > 0.9
    assert torch.allclose(sae.W_dec.detach().norm(dim=0), torch.ones(12), atol=1e-5)


def test_sae_shapes_and_normalisation():
    sae = SparseAutoencoder(8, 20)
    x = torch.randn(5, 8)
    x_hat, features = sae(x)
    assert x_hat.shape == (5, 8) and features.shape == (5, 20) and (features >= 0).all()
    sae.W_dec.data *= 3
    sae.normalise_decoder()
    assert torch.allclose(sae.W_dec.norm(dim=0), torch.ones(20), atol=1e-6)


def test_sae_on_a_grokked_model_reports_structure_measures(grokked_run):
    model = grokked_run.model()
    view = view_for("add", model.cfg.p)
    keys = spectrum_summary(model.W_E.detach(), view)["key_frequencies"]
    acts = activation_grid(model, view, "hook_mlp_post").reshape(view.n * view.n, -1)
    sae, stats = train_sae(acts, d_hidden=64, l1=0.05, steps=300)
    result = feature_frequencies(sae, acts, view.n, keys, stats["activation_scale"])
    assert stats["variance_explained"] > 0.5 and result["alive_features"] > 8
    assert stats["mean_active_features"] < 64 and stats["dead_features"] == 64 - result["alive_features"]
    for key in ("clean_fraction", "median_best_share", "median_key_span_share", "median_sum_dependence"):
        assert 0.0 <= result[key] <= 1.0 + 1e-9
    dead = SparseAutoencoder(acts.shape[1], 4)
    dead.b_enc.data.fill_(-1e6)                                              # no feature can ever fire
    assert feature_frequencies(dead, acts, view.n, keys, 1.0)["alive_features"] == 0


def test_structure_measures_on_known_functions():
    n = 23
    a = torch.arange(n, dtype=torch.float64)[:, None].expand(n, n)
    b = torch.arange(n, dtype=torch.float64)[None, :].expand(n, n)
    w = 2 * math.pi / n
    of_sum = torch.cos(3 * w * (a + b)) + 0.3 * torch.cos(5 * w * (a + b))    # depends on a + b only
    of_a = torch.cos(3 * w * a)                                               # ignores b
    mixed = torch.cos(3 * w * a) * torch.cos(5 * w * b)                       # two different key frequencies
    grid = torch.stack([of_sum, of_a, mixed], dim=-1)
    dependence = sum_dependence(grid)
    assert dependence[0] == pytest.approx(1.0) and dependence[1] < 1e-9 and dependence[2] < 1e-9
    span = key_span_shares(grid, [3, 5])
    assert span.tolist() == pytest.approx([1.0, 1.0, 1.0])                    # all three live in the span of {3, 5}
    assert key_span_shares(grid, [3]).tolist() == pytest.approx([1 / 1.09, 1.0, 0.0], abs=1e-6)
    assert sum_dependence(torch.cos(3 * w * (a - b))[..., None], sign_b=-1)[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------- statistics
def test_bootstrap_interval():
    mean, lo, hi = bootstrap_ci([10, 12, 11, 13, 9])
    assert mean == pytest.approx(11.0) and lo < mean < hi and 9 <= lo and hi <= 13
    assert bootstrap_ci([5.0]) == (5.0, 5.0, 5.0)
    assert bootstrap_ci([1, 2, 3, 4], seed=1) == bootstrap_ci([1, 2, 3, 4], seed=1)
    wide = bootstrap_ci([0, 100])
    assert wide[2] - wide[1] > 50                                            # two points: a wide interval
    with pytest.raises(ValueError):
        bootstrap_ci([])
    s = summarise([2, 4, 6])
    assert s["n"] == 3 and s["mean"] == 4 and s["min"] == 2 and s["max"] == 6 and s["std"] == pytest.approx(2.0)
