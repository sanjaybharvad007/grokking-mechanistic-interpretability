"""Closed-form algorithm, progress measures and interventions."""
import pytest
import torch

from grokking.algorithm import clock_logits, fidelity, grid_loss
from grokking.interventions import (activation_patch, evaluate, frequency_ablations, head_ablations, keep_only_frequencies,
                                    mean_ablation_hook, patched_parameter, remove_frequencies)
from grokking.model import ModelConfig, Transformer
from grokking.progress import phases, progress_measures, view_train_mask
from grokking.spectrum import embedding_spectrum, spectrum_summary
from grokking.views import logit_grid, view_for


@pytest.fixture(scope="module")
def subject(grokked_run):
    model = grokked_run.model()
    view = view_for("add", model.cfg.p)
    keys = spectrum_summary(model.W_E.detach(), view)["key_frequencies"]
    return grokked_run, model, view, keys


# ---------------------------------------------------------------------------- closed-form algorithm
def test_clock_formula_always_computes_modular_addition():
    for op in ("add", "sub", "mul"):
        view = view_for(op, 31)
        logits = clock_logits(view, {"3": 2.0, "7": 0.5, "12": 1.0})        # any positive amplitudes
        loss, acc = grid_loss(logits, view)
        assert acc == 1.0, op
        sharper = grid_loss(clock_logits(view, {"3": 2000.0, "7": 500.0, "12": 1000.0}), view)[0]
        assert sharper < loss                                                # larger amplitudes, more confident


def test_formula_reproduces_the_trained_network(subject):
    run, model, view, keys = subject
    mask = view_train_mask(run, view)
    result = fidelity(logit_grid(model, view), view, keys, ~mask)
    assert result["variance_explained"] > 0.8
    assert result["agreement"] > 0.98 and result["formula_test_acc"] == 1.0
    assert result["residual_rms"] < 0.5 * result["logit_rms"]
    assert set(result["amplitudes"]) == {str(k) for k in keys} and all(a > 0 for a in result["amplitudes"].values())

    wrong = [k for k in range(1, 16) if k not in keys][: len(keys)]
    assert fidelity(logit_grid(model, view), view, wrong, ~mask)["variance_explained"] < 0.05


# ---------------------------------------------------------------------------- progress measures
def test_progress_measures_tell_the_grokking_story(subject):
    run, model, view, keys = subject
    measures = progress_measures(run, view, keys)
    assert [m["epoch"] for m in measures] == run.snapshot_epochs()
    first, last = measures[0], measures[-1]
    assert last["key_share"] > first["key_share"] + 0.3 and last["gini"] > first["gini"]
    assert last["restricted_loss"] < 0.2 * first["restricted_loss"]          # the circuit alone now solves the task
    assert last["excluded_loss"] > 10 * last["train_loss"]                   # ...and the model depends on it
    assert last["clock_explained"] > 0.8 > first["clock_explained"]
    # measures computed on the grid agree with the trainer's own bookkeeping
    assert last["test_acc"] == pytest.approx(run.summary["final_test_acc"])
    assert last["train_loss"] == pytest.approx(run.summary["final_train_loss"], rel=1e-3)
    assert last["weight_norm"] == pytest.approx(run.summary["final_weight_norm"], rel=1e-5)

    summary = phases(measures, run.summary["memorise_epoch"], run.summary["grok_epoch"])
    assert set(summary) >= {"start", "memorised", "generalised", "end"}
    assert summary["generalised"]["epoch"] >= summary["memorised"]["epoch"]


def test_train_mask_follows_the_view(subject):
    run, _, view, _ = subject
    mask = view_train_mask(run, view)
    assert mask.shape == (31, 31) and int(mask.sum()) == len(run.dataset().train_idx)
    mul = view_for("mul", 31)
    mul_mask = view_train_mask(run, mul)
    a, b = int(mul.tokens[4]), int(mul.tokens[9])
    assert mul_mask.shape == (30, 30) and bool(mul_mask[4, 9]) == bool(run.dataset().train_mask()[a, b])


# ---------------------------------------------------------------------------- interventions
def test_removing_and_keeping_frequencies_edits_only_those_frequencies():
    view = view_for("add", 31)
    W_E = torch.randn(32, 20)
    before = embedding_spectrum(W_E, view)
    removed = remove_frequencies(W_E, view, [3, 8])
    after = embedding_spectrum(removed, view) * (removed[:31].double() ** 2).sum() / (W_E[:31].double() ** 2).sum()
    assert after[3] < 1e-12 and after[8] < 1e-12
    untouched = [k for k in range(16) if k not in (3, 8)]
    assert torch.allclose(after[untouched], before[untouched], atol=1e-9)
    assert torch.equal(removed[31], W_E[31])                                 # the "=" row is not part of the view
    assert torch.allclose(remove_frequencies(removed, view, [3, 8]), removed, atol=1e-5)   # idempotent

    kept = keep_only_frequencies(W_E, view, [3, 8])
    spectrum = embedding_spectrum(kept, view)
    assert float(spectrum[[0, 3, 8]].sum()) == pytest.approx(1.0)            # only the mean and the two frequencies remain
    assert torch.allclose(kept[:31] + remove_frequencies(W_E, view, [3, 8])[:31],
                          W_E[:31] + W_E[:31].mean(0), atol=1e-5)            # the two edits partition the embedding

    mul = view_for("mul", 31)
    assert torch.equal(remove_frequencies(W_E, mul, [2])[0], W_E[0])          # token 0 is outside the multiplicative group


def test_patched_parameter_is_restored_even_on_error():
    model = Transformer(ModelConfig(p=11, d_model=32, n_heads=2, d_mlp=64))
    original = model.W_E.detach().clone()
    with patched_parameter(model, "W_E", torch.zeros_like(original)):
        assert float(model.W_E.detach().abs().sum()) == 0
    assert torch.equal(model.W_E, original)
    with pytest.raises(RuntimeError):
        with patched_parameter(model, "W_E", torch.zeros_like(original)):
            raise RuntimeError("boom")
    assert torch.equal(model.W_E, original)


def test_key_frequencies_are_necessary_and_sufficient(subject):
    run, model, view, keys = subject
    mask = ~view_train_mask(run, view)
    result = frequency_ablations(model, view, keys, mask, n_random=10)
    assert result["baseline"]["acc"] > 0.95
    assert result["remove_all_key"]["acc"] < 0.2                             # necessary
    assert result["keep_only_key"]["acc"] > 0.9                              # sufficient
    assert result["remove_all_non_key"] == result["keep_only_key"]
    control = result["remove_random_non_key"]
    assert control["n_frequencies"] == len(keys) and control["trials"] == 10
    assert control["acc_min"] > 0.9                                          # removing other frequencies does nothing
    for k in keys:
        assert result["remove_each_key"][str(k)]["loss"] > 10 * result["baseline"]["loss"]
    assert torch.equal(model.W_E, run.model().W_E)                           # the model is left untouched


def test_head_ablation_and_attention_statistics(subject):
    run, model, view, _ = subject
    result = head_ablations(model, view)
    assert set(result["heads"]) == {"0", "1"}
    for head in result["heads"].values():
        total = head["attention_to_a"] + head["attention_to_b"] + head["attention_to_eq"]
        assert total == pytest.approx(1.0, abs=1e-5)
        assert head["loss"] >= result["baseline"]["loss"]
    assert result["all_heads"]["acc"] < 0.2                                  # without attention the inputs are invisible
    assert evaluate(model, view) == result["baseline"]

    grid_mean = torch.zeros(2, 4)
    hook = mean_ablation_hook(grid_mean, index=1)
    act = torch.ones(3, 2, 4)
    out = hook(act, "x")
    assert out[:, 0].eq(1).all() and out[:, 1].eq(0).all() and act.eq(1).all()   # edits a copy


def test_activation_patching_moves_exactly_the_patched_information(subject):
    _, model, view, _ = subject
    p = model.cfg.p
    clean = torch.tensor([[3, 5, p], [10, 2, p]])
    corrupt = torch.tensor([[7, 5, p], [1, 20, p]])
    # patching the final residual stream transplants the whole computation
    assert torch.allclose(activation_patch(model, clean, corrupt, "hook_resid_post"), model(clean), atol=1e-5)
    # patching both heads' outputs transplants everything the model knows about a and b
    patched = activation_patch(model, clean, corrupt, "hook_head_out")
    assert torch.equal(patched.argmax(-1), model(clean).argmax(-1))
    # patching one head only changes the output relative to both runs
    one = activation_patch(model, clean, corrupt, "hook_head_out", index=0)
    assert not torch.allclose(one, model(corrupt), atol=1e-3) and not torch.allclose(one, model(clean), atol=1e-3)
    assert torch.allclose(activation_patch(model, clean, clean, "hook_mlp_post"), model(clean), atol=1e-5)
