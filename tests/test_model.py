import pytest
import torch

from grokking.model import ModelConfig, Transformer
from grokking.tasks import TaskConfig, make_dataset

CFG = ModelConfig(p=11, d_model=32, n_heads=4, d_mlp=64)


def test_forward_shapes_and_determinism():
    data = make_dataset(TaskConfig(p=11))
    a, b = Transformer(CFG), Transformer(CFG)
    logits = a(data.inputs)
    assert logits.shape == (121, 11)
    assert torch.equal(logits, b(data.inputs))                      # same seed, same weights
    assert not torch.equal(logits, Transformer(ModelConfig(p=11, d_model=32, n_heads=4, d_mlp=64, seed=1))(data.inputs))
    assert a.num_params() == sum(p.numel() for p in a.parameters())
    assert a.weight_norm() == pytest.approx(sum(float((p.detach() ** 2).sum()) for p in a.parameters()))


def test_every_hook_point_reports_the_documented_shape():
    model = Transformer(CFG)
    tokens = make_dataset(TaskConfig(p=11)).inputs[:5]
    _, cache = model.run_with_cache(tokens)
    shapes = {name: tuple(act.shape) for name, act in cache.items()}
    assert shapes == {
        "hook_resid_pre": (5, 3, 32), "hook_attn_pattern": (5, 4, 3), "hook_head_out": (5, 4, 32),
        "hook_resid_mid": (5, 32), "hook_mlp_pre": (5, 64), "hook_mlp_post": (5, 64), "hook_mlp_out": (5, 32),
        "hook_resid_post": (5, 32), "hook_logits": (5, 11),
    }
    assert torch.allclose(cache["hook_attn_pattern"].sum(-1), torch.ones(5, 4), atol=1e-6)
    assert (cache["hook_mlp_post"] >= 0).all()


def test_cached_activations_recompose_into_the_output():
    """The residual stream is a sum of named parts; check the arithmetic the analysis relies on."""
    model = Transformer(CFG)
    tokens = make_dataset(TaskConfig(p=11)).inputs[:9]
    logits, c = model.run_with_cache(tokens)
    mid = c["hook_resid_pre"][:, -1] + c["hook_head_out"].sum(1)
    assert torch.allclose(mid, c["hook_resid_mid"], atol=1e-5)
    assert torch.allclose(c["hook_resid_mid"] + c["hook_mlp_out"], c["hook_resid_post"], atol=1e-5)
    assert torch.allclose(c["hook_resid_post"] @ model.W_U.T, logits, atol=1e-5)
    assert torch.allclose(torch.relu(c["hook_mlp_pre"]), c["hook_mlp_post"])


def test_hooks_can_edit_activations_and_are_always_removed():
    model = Transformer(CFG)
    tokens = make_dataset(TaskConfig(p=11)).inputs[:4]
    clean = model(tokens)

    zeroed = model.run_with_hooks(tokens, hooks=[("hook_mlp_out", lambda act, name: torch.zeros_like(act))])
    _, c = model.run_with_cache(tokens)
    assert torch.allclose(zeroed, c["hook_resid_mid"] @ model.W_U.T, atol=1e-5)   # exactly "the model without its MLP"

    seen = []
    model.run_with_hooks(tokens, hooks=[("hook_logits", lambda act, name: seen.append(name))])  # returns None: read-only
    assert seen == ["hook_logits"]
    assert torch.equal(model(tokens), clean)                                      # nothing left attached

    with pytest.raises(RuntimeError):
        model.run_with_hooks(tokens, hooks=[("hook_resid_mid", lambda act, name: (_ for _ in ()).throw(RuntimeError("boom")))])
    assert torch.equal(model(tokens), clean)                                      # removed even after an exception
    with pytest.raises(KeyError):
        model.run_with_hooks(tokens, hooks=[("hook_nope", lambda act, name: act)])
    _, partial = model.run_with_cache(tokens, names=["hook_logits"])
    assert list(partial) == ["hook_logits"]


def test_only_positions_attended_to_can_influence_the_output():
    model = Transformer(CFG)
    tokens = torch.tensor([[3, 5, 11]])
    only_last = lambda act, name: torch.tensor([[[0.0, 0.0, 1.0]] * 4])  # noqa: E731  attend to "=" only
    x = model.run_with_hooks(tokens, hooks=[("hook_attn_pattern", only_last)])
    y = model.run_with_hooks(torch.tensor([[7, 2, 11]]), hooks=[("hook_attn_pattern", only_last)])
    assert torch.allclose(x, y, atol=1e-6)        # a and b are invisible when attention ignores them
    assert not torch.allclose(model(tokens), model(torch.tensor([[7, 2, 11]])), atol=1e-3)


def test_config_validation():
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)
    assert ModelConfig().d_head == 32 and ModelConfig().to_dict()["d_mlp"] == 512
