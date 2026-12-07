"""A one-layer transformer, written out explicitly.

Small enough to reverse-engineer completely: one attention layer, one MLP, no
layer normalisation, and the prediction is read at the final ("=") position.
Because only that position is read, attention is computed for that query
position alone.

Shapes: B = batch, H = heads, d = d_model, dh = d_model / H, m = d_mlp.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from grokking.hooks import HookedModule, HookPoint

N_CTX = 3  # [a, b, =]


@dataclass(frozen=True)
class ModelConfig:
    p: int = 67
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    seed: int = 0

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


class Transformer(HookedModule):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(cfg.seed)
        d, h, dh, m, p = cfg.d_model, cfg.n_heads, cfg.d_head, cfg.d_mlp, cfg.p

        def init(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.randn(*shape, generator=g) / math.sqrt(d))

        self.W_E = init(p + 1, d)      # token embedding; row p is "="
        self.W_pos = init(N_CTX, d)
        self.W_Q = init(h, dh, d)
        self.W_K = init(h, dh, d)
        self.W_V = init(h, dh, d)
        self.W_O = init(h, d, dh)
        self.W_in = init(m, d)
        self.b_in = nn.Parameter(torch.zeros(m))
        self.W_out = init(d, m)
        self.b_out = nn.Parameter(torch.zeros(d))
        self.W_U = init(p, d)          # unembedding: one row per possible answer

        self.hook_resid_pre = HookPoint()     # [B, 3, d]  token + position embeddings
        self.hook_attn_pattern = HookPoint()  # [B, H, 3]  attention from "=" to each position
        self.hook_head_out = HookPoint()      # [B, H, d]  each head's write to the residual stream
        self.hook_resid_mid = HookPoint()     # [B, d]     residual at "=" after attention
        self.hook_mlp_pre = HookPoint()       # [B, m]
        self.hook_mlp_post = HookPoint()      # [B, m]     neuron activations
        self.hook_mlp_out = HookPoint()       # [B, d]
        self.hook_resid_post = HookPoint()    # [B, d]
        self.hook_logits = HookPoint()        # [B, p]
        self.setup_hooks()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """``tokens [B, 3]`` -> logits ``[B, p]`` for the answer."""
        resid = self.hook_resid_pre(self.W_E[tokens] + self.W_pos)
        query = torch.einsum("hkd,bd->bhk", self.W_Q, resid[:, -1])
        keys = torch.einsum("hkd,bpd->bhpk", self.W_K, resid)
        values = torch.einsum("hkd,bpd->bhpk", self.W_V, resid)
        scores = torch.einsum("bhk,bhpk->bhp", query, keys) / math.sqrt(self.cfg.d_head)
        pattern = self.hook_attn_pattern(scores.softmax(dim=-1))
        z = torch.einsum("bhp,bhpk->bhk", pattern, values)
        head_out = self.hook_head_out(torch.einsum("hdk,bhk->bhd", self.W_O, z))
        mid = self.hook_resid_mid(resid[:, -1] + head_out.sum(dim=1))
        pre = self.hook_mlp_pre(mid @ self.W_in.T + self.b_in)
        post = self.hook_mlp_post(torch.relu(pre))
        mlp_out = self.hook_mlp_out(post @ self.W_out.T + self.b_out)
        final = self.hook_resid_post(mid + mlp_out)
        return self.hook_logits(final @ self.W_U.T)

    def weight_norm(self) -> float:
        """Sum of squared parameters: what weight decay pushes down."""
        return float(sum((p.detach() ** 2).sum() for p in self.parameters()))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
