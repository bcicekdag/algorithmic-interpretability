"""Reference single-model Transformer with hook points.

Every member of a `StackedTransformer` computes exactly what this class computes;
`checkpoint.unstack(model, m)` returns member m as an instance of it. Attention is
computed with an explicit softmax so the `attn_pat` hook sees the probabilities.

Hook points are identity modules, so they never appear in the state dict. Use
`run_with_cache` or register a forward hook on e.g. `model.blocks[0].attn_pat`.

State-dict keys: emb.weight, blocks.{l}.{ln1,qkv,o,ln2,fc1,fc2}.*, lnf.*, unemb.weight.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .rope import RoPE


class HookPoint(nn.Module):
    """Identity; a place to attach forward hooks."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


BLOCK_HOOKS = (
    "resid_pre", "q", "k", "v", "attn_scores", "attn_pat", "z", "attn_out",
    "resid_mid", "mlp_pre", "mlp_post", "mlp_out", "resid_post",
)


class Block(nn.Module):
    def __init__(self, d: int, H: int, d_mlp: int, rope: RoPE | None):
        super().__init__()
        if d % H:
            raise ValueError("d must be divisible by H")
        self.d, self.H, self.hd = d, H, d // H
        self.rope = [rope]  # in a list so it is not registered once per block
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)  # columns: Q | K | V, head h at 16h..16h+15
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d)
        for name in BLOCK_HOOKS:
            setattr(self, name, HookPoint())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        H, hd = self.H, self.hd
        x = self.resid_pre(x)
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in (q, k, v))  # (B, H, T, hd)
        rope = self.rope[0]
        if rope is not None:
            q, k = rope(q), rope(k)
        q, k, v = self.q(q), self.k(k), self.v(v)
        scores = q @ k.transpose(-1, -2) / math.sqrt(hd)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        scores = self.attn_scores(scores.masked_fill(~causal, float("-inf")))
        pat = self.attn_pat(scores.softmax(dim=-1))  # (B, H, T_query, T_key)
        z = self.z(pat @ v)  # (B, H, T, hd)
        attn_out = self.attn_out(self.o(z.transpose(1, 2).reshape(B, T, d)))
        x = self.resid_mid(x + attn_out)
        pre = self.mlp_pre(self.fc1(self.ln2(x)))
        post = self.mlp_post(F.relu(pre))
        mlp_out = self.mlp_out(self.fc2(post))
        return self.resid_post(x + mlp_out)


class Transformer(nn.Module):
    """Decoder-only pre-LayerNorm transformer with a final LayerNorm and untied embeddings."""

    def __init__(self, vocab: int, n_out: int, d: int = 64, n_layers: int = 2, H: int = 4,
                 d_mlp: int = 512, pos: str = "rope", max_T: int = 512,
                 rope_base: float = 10000.0):
        super().__init__()
        if pos not in ("rope", "none"):
            raise ValueError(f"unsupported position encoding {pos!r}")
        self.vocab, self.n_out, self.d, self.n_layers, self.H = vocab, n_out, d, n_layers, H
        self.d_mlp, self.pos, self.max_T = d_mlp, pos, max_T
        self.rope = RoPE(d // H, base=rope_base, max_T=max_T) if pos == "rope" else None
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, H, d_mlp, self.rope) for _ in range(n_layers))
        self.lnf = nn.LayerNorm(d)
        self.unemb = nn.Linear(d, n_out, bias=False)
        self.embed = HookPoint()
        self.resid_final = HookPoint()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (B, T) -> logits (B, T, n_out)."""
        x = self.embed(self.emb(tokens))
        for block in self.blocks:
            x = block(x)
        return self.unemb(self.resid_final(self.lnf(x)))

    def init_weights(self, seed: int | None = None, std: float = 0.02) -> "Transformer":
        """Weights ~ N(0, std), with o and fc2 (W_o, W_out) further scaled by
        1/sqrt(2 * n_layers); biases 0; LayerNorm weights 1, biases 0.

        Draws happen in `init_order(n_layers)` from one generator seeded with `seed`, so
        `Transformer.init_weights(seed)` reproduces a stacked member initialized with
        the same seed exactly.
        """
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        params = dict(self.named_parameters())
        with torch.no_grad():
            for name, p in params.items():
                if name.endswith(".bias"):
                    p.zero_()
                elif ".ln" in name or name.startswith("lnf"):
                    p.fill_(1.0)
            for name, scale in init_order(self.n_layers):
                w = torch.empty(params[name].shape).normal_(0.0, std, generator=gen)
                params[name].copy_(w * scale)
        return self

    def hook_points(self) -> dict[str, HookPoint]:
        return {n: m for n, m in self.named_modules() if isinstance(m, HookPoint)}

    @torch.no_grad()
    def run_with_cache(self, tokens: torch.Tensor, names: list[str] | None = None
                       ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass returning (logits, {hook name: activation})."""
        cache: dict[str, torch.Tensor] = {}
        handles = []
        for name, hp in self.hook_points().items():
            if names is None or name in names:
                handles.append(hp.register_forward_hook(
                    lambda _m, _i, out, name=name: cache.__setitem__(name, out.detach())))
        try:
            logits = self(tokens)
        finally:
            for h in handles:
                h.remove()
        return logits, cache


def init_order(n_layers: int) -> list[tuple[str, float]]:
    """Reference weight matrices in initialization order, with their extra scale."""
    s = 1.0 / math.sqrt(2 * n_layers)
    order = [("emb.weight", 1.0)]
    for l in range(n_layers):
        order += [(f"blocks.{l}.qkv.weight", 1.0), (f"blocks.{l}.o.weight", s),
                  (f"blocks.{l}.fc1.weight", 1.0), (f"blocks.{l}.fc2.weight", s)]
    order.append(("unemb.weight", 1.0))
    return order
