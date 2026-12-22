"""StackedTransformer: M independent transformers in one module, for training.

Every parameter has a leading member dimension M. Members never share weights or
gradients: linear layers are batched matmuls over m, LayerNorm affine terms are
per member, and attention (which has no weights) merges M into the batch dimension.
Linear weights are stored (M, in, out) for x @ W; see `param_map` for the mapping to
the reference `Transformer` state dict.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model_ref import init_order
from .rope import RoPE

# Parameters that get weight decay; LayerNorm weights and all biases do not.
DECAY_PARAMS = ("tok_emb", "W_qkv", "W_o", "W_in", "W_out", "W_U")


def _linear(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    y = torch.einsum("mbtd,mde->mbte", x, W)
    return y if b is None else y + b[:, None, None, :]


def _layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[-1:]) * w[:, None, None, :] + b[:, None, None, :]


class StackedBlock(nn.Module):
    def __init__(self, M: int, d: int, d_mlp: int):
        super().__init__()
        P = lambda *shape: nn.Parameter(torch.zeros(*shape))  # noqa: E731
        self.ln1_w, self.ln1_b = P(M, d), P(M, d)
        self.W_qkv = P(M, d, 3 * d)
        self.W_o = P(M, d, d)
        self.ln2_w, self.ln2_b = P(M, d), P(M, d)
        self.W_in, self.b_in = P(M, d, d_mlp), P(M, d_mlp)
        self.W_out, self.b_out = P(M, d_mlp, d), P(M, d)

    def forward(self, x: torch.Tensor, rope: RoPE, H: int) -> torch.Tensor:
        M, B, T, d = x.shape
        hd = d // H
        q, k, v = _linear(_layer_norm(x, self.ln1_w, self.ln1_b), self.W_qkv).split(d, dim=-1)

        def heads(t: torch.Tensor) -> torch.Tensor:  # (M, B, T, d) -> (M*B, H, T, hd)
            return t.reshape(M * B, T, H, hd).transpose(1, 2)

        q, k, v = rope(heads(q)), rope(heads(k)), heads(v)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        z = z.transpose(1, 2).reshape(M, B, T, d)
        x = x + _linear(z, self.W_o)
        h = F.relu(_linear(_layer_norm(x, self.ln2_w, self.ln2_b), self.W_in, self.b_in))
        return x + _linear(h, self.W_out, self.b_out)


class StackedTransformer(nn.Module):
    def __init__(self, n_members: int, vocab: int, n_out: int, d_model: int = 64,
                 n_layers: int = 2, n_heads: int = 4, d_mlp: int = 512,
                 rope_base: float = 10000.0, max_T: int = 512):
        super().__init__()
        M, d = n_members, d_model
        self.n_members, self.vocab, self.n_out, self.d_model = M, vocab, n_out, d
        self.n_layers, self.n_heads, self.d_mlp = n_layers, n_heads, d_mlp
        self.rope_base, self.max_T = rope_base, max_T
        self.rope = RoPE(d // n_heads, base=rope_base, max_T=max_T)
        self.tok_emb = nn.Parameter(torch.zeros(M, vocab, d))
        self.layers = nn.ModuleList(StackedBlock(M, d, d_mlp) for _ in range(n_layers))
        self.ln_f_w = nn.Parameter(torch.zeros(M, d))
        self.ln_f_b = nn.Parameter(torch.zeros(M, d))
        self.W_U = nn.Parameter(torch.zeros(M, d, n_out))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (M, B, T) -> logits (M, B, T, n_out)."""
        M = tokens.shape[0]
        m_idx = torch.arange(M, device=tokens.device)[:, None, None]
        x = self.tok_emb[m_idx, tokens]
        for layer in self.layers:
            x = layer(x, self.rope, self.n_heads)
        x = _layer_norm(x, self.ln_f_w, self.ln_f_b)
        return torch.einsum("mbtd,mdc->mbtc", x, self.W_U)

    def ref_kwargs(self) -> dict:
        """Constructor arguments of the equivalent reference `Transformer`."""
        return dict(vocab=self.vocab, n_out=self.n_out, d=self.d_model, n_layers=self.n_layers,
                    H=self.n_heads, d_mlp=self.d_mlp, pos="rope", max_T=self.max_T,
                    rope_base=self.rope_base)

    @torch.no_grad()
    def init_weights(self, init_seeds: list[int], std: float = 0.02) -> "StackedTransformer":
        """Member m follows the reference rule (`Transformer.init_weights`) with seed
        init_seeds[m]: same draws, in the same order and the reference layout, so
        `unstack(model, m)` equals `Transformer(...).init_weights(init_seeds[m])`."""
        if len(init_seeds) != self.n_members:
            raise ValueError("need one init seed per member")
        mapping = {ref: (name, transpose) for name, ref, transpose in param_map(self.n_layers)}
        params = dict(self.named_parameters())
        for name, p in params.items():
            if name.endswith("_w"):  # LayerNorm weights
                p.fill_(1.0)
            elif not name.split(".")[-1] in DECAY_PARAMS:  # biases
                p.zero_()
        for m, seed in enumerate(init_seeds):
            gen = torch.Generator().manual_seed(int(seed))
            for ref_name, scale in init_order(self.n_layers):
                name, transpose = mapping[ref_name]
                p = params[name]
                ref_shape = p.shape[1:][::-1] if transpose else p.shape[1:]
                w = torch.empty(ref_shape).normal_(0.0, std, generator=gen) * scale
                p[m].copy_(w.T if transpose else w)
        return self

    def param_groups(self, weight_decay: float) -> list[dict]:
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            (decay if name.split(".")[-1] in DECAY_PARAMS else no_decay).append(p)
        return [{"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]

    def n_params_per_member(self) -> int:
        return sum(p[0].numel() for p in self.parameters())


def param_map(n_layers: int) -> list[tuple[str, str, bool]]:
    """(stacked parameter name, reference state-dict key, transpose?) for every parameter."""
    out = [("tok_emb", "emb.weight", False)]
    for l in range(n_layers):
        s, r = f"layers.{l}.", f"blocks.{l}."
        out += [
            (s + "ln1_w", r + "ln1.weight", False), (s + "ln1_b", r + "ln1.bias", False),
            (s + "W_qkv", r + "qkv.weight", True),
            (s + "W_o", r + "o.weight", True),
            (s + "ln2_w", r + "ln2.weight", False), (s + "ln2_b", r + "ln2.bias", False),
            (s + "W_in", r + "fc1.weight", True), (s + "b_in", r + "fc1.bias", False),
            (s + "W_out", r + "fc2.weight", True), (s + "b_out", r + "fc2.bias", False),
        ]
    out += [("ln_f_w", "lnf.weight", False), ("ln_f_b", "lnf.bias", False),
            ("W_U", "unemb.weight", True)]
    return out


def build_model(job, device: torch.device | str = "cpu", init: bool = True) -> StackedTransformer:
    """The StackedTransformer for a JobConfig, initialized from its members' init seeds."""
    from .group import get_group

    n = get_group(job.group).n_elements
    mc = job.model
    model = StackedTransformer(
        n_members=job.n_members, vocab=n + 1, n_out=n, d_model=mc.d_model,
        n_layers=job.depth, n_heads=mc.n_heads, d_mlp=mc.d_mlp,
        rope_base=mc.rope_base, max_T=mc.rope_max_T,
    )
    if init:
        model.init_weights([m.init_seed for m in job.members], std=mc.init_std)
    return model.to(device)
