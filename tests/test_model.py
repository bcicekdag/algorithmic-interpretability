import math

import pytest
import torch

from a5frontier.checkpoint import restack, unstack
from a5frontier.model import StackedTransformer
from a5frontier.model_ref import Transformer

SIZES = {"A5": 60, "S3": 6}
EXPECTED_PARAMS = {
    ("A5", 1): 90_624, ("A5", 2): 173_376, ("A5", 3): 256_128,
    ("S3", 1): 83_712, ("S3", 2): 166_464, ("S3", 3): 249_216,
}


def make(group, depth, M=3, seeds=None):
    n = SIZES[group]
    model = StackedTransformer(M, vocab=n + 1, n_out=n, n_layers=depth)
    return model.init_weights(seeds or [1000 + i for i in range(M)])


@pytest.mark.parametrize("group,depth", list(EXPECTED_PARAMS))
def test_parameter_counts(group, depth):
    model = make(group, depth, M=2)
    assert model.n_params_per_member() == EXPECTED_PARAMS[(group, depth)]
    assert sum(p.numel() for p in model.parameters()) == 2 * EXPECTED_PARAMS[(group, depth)]
    n = SIZES[group]
    ref = Transformer(vocab=n + 1, n_out=n, d=64, n_layers=depth, H=4, d_mlp=512, pos="rope", max_T=512)
    assert sum(p.numel() for p in ref.parameters()) == EXPECTED_PARAMS[(group, depth)]
    per_layer = 82_752
    outside = {"A5": 7_872, "S3": 960}[group]
    assert EXPECTED_PARAMS[(group, depth)] == depth * per_layer + outside


@pytest.mark.parametrize("group,depth", [("A5", 1), ("A5", 3), ("S3", 2)])
def test_stacked_matches_unstacked(group, depth):
    torch.manual_seed(0)
    M, B, T = 3, 4, 33
    model = make(group, depth, M=M)
    # Perturb biases and LayerNorm params so the check covers them too.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.split(".")[-1].startswith("W") and name != "tok_emb":
                p.add_(0.1 * torch.randn_like(p))
    n = SIZES[group]
    tokens = torch.randint(0, n + 1, (M, B, T))
    logits = model(tokens)
    assert logits.shape == (M, B, T, n)
    for m in range(M):
        ref = unstack(model, m)
        torch.testing.assert_close(logits[m], ref(tokens[m]), atol=1e-5, rtol=0)


def test_unstack_matches_reference_layout():
    model = make("A5", 2, M=2)
    ref = unstack(model, 1)
    sd = ref.state_dict()
    assert set(sd) == set(Transformer(61, 60, n_layers=2).state_dict())
    assert torch.equal(sd["blocks.1.qkv.weight"], model.layers[1].W_qkv[1].T)
    assert torch.equal(sd["blocks.0.fc2.bias"], model.layers[0].b_out[1])
    assert torch.equal(sd["unemb.weight"], model.W_U[1].T)
    assert torch.equal(sd["emb.weight"], model.tok_emb[1])


def test_causality():
    torch.manual_seed(1)
    model = make("S3", 2, M=2)
    tokens = torch.randint(0, 7, (2, 3, 40))
    base = model(tokens)
    for t in (1, 10, 39):
        changed = tokens.clone()
        changed[:, :, t] = (changed[:, :, t] + 1) % 7
        out = model(changed)
        torch.testing.assert_close(out[:, :, :t], base[:, :, :t], atol=0, rtol=0)
        assert not torch.allclose(out[:, :, t:], base[:, :, t:])


def test_reference_attention_hook_and_causality():
    torch.manual_seed(2)
    ref = Transformer(61, 60, n_layers=2).init_weights(seed=3)
    tokens = torch.randint(0, 61, (2, 20))
    logits, cache = ref.run_with_cache(tokens)
    pat = cache["blocks.0.attn_pat"]
    assert pat.shape == (2, 4, 20, 20)
    torch.testing.assert_close(pat.sum(-1), torch.ones(2, 4, 20))
    assert float(pat.triu(1).abs().max()) == 0.0
    torch.testing.assert_close(logits, ref(tokens))


def test_init_rule_matches_reference():
    depth, seeds = 3, [21600, 21601, 23200]
    model = make("A5", depth, M=3, seeds=seeds)
    s = 1 / math.sqrt(2 * depth)
    for m, seed in enumerate(seeds):
        ref = Transformer(61, 60, d=64, n_layers=depth, H=4, d_mlp=512).init_weights(seed=seed)
        un = unstack(model, m).state_dict()
        for k, v in ref.state_dict().items():
            assert torch.equal(un[k], v), k  # same draws, same order: exact
    # The rule itself: per-parameter mean and std.
    ref = Transformer(61, 60, d=64, n_layers=depth).init_weights(seed=7)
    for k, v in ref.state_dict().items():
        if k.endswith(".bias"):
            assert float(v.abs().max()) == 0.0, k
        elif ".ln" in k or k.startswith("lnf"):
            assert bool((v == 1).all()), k
        else:
            std = 0.02 * (s if (".o." in k or ".fc2." in k) else 1.0)
            assert abs(float(v.mean())) < 0.1 * std, k
            assert abs(float(v.std()) / std - 1) < 0.05, k
    # Different members get different weights.
    assert not torch.equal(model.layers[0].W_in[0], model.layers[0].W_in[1])


def test_restack_round_trip():
    model = make("S3", 2, M=4)
    again = restack([unstack(model, m) for m in range(4)])
    sd, sd2 = model.state_dict(), again.state_dict()
    assert set(sd) == set(sd2)
    assert all(torch.equal(sd[k], sd2[k]) for k in sd)


def test_rope_rotates_interleaved_pairs():
    from a5frontier.rope import RoPE
    rope = RoPE(16, base=10000.0, max_T=512)
    x = torch.zeros(1, 3, 16)
    x[..., 0] = 1.0  # pair j = 0 has frequency 1
    out = rope(x)
    torch.testing.assert_close(out[0, 2, :2], torch.tensor([math.cos(2.0), math.sin(2.0)]))
    assert float(out[..., 2:].abs().max()) == 0.0
    # Norm-preserving, relative: <R_a q, R_b k> depends on a - b only.
    q, k = torch.randn(16), torch.randn(16)
    def dot(a, b):
        Q = rope(q.expand(512, 16))[a]
        K = rope(k.expand(512, 16))[b]
        return float(Q @ K)
    assert abs(dot(5, 2) - dot(300, 297)) < 1e-4
    assert rope.cos.shape == (512, 8)
