"""Masking and member independence: a bug here silently invalidates every frontier."""

import pytest
import torch
import torch.nn.functional as F

from a5frontier.checkpoint import unstack, unstacked_state_dict
from a5frontier.data import DataStream
from a5frontier.group import get_group
from a5frontier.model import StackedTransformer, param_map
from a5frontier.train import (clip_grad_per_member_, compute_loss, length_mask, make_optimizer)

N_LAYERS = 2


def setup(train_lens=(16, 64), seeds=(0, 1), B=4, max_len=64, group="A5"):
    torch.manual_seed(0)
    G = get_group(group)
    n = G.n_elements
    M = len(train_lens)
    model = StackedTransformer(M, vocab=n + 1, n_out=n, n_layers=N_LAYERS)
    model.init_weights([100 + i for i in range(M)])
    ds = DataStream(G, list(seeds), B, max_len, "cpu")
    x, y = ds.sample()
    mask = length_mask(list(train_lens), max_len)
    lens = torch.tensor(train_lens, dtype=torch.float32)
    return model, x, y, mask, lens


def ref_loss(ref, x, y, train_len):
    """Standalone model on the first train_len + 1 tokens (BOS + L), mean CE."""
    logits = ref(x[:, : train_len + 1])[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, :train_len].reshape(-1))


def stacked_grads(model, m):
    params = dict(model.named_parameters())
    return {ref_key: (params[name].grad[m].T if t else params[name].grad[m])
            for name, ref_key, t in param_map(model.n_layers)}


def test_mask_shape_and_values():
    mask = length_mask([16, 64], 64)
    assert mask.shape == (2, 1, 64)
    assert mask[0, 0, :16].sum() == 16 and mask[0, 0, 16:].sum() == 0
    assert mask[1].sum() == 64


@pytest.mark.parametrize("group,max_len,train_lens", [("A5", 64, (16, 64)), ("S3", 128, (16, 128))])
def test_masked_member_gets_standalone_gradient(group, max_len, train_lens):
    model, x, y, mask, lens = setup(train_lens=train_lens, max_len=max_len, group=group)
    loss, per_member = compute_loss(model, x, y, mask, lens)
    torch.testing.assert_close(loss, per_member.sum())
    loss.backward()
    for m, L in enumerate(train_lens):
        ref = unstack(model, m)
        rl = ref_loss(ref, x[m], y[m], L)
        torch.testing.assert_close(per_member[m], rl, atol=1e-6, rtol=1e-6)
        rl.backward()
        got = stacked_grads(model, m)
        for k, p in ref.named_parameters():
            torch.testing.assert_close(got[k], p.grad, atol=1e-5, rtol=0, msg=k)


def test_no_gradient_crosses_members():
    model, x, y, mask, lens = setup(train_lens=(16, 32, 64), seeds=(0, 0, 1))
    for m in range(3):
        model.zero_grad(set_to_none=True)
        _, per_member = compute_loss(model, x, y, mask, lens)
        per_member[m].backward()
        for name, p in model.named_parameters():
            for j in range(3):
                if j != m:
                    assert torch.count_nonzero(p.grad[j]) == 0, (name, m, j)
            assert torch.count_nonzero(p.grad[m]) > 0, (name, m)


def test_per_member_clipping_equals_clip_grad_norm():
    model, x, y, mask, lens = setup()
    scales = torch.tensor([50.0, 1e-3])  # member 0 is clipped, member 1 is not
    _, per_member = compute_loss(model, x, y, mask, lens)
    (per_member * scales).sum().backward()
    norms = clip_grad_per_member_(list(model.parameters()), 2, max_norm=1.0)
    assert norms[0] > 1.0 and norms[1] < 1.0
    for m, L in enumerate((16, 64)):
        ref = unstack(model, m)
        (ref_loss(ref, x[m], y[m], L) * scales[m]).backward()
        ref_norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
        torch.testing.assert_close(norms[m], ref_norm, atol=1e-5, rtol=1e-5)
        got = stacked_grads(model, m)
        for k, p in ref.named_parameters():
            torch.testing.assert_close(got[k], p.grad, atol=1e-5, rtol=0, msg=k)


def test_training_steps_match_standalone_models():
    """Three full steps (loss, clip, AdamW with decay groups, warmup) per member equal
    three steps of the member trained alone.

    Run in float64: Adam divides by sqrt(v), so a gradient that is ~0 turns float32
    rounding noise into a +-lr update and makes a float32 comparison flaky."""
    from conftest import tiny_sweep
    from a5frontier.config import expand_job_configs

    tc = expand_job_configs(tiny_sweep(train={"lr": 3e-3, "warmup_steps": 2}))[0].train
    model, x, y, mask, lens = setup()
    model, mask, lens = model.double(), mask.double(), lens.double()
    refs = [unstack(model, m).double() for m in range(2)]  # init values are exact in fp32
    opt, sched, _ = make_optimizer(model, tc)
    ref_opts = []
    for r in refs:
        decay = [p for k, p in r.named_parameters()
                 if k.endswith("weight") and ".ln" not in k and not k.startswith("lnf")]
        rest = [p for k, p in r.named_parameters() if all(p is not q for q in decay)]
        o = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                               {"params": rest, "weight_decay": 0.0}], lr=tc.lr, betas=tc.betas)
        ref_opts.append((o, torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1.0, (s + 1) / 2))))
    for _ in range(3):
        loss, _ = compute_loss(model, x, y, mask, lens)
        (loss * 30).backward()  # large enough that clipping is active
        clip_grad_per_member_(list(model.parameters()), 2, tc.grad_clip)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        for m, (r, (o, s)) in enumerate(zip(refs, ref_opts)):
            (ref_loss(r, x[m], y[m], int(lens[m])) * 30).backward()
            torch.nn.utils.clip_grad_norm_(r.parameters(), tc.grad_clip)
            o.step(); s.step(); o.zero_grad(set_to_none=True)
    for m, r in enumerate(refs):
        un = unstacked_state_dict(dict(model.named_parameters()), model.n_layers, m)
        for k, v in r.state_dict().items():
            assert un[k].dtype == torch.float64
            torch.testing.assert_close(un[k], v, atol=1e-9, rtol=0, msg=k)


def test_weight_decay_groups():
    model, *_ = setup()
    groups = model.param_groups(0.1)
    names = {id(p): n for n, p in model.named_parameters()}
    decay = {names[id(p)].split(".")[-1] for p in groups[0]["params"]}
    no_decay = {names[id(p)].split(".")[-1] for p in groups[1]["params"]}
    assert decay == {"tok_emb", "W_qkv", "W_o", "W_in", "W_out", "W_U"}
    assert no_decay == {"ln1_w", "ln1_b", "ln2_w", "ln2_b", "b_in", "b_out", "ln_f_w", "ln_f_b"}
    assert groups[0]["weight_decay"] == 0.1 and groups[1]["weight_decay"] == 0.0
