import pytest
import torch

from a5frontier.data import DataStream, add_bos, load_or_create_eval_set, make_eval_set, prefix_products
from a5frontier.group import compose, get_group


@pytest.mark.parametrize("name", ["A5", "S3"])
def test_prefix_products_match_brute_force(name):
    G = get_group(name)
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, G.n_elements, (20, 30), generator=g)
    targets = prefix_products(tokens, G.mult)
    index = {p: i for i, p in enumerate(G.elements)}
    for row in range(tokens.shape[0]):
        p = G.elements[0]
        for i in range(tokens.shape[1]):
            p = compose(p, G.elements[int(tokens[row, i])])  # p_i = p_{i-1} * g_i
            assert int(targets[row, i]) == index[p]
    assert torch.equal(targets[:, 0], tokens[:, 0])  # position 1 is a copy


@pytest.mark.parametrize("name,max_len", [("A5", 64), ("S3", 128)])
def test_batch_shapes_and_bos(name, max_len):
    G = get_group(name)
    seeds = [0, 0, 1, 1, 2]
    ds = DataStream(G, seeds, batch_size=8, max_len=max_len, device="cpu")
    x, y = ds.sample()
    assert x.shape == (5, 8, max_len + 1) and y.shape == (5, 8, max_len)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert bool((x[..., 0] == G.n_elements).all())  # BOS id = |G|
    assert int(x[..., 1:].max()) < G.n_elements and int(y.max()) < G.n_elements
    assert torch.equal(y, prefix_products(x[..., 1:], G.mult))
    # Members with the same seed see the same sequences; different seeds differ.
    assert torch.equal(x[0], x[1]) and torch.equal(x[2], x[3])
    assert not torch.equal(x[0], x[2]) and not torch.equal(x[2], x[4])


def test_same_seed_same_batch_across_jobs():
    G = get_group("A5")
    a = DataStream(G, [0, 1, 2], batch_size=4, max_len=64, device="cpu")
    b = DataStream(G, [0, 0, 1, 1, 2, 2], batch_size=4, max_len=64, device="cpu")  # other job shape
    for _ in range(3):
        xa, ya = a.sample()
        xb, yb = b.sample()
        assert torch.equal(xa, xb[::2]) and torch.equal(ya, yb[::2])


def test_generator_state_round_trip():
    G = get_group("S3")
    a = DataStream(G, [0, 1], batch_size=4, max_len=16, device="cpu")
    a.sample()
    state = {k: v.clone() for k, v in a.state_dict().items()}
    x1, _ = a.sample()
    b = DataStream(G, [0, 1], batch_size=4, max_len=16, device="cpu")
    b.load_state_dict(state)
    x2, _ = b.sample()
    assert torch.equal(x1, x2)


def test_add_bos():
    t = torch.tensor([[[1, 2, 3]]])
    assert add_bos(t, 9).tolist() == [[[9, 1, 2, 3]]]


@pytest.mark.parametrize("name,length", [("A5", 64), ("S3", 128)])
def test_eval_set_identical_across_generations(name, length, tmp_path):
    G = get_group(name)
    e1 = make_eval_set(G, 500, length, 12345)
    e2 = make_eval_set(G, 500, length, 12345)
    assert e1["tokens"].shape == (500, length)
    assert torch.equal(e1["tokens"], e2["tokens"]) and torch.equal(e1["targets"], e2["targets"])
    assert torch.equal(e1["targets"], prefix_products(e1["tokens"], G.mult))
    # Saved on first use, loaded byte-identically afterwards.
    path = tmp_path / f"eval_set_{name}.pt"
    e3 = load_or_create_eval_set(path, G, 500, length, 12345)
    raw = path.read_bytes()
    e4 = load_or_create_eval_set(path, G, 500, length, 12345)
    assert path.read_bytes() == raw
    assert torch.equal(e3["tokens"], e1["tokens"]) and torch.equal(e4["targets"], e1["targets"])
    with pytest.raises(ValueError):
        load_or_create_eval_set(path, G, 500, length * 2, 12345)
