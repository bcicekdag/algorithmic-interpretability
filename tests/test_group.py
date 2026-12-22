import pytest
import torch

from a5frontier.group import compose, get_group, parity

EXPECTED = {
    "A5": dict(n=60, n_points=5, classes=[1, 12, 12, 15, 20]),
    "S3": dict(n=6, n_points=3, classes=[1, 2, 3]),
}


def conjugacy_class_sizes(G):
    n, mult, inv = G.n_elements, G.mult, G.inverse
    seen, sizes = set(), []
    for a in range(n):
        if a in seen:
            continue
        cls = {int(mult[mult[g, a], inv[g]]) for g in range(n)}
        seen |= cls
        sizes.append(len(cls))
    return sorted(sizes)


@pytest.mark.parametrize("name", ["A5", "S3"])
def test_group_axioms(name):
    G = get_group(name)
    n, mult, inv = G.n_elements, G.mult, G.inverse
    exp = EXPECTED[name]
    assert G.name == name and n == exp["n"] and mult.shape == (n, n) and mult.dtype == torch.int64
    # Closure: every product is a valid index, and each row and column is a permutation.
    assert int(mult.min()) >= 0 and int(mult.max()) < n
    ar = torch.arange(n)
    assert all(torch.equal(mult[a].sort().values, ar) for a in range(n))
    assert all(torch.equal(mult[:, a].sort().values, ar) for a in range(n))
    # Identity at index 0.
    assert G.identity == 0 and G.elements[0] == tuple(range(exp["n_points"]))
    assert torch.equal(mult[0], ar) and torch.equal(mult[:, 0], ar)
    # Inverses.
    assert torch.equal(mult[ar, inv], torch.zeros(n, dtype=torch.long))
    assert torch.equal(mult[inv, ar], torch.zeros(n, dtype=torch.long))
    # Associativity on all |G|^3 triples.
    a, b, c = torch.meshgrid(ar, ar, ar, indexing="ij")
    assert torch.equal(mult[mult[a, b], c], mult[a, mult[b, c]])
    # Non-abelian.
    assert not torch.equal(mult, mult.T)
    # Table matches permutation composition (a * b)(x) = a(b(x)).
    els = G.elements
    for i in range(n):
        for j in range(n):
            assert els[int(mult[i, j])] == compose(els[i], els[j])
    # Elements are sorted lexicographically and distinct.
    assert list(els) == sorted(set(els))


def test_a5_is_even_permutations():
    G = get_group("A5")
    assert all(parity(p) == 0 for p in G.elements)
    assert conjugacy_class_sizes(G) == EXPECTED["A5"]["classes"]


def test_s3_is_all_permutations():
    G = get_group("S3")
    assert len(set(G.elements)) == 6
    assert conjugacy_class_sizes(G) == EXPECTED["S3"]["classes"]


def test_composition_convention():
    a, b = (1, 0, 2), (0, 2, 1)
    # (a * b)(x) = a(b(x)): b sends 1 -> 2, then a sends 2 -> 2.
    assert compose(a, b) == (1, 2, 0)


def test_unknown_group():
    with pytest.raises(ValueError):
        get_group("Z7")


def test_s3_decomposition():
    from a5frontier.group import S3_RHO, S3_TAU, _power, s3_rotation, s3_sign

    G = get_group("S3")
    assert s3_rotation.shape == s3_sign.shape == (6,)
    # Bijection: the six (r, s) pairs are distinct and cover {0,1,2} x {0,1}.
    pairs = {(int(r), int(s)) for r, s in zip(s3_rotation, s3_sign)}
    assert pairs == {(r, s) for r in range(3) for s in range(2)}
    for g, p in enumerate(G.elements):
        r, s = int(s3_rotation[g]), int(s3_sign[g])
        assert compose(_power(S3_RHO, r), _power(S3_TAU, s)) == p
        assert s == parity(p)
    assert int(s3_rotation[0]) == 0 and int(s3_sign[0]) == 0  # identity
    # The sign is a homomorphism S3 -> Z2 on all 36 pairs.
    for a in range(6):
        for b in range(6):
            assert int(s3_sign[G.mult[a, b]]) == (int(s3_sign[a]) + int(s3_sign[b])) % 2
