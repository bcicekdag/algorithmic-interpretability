"""Finite permutation groups: A5 and S3.

Elements are permutation tuples sorted lexicographically, so index 0 is the identity.
Composition: (a * b)(x) = a(b(x)); `mult[a, b]` is the index of a * b.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import torch

Perm = tuple[int, ...]


def compose(a: Perm, b: Perm) -> Perm:
    """(a * b)(x) = a(b(x))."""
    return tuple(a[b[x]] for x in range(len(a)))


def parity(p: Perm) -> int:
    """0 for even permutations, 1 for odd (via the number of inversions)."""
    n = len(p)
    return sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n)) % 2


@dataclass(frozen=True, eq=False)
class Group:
    name: str
    elements: tuple[Perm, ...]
    mult: torch.Tensor  # int64, (n, n)
    inverse: torch.Tensor  # int64, (n,)
    identity: int = 0

    @property
    def n_elements(self) -> int:
        return len(self.elements)


def _build(name: str, elements: list[Perm]) -> Group:
    elements = sorted(elements)
    index = {p: i for i, p in enumerate(elements)}
    n = len(elements)
    mult = [[index[compose(a, b)] for b in elements] for a in elements]
    ident = tuple(range(len(elements[0])))
    assert index[ident] == 0
    inverse = [next(j for j in range(n) if mult[i][j] == 0) for i in range(n)]
    return Group(
        name=name,
        elements=tuple(elements),
        mult=torch.tensor(mult, dtype=torch.int64),
        inverse=torch.tensor(inverse, dtype=torch.int64),
    )


@lru_cache(maxsize=None)
def _get_group(name: str) -> Group:
    # "S<n>": all permutations of n points; "A<n>": the even ones. A5 and S3 are the
    # groups of this study; A4 or S4 work through the same config field.
    kind, n = name[:1], name[1:]
    if kind not in ("A", "S") or not n.isdigit() or not 2 <= int(n) <= 6:
        raise ValueError(f"unknown group {name!r}; expected e.g. 'A5' or 'S3'")
    perms = list(permutations(range(int(n))))
    if kind == "A":
        perms = [p for p in perms if parity(p) == 0]
    return _build(name, perms)


def get_group(name: str) -> Group:
    """The group named by the config's `group` field ("A5" or "S3")."""
    return _get_group(name)


# --- S3 = Z3 x| Z2: every element is uniquely rho^r . tau^s ------------------------

S3_RHO: Perm = (1, 2, 0)  # the 3-cycle 0 -> 1 -> 2 -> 0
S3_TAU: Perm = (1, 0, 2)  # swap 0 and 1


def _power(p: Perm, k: int) -> Perm:
    out = tuple(range(len(p)))
    for _ in range(k):
        out = compose(out, p)
    return out


def _s3_decomposition() -> tuple[torch.Tensor, torch.Tensor]:
    G = get_group("S3")
    rotation, sign = [None] * 6, [None] * 6
    for r in range(3):
        for s in range(2):
            g = G.elements.index(compose(_power(S3_RHO, r), _power(S3_TAU, s)))
            assert rotation[g] is None, "rho^r . tau^s is not a bijection"
            rotation[g], sign[g] = r, s
    return torch.tensor(rotation, dtype=torch.int64), torch.tensor(sign, dtype=torch.int64)


# s3_rotation[g] = r and s3_sign[g] = s for the S3 element index g = rho^r . tau^s, with
# the elements and composition convention of get_group("S3").
s3_rotation, s3_sign = _s3_decomposition()
