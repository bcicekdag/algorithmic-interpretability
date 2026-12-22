"""On-device data: uniform sequences of group elements, prefix-product targets, eval sets.

Token ids 0..|G|-1 are group elements and |G| is BOS. A model input has length
max_len + 1: index 0 is BOS and indices 1..max_len hold g_1..g_max_len. The output at
index i predicts p_i = g_1 * ... * g_i, so targets have length max_len and
targets[..., i - 1] = p_i.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .checkpoint import atomic_torch_save
from .group import Group


def prefix_products(tokens: torch.Tensor, mult: torch.Tensor) -> torch.Tensor:
    """p_1 = g_1, p_i = mult[p_{i-1}, g_i], computed with flat gathers on mult.view(-1)."""
    n = mult.shape[0]
    flat = mult.reshape(-1).to(tokens.device)
    out = torch.empty_like(tokens)
    p = tokens[..., 0]
    out[..., 0] = p
    for i in range(1, tokens.shape[-1]):
        p = flat[p * n + tokens[..., i]]
        out[..., i] = p
    return out


def add_bos(tokens: torch.Tensor, bos: int) -> torch.Tensor:
    bos_col = torch.full((*tokens.shape[:-1], 1), bos, dtype=tokens.dtype, device=tokens.device)
    return torch.cat([bos_col, tokens], dim=-1)


def _generator(device: torch.device, seed: int) -> torch.Generator:
    # CUDA samples on the GPU. Other devices sample on the CPU and copy (the MPS
    # random kernels are not usable on every macOS version).
    gen_device = device if device.type == "cuda" else torch.device("cpu")
    g = torch.Generator(device=gen_device)
    g.manual_seed(seed)
    return g


class DataStream:
    """Training batches for the members of one job.

    One generator per distinct data seed; members with the same seed see identical
    sequences, whatever their depth or training length.
    """

    def __init__(self, group: Group, member_seeds: list[int], batch_size: int, max_len: int,
                 device: torch.device | str):
        self.group = group
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_len = max_len
        self.seeds = sorted(set(member_seeds))
        self.member_to_seed = torch.tensor(
            [self.seeds.index(s) for s in member_seeds], dtype=torch.long, device=self.device
        )
        self.generators = {s: _generator(self.device, s) for s in self.seeds}
        self.mult = group.mult.to(self.device)

    def sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (inputs (M, B, max_len + 1) with BOS, targets (M, B, max_len))."""
        n = self.group.n_elements
        per_seed = torch.stack([
            torch.randint(0, n, (self.batch_size, self.max_len), generator=g,
                          device=g.device).to(self.device)
            for g in self.generators.values()
        ])
        targets = prefix_products(per_seed, self.mult)
        idx = self.member_to_seed
        return add_bos(per_seed[idx], n), targets[idx]

    def state_dict(self) -> dict[int, torch.Tensor]:
        return {s: g.get_state() for s, g in self.generators.items()}

    def load_state_dict(self, state: dict[int, torch.Tensor]) -> None:
        for s, g in self.generators.items():
            g.set_state(state[s])


def make_eval_set(group: Group, n_seqs: int, length: int, seed: int) -> dict[str, torch.Tensor]:
    """Fixed evaluation sequences, generated on the CPU so they are byte-identical
    everywhere. Tokens are without BOS: (n_seqs, length); targets the same shape."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    tokens = torch.randint(0, group.n_elements, (n_seqs, length), generator=g)
    return {"tokens": tokens, "targets": prefix_products(tokens, group.mult)}


def load_or_create_eval_set(path: str | Path, group: Group, n_seqs: int, length: int,
                            seed: int) -> dict[str, torch.Tensor]:
    """Load `path` if it exists (checking it matches the request), else create and save it."""
    path = Path(path)
    meta = {"group": group.name, "n_seqs": n_seqs, "length": length, "seed": seed}
    if path.exists():
        data = torch.load(path, map_location="cpu", weights_only=True)
        found = {k: data["meta"][k] for k in meta}
        if found != meta:
            raise ValueError(f"{path} holds {found}, but this job needs {meta}")
        return {"tokens": data["tokens"], "targets": data["targets"]}
    data = make_eval_set(group, n_seqs, length, seed)
    atomic_torch_save({**data, "meta": meta}, path)
    return data
