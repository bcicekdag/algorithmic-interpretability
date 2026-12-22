"""Per-position accuracy, frontier, plateau classification, precision control."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

import torch

from .data import add_bos


def set_precision(strict_fp32: bool) -> None:
    """TF32 matmuls for training unless strict_fp32 (no autocast or bf16 anywhere)."""
    torch.backends.cuda.matmul.allow_tf32 = not strict_fp32
    torch.backends.cudnn.allow_tf32 = not strict_fp32


@contextmanager
def strict_fp32() -> Iterator[None]:
    """TF32 off inside the block (evaluation), previous flags restored after."""
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    set_precision(strict_fp32=True)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


def iter_eval_logits(model, tokens: torch.Tensor, targets: torch.Tensor, bos: int,
                     chunk_size: int, device: torch.device | str
                     ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Run every member on the same sequences in eval mode, no grad, strict fp32.

    tokens, targets: (N, n_pos) without BOS. Yields, per chunk of sequences, logits of
    shape (M, n, n_pos, C) for indices 1..n_pos (BOS dropped) and targets (M, n, n_pos).
    """
    M = model.n_members
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), strict_fp32():
            for start in range(0, tokens.shape[0], chunk_size):
                x = add_bos(tokens[start:start + chunk_size].to(device), bos)
                y = targets[start:start + chunk_size].to(device)
                logits = model(x.unsqueeze(0).expand(M, -1, -1))[:, :, 1:].float()
                yield logits, y.unsqueeze(0).expand(M, -1, -1)
    finally:
        model.train(was_training)


def per_position_metrics(model, tokens: torch.Tensor, targets: torch.Tensor, bos: int,
                         chunk_size: int, device: torch.device | str
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """Score every member on the same sequences, in strict fp32.

    tokens, targets: (N, n_pos) without BOS. Returns CPU float64 tensors acc and ce of
    shape (M, n_pos): acc[m, i - 1] is the fraction of sequences whose argmax at index i
    equals p_i, ce[m, i - 1] the mean cross-entropy there.
    """
    M = model.n_members
    N, n_pos = tokens.shape
    correct = torch.zeros(M, n_pos, dtype=torch.float64, device=device)
    ce_sum = torch.zeros(M, n_pos, dtype=torch.float64, device=device)
    for logits, yy in iter_eval_logits(model, tokens, targets, bos, chunk_size, device):
        correct += (logits.argmax(-1) == yy).sum(1, dtype=torch.float64)
        picked = logits.gather(-1, yy.unsqueeze(-1)).squeeze(-1)
        ce_sum += (logits.logsumexp(-1) - picked).sum(1, dtype=torch.float64)
    return (correct / N).cpu(), (ce_sum / N).cpu()


def frontier(acc: Sequence[float], train_len: int, threshold: float) -> int:
    """Largest f <= train_len with acc at positions 1..f all >= threshold (0 if position 1
    fails). acc[i - 1] is the accuracy at position i; positions past train_len are ignored."""
    f = 0
    for a in list(acc)[:train_len]:
        if a < threshold:
            break
        f += 1
    return f


def threshold_key(t: float) -> str:
    return format(t, "g")


def frontiers(acc: Sequence[float], train_len: int, thresholds: Sequence[float]) -> dict[str, int]:
    return {threshold_key(t): frontier(acc, train_len, t) for t in thresholds}


def plateau_status(history: Sequence[tuple[int, int, float]], window: int, acc_tol: float
                   ) -> tuple[str, int]:
    """Classify one member from its evaluations [(step, 0.99-frontier, mean in-range acc)].

    "plateaued": over the last `window` evaluation intervals (window + 1 evaluations) the
    0.99-frontier did not change and the mean in-range accuracy moved by less than
    `acc_tol` (max - min). Otherwise "rising". Also returns the step at which the
    0.99-frontier last changed (the first evaluation's step if it never changed).
    """
    history = sorted(history)
    if not history:
        return "rising", 0
    last_change = history[0][0]
    for (_, f_prev, _), (step, f, _) in zip(history, history[1:]):
        if f != f_prev:
            last_change = step
    tail = history[-(window + 1):]
    if len(tail) < window + 1:
        return "rising", last_change
    same_frontier = len({f for _, f, _ in tail}) == 1
    accs = [a for _, _, a in tail]
    status = "plateaued" if same_frontier and max(accs) - min(accs) < acc_tol else "rising"
    return status, last_change
