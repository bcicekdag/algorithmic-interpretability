"""Atomic file writes, checkpoints (weights and full state), unstack and restack."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Yield a temporary path next to `path`; rename it onto `path` on success.

    A preempted job therefore never leaves a half-written file under the final name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_text(path: str | Path, text: str) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(text)


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2) + "\n")


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    with atomic_path(path) as tmp:
        torch.save(obj, tmp)


# --- unstack / restack -------------------------------------------------------------


def unstack(model, m: int):
    """Member m of a StackedTransformer as a reference `Transformer`, with its own
    state-dict names (linear weights transposed to nn.Linear's (out, in) layout)."""
    from .model import param_map
    from .model_ref import Transformer

    params = dict(model.named_parameters())
    state = {}
    for name, ref_key, transpose in param_map(model.n_layers):
        w = params[name].detach()[m]
        state[ref_key] = (w.T if transpose else w).contiguous().clone()
    ref = Transformer(**model.ref_kwargs())
    ref.load_state_dict(state, strict=True)
    return ref.to(params["tok_emb"].device)


def unstacked_state_dict(stacked_state: dict[str, torch.Tensor], n_layers: int, m: int
                         ) -> dict[str, torch.Tensor]:
    """Like `unstack`, on a stacked state dict (e.g. a loaded weights file)."""
    from .model import param_map

    return {ref_key: (stacked_state[name][m].T if t else stacked_state[name][m]).contiguous()
            for name, ref_key, t in param_map(n_layers)}


def restack(refs: list):
    """Inverse of `unstack`: a StackedTransformer whose member m is refs[m]."""
    from .model import StackedTransformer, param_map

    r0 = refs[0]
    model = StackedTransformer(
        n_members=len(refs), vocab=r0.vocab, n_out=r0.n_out, d_model=r0.d,
        n_layers=r0.n_layers, n_heads=r0.H, d_mlp=r0.d_mlp,
        rope_base=r0.rope.base if r0.rope is not None else 10000.0, max_T=r0.max_T,
    )
    sds = [r.state_dict() for r in refs]
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, ref_key, transpose in param_map(model.n_layers):
            params[name].copy_(torch.stack([sd[ref_key].T if transpose else sd[ref_key]
                                            for sd in sds]))
    return model


# --- weights checkpoints (safetensors) ---------------------------------------------


def save_weights(model, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
    """Stacked weights only. `metadata` values are JSON-encoded into the header."""
    from safetensors.torch import save_file

    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    meta = {k: json.dumps(v) for k, v in (metadata or {}).items()}
    with atomic_path(path) as tmp:
        save_file(state, str(tmp), metadata=meta)


def load_weights(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    from safetensors import safe_open

    state, meta = {}, {}
    with safe_open(str(path), framework="pt") as f:
        meta = {k: json.loads(v) for k, v in (f.metadata() or {}).items()}
        for k in f.keys():
            state[k] = f.get_tensor(k)
    return state, meta


# --- full checkpoints (resume) -----------------------------------------------------


def save_full_checkpoint(path: str | Path, *, model, optimizer, scheduler, data_stream,
                         step: int, extra: dict[str, Any] | None = None) -> None:
    """Everything needed to continue bit-for-bit: weights, optimizer, scheduler, the
    data generators' states and the step."""
    atomic_torch_save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "generators": data_stream.state_dict(),
        "extra": extra or {},
    }, path)


def load_full_checkpoint(path: str | Path, *, model, optimizer, scheduler, data_stream,
                         map_location=None) -> dict[str, Any]:
    """Restore in place; returns {"step": ..., "extra": ...}."""
    ckpt = torch.load(path, map_location=map_location or "cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    data_stream.load_state_dict({int(k): v.cpu() for k, v in ckpt["generators"].items()})
    return {"step": int(ckpt["step"]), "extra": ckpt.get("extra", {})}


def checkpoint_step(path: str | Path) -> int:
    return int(torch.load(path, map_location="cpu", weights_only=False)["step"])


# --- plain single-model files (download --unstack) ---------------------------------


def member_dir_name(job_tag: str, depth: int, train_len: int, seed: int) -> str:
    """e.g. A5_d2_L32_s1 (job_tag is the job's group dir: A5, S3 or S3_strict_fp32)."""
    return f"{job_tag}_d{depth}_L{train_len}_s{seed}"


def unstack_weights_file(path: str | Path, models_dir: str | Path, job_tag: str,
                         ref_kwargs: dict[str, Any]) -> list[Path]:
    """Split one stacked weights file into per-member reference-format files
    models_dir/<tag>_d<d>_L<L>_s<seed>/step_<NNNNNN>.safetensors. Returns the paths."""
    from safetensors.torch import save_file

    path = Path(path)
    state, meta = load_weights(path)
    depth = int(meta["depth"])
    written = []
    for m in meta["members"]:
        sd = unstacked_state_dict(state, depth, m["index"])
        out = Path(models_dir) / member_dir_name(job_tag, depth, m["L"], m["seed"]) / path.name
        member_meta = {"step": meta["step"], "group": meta["group"], "depth": depth,
                       "L": m["L"], "seed": m["seed"], "init_seed": m["init_seed"],
                       "member": m["index"], "ref_kwargs": ref_kwargs}
        with atomic_path(out) as tmp:
            save_file({k: v.contiguous() for k, v in sd.items()}, str(tmp),
                      metadata={k: json.dumps(v) for k, v in member_meta.items()})
        written.append(out)
    return written


def load_unstacked(path: str | Path):
    """A reference `Transformer` from a file written by `unstack_weights_file`."""
    from .model_ref import Transformer

    state, meta = load_weights(path)
    model = Transformer(**meta["ref_kwargs"])
    model.load_state_dict(state)
    return model, meta
