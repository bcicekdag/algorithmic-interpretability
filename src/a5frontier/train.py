"""train_job: trains every member of one (group, depth) job, platform-agnostic.

Each member trains exactly as if it were alone: its loss is masked to its own training
length, the total loss is a sum over members (so each member's gradient is its
standalone gradient), gradients are clipped per member, and AdamW is elementwise.
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import yaml

from .checkpoint import (atomic_path, atomic_write_json, atomic_write_text, checkpoint_step,
                         load_full_checkpoint, save_full_checkpoint, save_weights)
from .config import JobConfig
from .data import DataStream, add_bos, load_or_create_eval_set, prefix_products
from .evaluate import frontiers, per_position_metrics, plateau_status, set_precision, threshold_key
from .group import get_group
from .model import build_model

# --- the pieces that protect member independence -------------------------------------


def length_mask(train_lens: list[int], max_len: int, device=None) -> torch.Tensor:
    """(M, 1, max_len) float mask over target positions: 1 where position i <= L_m.

    Target index i - 1 holds p_i (the output at sequence index i, after BOS)."""
    pos = torch.arange(1, max_len + 1, device=device)
    lens = torch.tensor(train_lens, device=device)
    return (pos[None, :] <= lens[:, None]).float()[:, None, :]


def masked_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
                train_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """logits (M, B, P, C) for target positions 1..P, targets (M, B, P).

    loss_m = sum(CE * mask_m) / (B * L_m); returns (sum over members, per-member losses).
    """
    M, B, P, C = logits.shape
    ce = F.cross_entropy(logits.reshape(-1, C), targets.reshape(-1), reduction="none")
    per_member = (ce.view(M, B, P) * mask).sum(dim=(1, 2)) / (B * train_lens)
    return per_member.sum(), per_member


def compute_loss(model, inputs: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
                 train_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(inputs)[:, :, 1:]  # drop the BOS position: index i predicts p_i
    return masked_loss(logits, targets, mask, train_lens)


@torch.no_grad()
def clip_grad_per_member_(params: list[torch.Tensor], n_members: int, max_norm: float,
                          eps: float = 1e-6) -> torch.Tensor:
    """Clip each member's gradient to global norm `max_norm`, independently.

    Same rule as clip_grad_norm_ applied to each member alone; no host sync. Returns the
    per-member pre-clip norms (M,)."""
    grads = [p.grad for p in params if p.grad is not None]
    sq = torch.stack([g.reshape(n_members, -1).pow(2).sum(1) for g in grads]).sum(0)
    norms = sq.sqrt()
    factor = (max_norm / (norms + eps)).clamp(max=1.0)
    for g in grads:
        g.mul_(factor.view(n_members, *([1] * (g.dim() - 1))))
    return norms


def make_optimizer(model, tc) -> tuple[torch.optim.Optimizer, Any, bool]:
    groups = model.param_groups(tc.weight_decay)
    try:
        opt = torch.optim.AdamW(groups, lr=tc.lr, betas=tuple(tc.betas), fused=True)
        fused = True
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(groups, lr=tc.lr, betas=tuple(tc.betas))
        fused = False
    warmup = max(1, tc.warmup_steps)
    # Linear warmup to the full rate over `warmup_steps`, then constant (no decay, so a
    # stalled frontier cannot pass for a plateau).
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    return opt, sched, fused


# --- helpers -----------------------------------------------------------------------


def pick_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"{device.type} ({platform.processor() or platform.machine()})"


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _truncate_jsonl(path: Path, max_step: int) -> None:
    """Drop lines logged after the checkpoint we resume from (they will be redone)."""
    if not path.exists():
        return
    keep = [ln for ln in path.read_text().splitlines()
            if ln.strip() and json.loads(ln)["step"] <= max_step]
    atomic_write_text(path, "".join(ln + "\n" for ln in keep))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _r(x: float, nd: int = 6) -> float:
    return round(float(x), nd)


def _make_loss_fn(model, sample_batch: Callable, mask, lens, device, enabled: bool):
    """torch.compile the forward and loss on CUDA: 'reduce-overhead' (CUDA graphs) first,
    then the default mode. Each mode is tried on dummy batches (forward and backward,
    gradients discarded, no data generator touched) so a capture failure shows up here."""
    if not (enabled and device.type == "cuda"):
        return compute_loss, "eager"
    for mode in ("reduce-overhead", "default"):
        try:
            fn = torch.compile(compute_loss, mode=mode)
            for _ in range(3):  # CUDA graphs record on a later call than the first
                torch.compiler.cudagraph_mark_step_begin()
                x, y = sample_batch()
                loss, _ = fn(model, x, y, mask, lens)
                loss.backward()
                model.zero_grad(set_to_none=True)
            _sync(device)
            return fn, mode
        except Exception as e:  # noqa: BLE001 - any capture failure means fall back
            print(f"torch.compile mode={mode!r} failed ({type(e).__name__}: {e}); falling back")
            model.zero_grad(set_to_none=True)
            torch._dynamo.reset()
    return compute_loss, "eager"


# --- the job ---------------------------------------------------------------------------

_IDENTITY_KEYS = ("job_name", "group", "depth", "max_len", "strict_fp32", "members")


def check_job_dir(out: Path, job_info: dict[str, Any]) -> None:
    """Refuse to write into a directory that holds a different job (e.g. a strict-fp32
    rerun pointed at the main S3 run). Steps, cadences and the like may differ, so a
    config edit can still resume; the job's identity and members may not."""
    path = out / "job.json"
    if not path.exists():
        return
    found = json.loads(path.read_text())
    found.setdefault("strict_fp32", found.get("config", {}).get("train", {}).get("strict_fp32"))
    diff = [k for k in _IDENTITY_KEYS if found.get(k) != job_info[k]]
    if diff:
        raise RuntimeError(f"{out} belongs to job {found.get('job_name')!r}, which differs from "
                           f"{job_info['job_name']!r} in {diff}; refusing to overwrite it")



def train_job(job: dict | JobConfig, out_dir: str | Path,
              on_checkpoint: Callable[[], Any] | None = None,
              data_dir: str | Path | None = None, sweep_dir: str | Path | None = None,
              device: str | torch.device | None = None,
              stop_after: int | None = None) -> dict[str, Any]:
    """Train one job's members; write all outputs under `out_dir`; return the summary.

    data_dir: where the shared eval sets live (default: out_dir).
    sweep_dir: if given, sweep_config.yaml is written there.
    stop_after: return right after finishing this step (simulates preemption; tests).
    Resumes from out_dir/state/latest.pt if present; does nothing if the job finished.
    """
    t_start = time.perf_counter()
    job = JobConfig.from_dict(job)
    out = Path(out_dir)
    data_dir = Path(data_dir) if data_dir is not None else out
    device = pick_device(device)
    tc, lc, ec = job.train, job.log, job.eval
    M, max_len = job.n_members, job.max_len
    state_dir, weights_dir = out / "state", out / "weights"
    latest, final = state_dir / "latest.pt", state_dir / "final.pt"
    summary_path = out / "summary.json"
    metrics_path, train_log_path = out / "metrics.jsonl", out / "train_log.jsonl"
    commit = on_checkpoint or (lambda: None)

    job_info = {
        "job_name": job.job_name, "group": job.group, "depth": job.depth, "max_len": max_len,
        "strict_fp32": tc.strict_fp32,
        "members": [{"index": m.index, "L": m.train_len, "seed": m.seed,
                     "init_seed": m.init_seed} for m in job.members],
    }
    check_job_dir(out, job_info)
    if final.exists() and summary_path.exists():
        print(f"[{job.job_name}] already finished; nothing to do")
        return json.loads(summary_path.read_text())

    out.mkdir(parents=True, exist_ok=True)
    set_precision(strict_fp32=tc.strict_fp32)
    group = get_group(job.group)
    n = group.n_elements

    atomic_write_json(out / "job.json", {**job_info, "config": job.to_dict()})
    if sweep_dir is not None and job.sweep_config:
        atomic_write_text(Path(sweep_dir) / "sweep_config.yaml",
                          yaml.safe_dump(job.sweep_config, sort_keys=False))

    eval_set = load_or_create_eval_set(data_dir / f"eval_set_{job.group}.pt", group,
                                       ec.n_eval, max_len, ec.eval_seed)

    model = build_model(job, device)
    params = list(model.parameters())
    optimizer, scheduler, fused = make_optimizer(model, tc)
    data = DataStream(group, job.seeds, tc.batch_size, max_len, device)
    mask = length_mask(job.train_lens, max_len, device)
    lens = torch.tensor(job.train_lens, dtype=torch.float32, device=device)

    step, train_time, wall_before = 0, 0.0, 0.0
    if latest.exists():
        info = load_full_checkpoint(latest, model=model, optimizer=optimizer,
                                    scheduler=scheduler, data_stream=data, map_location=device)
        step = info["step"]
        train_time = info["extra"].get("train_time", 0.0)
        wall_before = info["extra"].get("wall_time", 0.0)
        for p in (metrics_path, train_log_path):
            _truncate_jsonl(p, step)
        print(f"[{job.job_name}] resumed from step {step}")
    else:
        for p in (metrics_path, train_log_path):
            p.unlink(missing_ok=True)

    def dummy_batch():  # global RNG only: the data generators are not touched
        x = torch.randint(0, n, (M, tc.batch_size, max_len), device=device)
        return add_bos(x, n), prefix_products(x, group.mult.to(device))

    loss_fn, compile_mode = _make_loss_fn(model, dummy_batch, mask, lens, device, tc.compile)
    print(f"[{job.job_name}] device={_device_name(device)} compile={compile_mode} "
          f"fused_adamw={fused} strict_fp32={tc.strict_fp32} members={M} start_step={step}")

    last_loss: list[float | None] = [None] * M

    def wall_time() -> float:
        return wall_before + time.perf_counter() - t_start

    def evaluate_and_log(at_step: int) -> None:
        acc, ce = per_position_metrics(model, eval_set["tokens"], eval_set["targets"], bos=n,
                                       chunk_size=ec.chunk_size, device=device)
        rows = []
        for m in job.members:
            a = acc[m.index].tolist()
            fr = frontiers(a, m.train_len, ec.thresholds)
            rows.append({
                "step": at_step, "group": job.group, "member": m.index, "depth": job.depth,
                "L": m.train_len, "seed": m.seed, "frontier": fr,
                "mean_acc_in_range": _r(sum(a[:m.train_len]) / m.train_len),
                "acc": [_r(x) for x in a], "ce": [_r(x) for x in ce[m.index].tolist()],
                "acc_beyond": [_r(x) for x in a[m.train_len:]],
            })
            loss = last_loss[m.index]
            print(f"[{job.job_name}] step {at_step:>6} m{m.index:<2} L={m.train_len:<3} "
                  f"seed={m.seed} loss={'-' if loss is None else f'{loss:.4f}'} "
                  f"frontier@0.99={fr[threshold_key(0.99)] if 0.99 in ec.thresholds else '-'} "
                  f"acc@L={a[m.train_len - 1]:.4f}")
        _append_jsonl(metrics_path, rows)

    def weights_meta(at_step: int) -> dict:
        return {"step": at_step, "group": job.group, "depth": job.depth,
                "sweep_name": job.sweep_name,
                "members": [{"index": m.index, "L": m.train_len, "seed": m.seed,
                             "init_seed": m.init_seed} for m in job.members]}

    def full_checkpoint(at_step: int) -> None:
        save_full_checkpoint(latest, model=model, optimizer=optimizer, scheduler=scheduler,
                             data_stream=data, step=at_step,
                             extra={"train_time": train_time, "wall_time": wall_time()})

    if step == 0:
        evaluate_and_log(0)
        save_weights(model, weights_dir / "step_000000.safetensors", weights_meta(0))
        commit()

    loss_sum = torch.zeros(M, device=device)
    loss_count = 0
    _sync(device)
    t_window, overhead, window_steps = time.perf_counter(), 0.0, 0

    while step < tc.steps:
        # 1. sample on device; 2. forward + masked loss; 3. backward, clip, step.
        if compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        inputs, targets = data.sample()
        loss, per_member = loss_fn(model, inputs, targets, mask, lens)
        loss.backward()
        clip_grad_per_member_(params, M, tc.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        loss_sum += per_member.detach()
        loss_count += 1
        step += 1
        window_steps += 1

        done = step == tc.steps
        if step % lc.train_log_every == 0 or done:
            mean_loss = (loss_sum / loss_count).tolist()  # host sync, only here
            now = time.perf_counter()
            dt = now - t_window - overhead
            train_time += dt
            sps = window_steps / dt if dt > 0 else float("nan")
            last_loss = mean_loss
            bad = [i for i, x in enumerate(mean_loss) if not math.isfinite(x)]
            _append_jsonl(train_log_path, [{
                "step": step, "loss": [_r(x, 7) for x in mean_loss],
                "lr": scheduler.get_last_lr()[0], "steps_per_sec": _r(sps, 3),
                "nonfinite_members": bad,
            }])
            print(f"[{job.job_name}] step {step:>6} {sps:7.2f} steps/s "
                  f"mean loss {sum(mean_loss) / M:.4f}" + (f" NONFINITE {bad}" if bad else ""))
            loss_sum.zero_()
            loss_count, window_steps, overhead = 0, 0, 0.0
            t_window = now

        do_eval = step % lc.eval_every == 0 or done
        do_weights = step % lc.weights_every == 0 or done
        do_full = step % lc.full_ckpt_every == 0 or done
        if do_eval or do_weights or do_full:
            # Time spent here is excluded from steps/sec (counted in the next log window).
            _sync(device)
            t0 = time.perf_counter()
            if do_eval:
                evaluate_and_log(step)
            if do_weights:
                save_weights(model, weights_dir / f"step_{step:06d}.safetensors",
                             weights_meta(step))
            if do_full:
                full_checkpoint(step)
            if do_weights or do_full:
                commit()
            _sync(device)
            overhead += time.perf_counter() - t0

        if stop_after is not None and step >= stop_after and not done:
            print(f"[{job.job_name}] stopping after step {step} (stop_after)")
            return {"stopped_at": step}

    # --- end of training ----------------------------------------------------------------
    if ec.final_long_eval:
        long_len = ec.long_eval_factor * max_len
        long_set = load_or_create_eval_set(data_dir / f"eval_long_set_{job.group}.pt", group,
                                           ec.long_eval_n, long_len, ec.long_eval_seed)
        acc, ce = per_position_metrics(model, long_set["tokens"], long_set["targets"], bos=n,
                                       chunk_size=ec.chunk_size, device=device)
        atomic_write_json(out / "final_long_eval.json", {
            "step": step, "group": job.group, "depth": job.depth, "length": long_len,
            "n_seqs": ec.long_eval_n, "seed": ec.long_eval_seed,
            "members": [{"member": m.index, "L": m.train_len, "seed": m.seed,
                         "acc": [_r(x) for x in acc[m.index].tolist()],
                         "ce": [_r(x) for x in ce[m.index].tolist()]} for m in job.members],
        })

    summary = build_summary(job, metrics_path, extra={
        "gpu": _device_name(device), "device": device.type, "torch_version": torch.__version__,
        "compile_mode": compile_mode, "fused_adamw": fused, "strict_fp32": tc.strict_fp32,
        "steps": step, "train_time_sec": _r(train_time, 2),
        "steps_per_sec": _r(step / train_time, 3) if train_time > 0 else None,
        "wall_clock_sec": _r(wall_time(), 2),
    })
    atomic_write_json(summary_path, summary)
    with atomic_path(final) as tmp:
        tmp.write_bytes(latest.read_bytes())
    commit()
    print(f"[{job.job_name}] done: {step} steps in {wall_time() / 60:.1f} min")
    return summary


def build_summary(job: JobConfig, metrics_path: Path, extra: dict[str, Any]) -> dict[str, Any]:
    """Per-member final frontiers and plateau status, from metrics.jsonl."""
    ec = job.eval
    rows = _read_jsonl(metrics_path)
    k99 = threshold_key(0.99)
    members = []
    for m in job.members:
        mine = sorted((r for r in rows if r["member"] == m.index), key=lambda r: r["step"])
        hist = [(r["step"], r["frontier"].get(k99, 0), r["mean_acc_in_range"]) for r in mine]
        status, last_change = plateau_status(hist, ec.plateau_window, ec.plateau_acc_tol)
        last = mine[-1] if mine else None
        members.append({
            "member": m.index, "group": job.group, "depth": job.depth, "L": m.train_len,
            "seed": m.seed, "init_seed": m.init_seed,
            "final_step": last["step"] if last else None,
            "frontier": last["frontier"] if last else None,
            "mean_acc_in_range": last["mean_acc_in_range"] if last else None,
            "plateau": status, "frontier_last_changed_step": last_change,
        })
    return {"job_name": job.job_name, "sweep_name": job.sweep_name, "group": job.group,
            "depth": job.depth, "max_len": job.max_len, **extra, "members": members}
