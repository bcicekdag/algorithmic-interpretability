"""Post-hoc analysis of a finished sweep. Reads job directories, writes only new files.

Step 1: robust frontier statistics over the last evaluations, and a diagnosis of the
frontier drops (flicker vs collapse, coincidence with train-loss spikes).
Step 2: S3 split into sign and rotation, g = rho^r . tau^s (`group.s3_rotation`,
`group.s3_sign`): per-position element, sign and rotation accuracy of every S3 member.

`decompose_s3_job` needs the weights and is meant for a GPU (modal_app.py::analyze);
`write_analysis` turns its raw output and the logs into CSVs and plots on a CPU.
Every jsonl reader keeps only the last row per (member, step) in case a resume logged a
step twice. matplotlib is imported only by the plotting functions.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import torch

from .checkpoint import atomic_path, atomic_write_json, atomic_write_text, load_weights, unstack
from .evaluate import frontier, iter_eval_logits, threshold_key

K99, K90 = threshold_key(0.99), threshold_key(0.9)
N_LAST = 10  # evaluations in the robust window (steps 82,000 to 100,000 in the sweep)
DROP_MIN = 3  # a frontier drop of at least this many positions is diagnosed
FLICKER_FLOOR = 0.97  # flicker: every position up to the previous frontier stays >= this
SPIKE_FACTOR, SPIKE_WINDOW = 2.0, 10  # loss > 2 x median of the previous 10 logged values
SPIKE_LOOKBACK = 2000  # a drop at step s counts spikes logged in (s - 2000, s]
S3_METRICS = ("element", "sign", "rotation", "rotation_given_sign")
NEAR_TIE = 1e-4  # top-2 logit gap below which float rounding can flip the argmax


# --- reading -----------------------------------------------------------------------


def read_jsonl_last(path: Path, key: tuple[str, ...]) -> list[dict]:
    """Rows of a jsonl file, keeping only the last row per `key` value, sorted by key."""
    rows: dict[tuple, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[tuple(r[k] for k in key)] = r
    return [rows[k] for k in sorted(rows)]


def load_job_dir(job_dir: Path) -> dict[str, Any]:
    info = json.loads((job_dir / "job.json").read_text())
    return {
        "tag": job_dir.parent.name, "dir": job_dir, "group": info["group"],
        "depth": info["depth"], "max_len": info["max_len"], "members": info["members"],
        "strict_fp32": info.get("strict_fp32", False), "config": info["config"],
        "metrics": read_jsonl_last(job_dir / "metrics.jsonl", ("member", "step")),
        "train_log": read_jsonl_last(job_dir / "train_log.jsonl", ("step",)),
    }


def load_sweep(sweep_dir: Path) -> list[dict]:
    """Every job directory <tag>/depth<d> of a sweep (A5, S3, S3_strict_fp32, ...)."""
    jobs = [load_job_dir(p.parent) for p in sorted(Path(sweep_dir).glob("*/depth*/job.json"))]
    order = {"A5": 0, "S3": 1}
    return sorted(jobs, key=lambda j: (order.get(j["tag"], 2), j["tag"], j["depth"]))


def member_history(job: dict, index: int) -> list[dict]:
    return [r for r in job["metrics"] if r["member"] == index]


def last_steps(history: list[dict], n: int = N_LAST) -> list[int]:
    return [r["step"] for r in history][-n:]


def member_key(job: dict, m: dict) -> dict:
    return {"tag": job["tag"], "group": job["group"], "depth": job["depth"], "L": m["L"],
            "seed": m["seed"], "member": m["index"]}


# --- step 1a: robust frontier statistics ---------------------------------------------


def _median(xs: Iterable[float]) -> float:
    return float(statistics.median(list(xs)))


def robust_rows(jobs: list[dict], n_last: int = N_LAST) -> list[dict]:
    rows = []
    for job in jobs:
        for m in job["members"]:
            tail = member_history(job, m["index"])[-n_last:]
            if not tail:
                continue
            f99 = [r["frontier"][K99] for r in tail]
            f90 = [r["frontier"][K90] for r in tail]
            rows.append({
                **member_key(job, m), "first_step": tail[0]["step"],
                "last_step": tail[-1]["step"], "n_evals": len(tail),
                "f99_final": f99[-1], "f99_median": _median(f99), "f99_max": max(f99),
                "f99_min": min(f99), "f99_range": max(f99) - min(f99),
                "f90_final": f90[-1], "f90_median": _median(f90),
            })
    return rows


ROBUST_STATS = ("f99_final", "f99_median", "f99_max", "f99_min", "f99_range",
                "f90_final", "f90_median")


def robust_means(rows: list[dict]) -> list[dict]:
    """Mean over seeds per (tag, depth, L), with the k^d predictions (capped at L) for A5."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["tag"], r["group"], r["depth"], r["L"])].append(r)
    out = []
    for (tag, group, depth, L), rs in groups.items():
        row = {"tag": tag, "group": group, "depth": depth, "L": L, "n_seeds": len(rs),
               "seeds": " ".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"]))}
        for k in ROBUST_STATS:
            row[f"mean_{k}"] = round(sum(r[k] for r in rs) / len(rs), 3)
        row["pred_k2"] = min(2 ** depth, L) if group == "A5" else ""
        row["pred_k3"] = min(3 ** depth, L) if group == "A5" else ""
        out.append(row)
    order = {"A5": 0, "S3": 1}
    return sorted(out, key=lambda r: (order.get(r["tag"], 2), r["tag"], r["depth"], r["L"]))


# --- step 1b: instability diagnosis --------------------------------------------------


def loss_spikes(train_log: list[dict], n_members: int, factor: float = SPIKE_FACTOR,
                window: int = SPIKE_WINDOW) -> dict[int, dict[int, tuple[float, float]]]:
    """member -> {step: (loss, median of the previous `window` logged losses)} for every
    logged step whose loss exceeds factor x that median (needs `window` earlier values)."""
    out: dict[int, dict[int, tuple[float, float]]] = {m: {} for m in range(n_members)}
    for m in range(n_members):
        series = [(r["step"], r["loss"][m]) for r in train_log
                  if r["loss"][m] is not None and math.isfinite(r["loss"][m])]
        for i in range(window, len(series)):
            med = _median(v for _, v in series[i - window:i])
            step, v = series[i]
            if v > factor * med:
                out[m][step] = (v, med)
    return out


def classify_drop(acc_now: list[float], prev_frontier: int,
                  floor: float = FLICKER_FLOOR) -> tuple[str, float, int]:
    """("flicker" | "collapse", min accuracy over positions 1..prev_frontier now, its
    position). Flicker: all of them still >= floor; collapse: some fell below it."""
    window = acc_now[:prev_frontier]
    worst = min(range(len(window)), key=lambda i: window[i])
    kind = "flicker" if window[worst] >= floor else "collapse"
    return kind, window[worst], worst + 1


def instability_rows(jobs: list[dict], n_last: int = N_LAST, drop_min: int = DROP_MIN,
                     floor: float = FLICKER_FLOOR, lookback: int = SPIKE_LOOKBACK) -> list[dict]:
    """One row per drop of the 0.99-frontier by >= drop_min positions from the previous
    evaluation, at each of a member's last n_last evaluations."""
    rows = []
    for job in jobs:
        spikes = loss_spikes(job["train_log"], len(job["members"]))
        for m in job["members"]:
            hist = member_history(job, m["index"])
            start = max(1, len(hist) - n_last)
            for i in range(start, len(hist)):
                prev, now = hist[i - 1], hist[i]
                f_prev, f_now = prev["frontier"][K99], now["frontier"][K99]
                if f_prev - f_now < drop_min:
                    continue
                kind, worst_acc, worst_pos = classify_drop(now["acc"], f_prev, floor)
                near = sorted(s for s in spikes[m["index"]] if now["step"] - lookback < s <= now["step"])
                nxt = hist[i + 1]["frontier"][K99] if i + 1 < len(hist) else ""
                rows.append({
                    **member_key(job, m), "prev_step": prev["step"], "step": now["step"],
                    "frontier_prev": f_prev, "frontier": f_now, "drop": f_prev - f_now,
                    "frontier_next": nxt, "kind": kind,
                    "min_acc_up_to_prev_frontier": worst_acc, "min_acc_position": worst_pos,
                    "n_below_0.99_up_to_prev_frontier": sum(a < 0.99 for a in now["acc"][:f_prev]),
                    "loss_spike": bool(near),
                    "spike_steps": " ".join(str(s) for s in near),
                    "spike_loss_over_median": " ".join(
                        f"{spikes[m['index']][s][0] / spikes[m['index']][s][1]:.2f}" for s in near),
                })
    return rows


def instability_counts(drops: list[dict], jobs: list[dict]) -> list[dict]:
    """Per (tag, depth): drops by kind and how many of each coincide with a loss spike."""
    out = []
    for job in jobs:
        ds = [d for d in drops if d["tag"] == job["tag"] and d["depth"] == job["depth"]]
        row = {"tag": job["tag"], "depth": job["depth"], "members": len(job["members"]),
               "drops": len(ds)}
        for kind in ("flicker", "collapse"):
            k = [d for d in ds if d["kind"] == kind]
            row[kind] = len(k)
            row[f"{kind}_with_spike"] = sum(d["loss_spike"] for d in k)
        n_spikes = sum(len(v) for v in loss_spikes(job["train_log"], len(job["members"])).values())
        row["loss_spikes_total"] = n_spikes
        out.append(row)
    return out


# --- step 2: S3 sign / rotation decomposition ------------------------------------------


def decomposed_metrics(model, tokens: torch.Tensor, targets: torch.Tensor, bos: int,
                       chunk_size: int, device) -> dict[str, torch.Tensor]:
    """Per-position accuracy of every member, split for S3 into (r, s) = (rotation, sign).

    Returns CPU float64 (M, n_pos) tensors: element (as per_position_metrics), sign,
    rotation, rotation_given_sign (rotation accuracy among sequences whose predicted sign
    is correct; NaN where there are none) and sign_correct_count.
    """
    from .group import s3_rotation, s3_sign

    rot, sgn = s3_rotation.to(device), s3_sign.to(device)
    M, (N, n_pos) = model.n_members, tokens.shape
    sums = {k: torch.zeros(M, n_pos, dtype=torch.float64, device=device)
            for k in ("element", "sign", "rotation", "both", "near_tie")}
    for logits, yy in iter_eval_logits(model, tokens, targets, bos, chunk_size, device):
        pred = logits.argmax(-1)
        s_ok, r_ok = sgn[pred] == sgn[yy], rot[pred] == rot[yy]
        sums["element"] += (pred == yy).sum(1, dtype=torch.float64)
        sums["sign"] += s_ok.sum(1, dtype=torch.float64)
        sums["rotation"] += r_ok.sum(1, dtype=torch.float64)
        sums["both"] += (s_ok & r_ok).sum(1, dtype=torch.float64)
        top2 = logits.topk(2, dim=-1).values
        sums["near_tie"] += (top2[..., 0] - top2[..., 1] < NEAR_TIE).sum(1, dtype=torch.float64)
    out = {k: (sums[k] / N).cpu() for k in ("element", "sign", "rotation")}
    out["rotation_given_sign"] = (sums["both"] / sums["sign"]).cpu()  # 0/0 -> NaN
    out["sign_correct_count"] = sums["sign"].cpu()
    out["near_tie_count"] = sums["near_tie"].cpu()
    return out


class _Single(torch.nn.Module):
    """A reference Transformer seen as a one-member stack, for iter_eval_logits."""
    n_members = 1

    def __init__(self, ref):
        super().__init__()
        self.ref = ref

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.ref(tokens[0]).unsqueeze(0)


def _load_eval_set(path: Path) -> dict[str, torch.Tensor]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    return {"tokens": data["tokens"], "targets": data["targets"], "meta": data.get("meta")}


def _as_lists(t: torch.Tensor) -> list[list[float | None]]:
    return [[None if math.isnan(x) else x for x in row] for row in t.tolist()]


def decompose_s3_job(job_dir: Path, data_dir: Path, device, n_last: int = N_LAST,
                     long_chunk_size: int = 500, log=print) -> dict[str, Any]:
    """Step 2b for one S3 job: decomposed accuracy at each of the last n_last weight
    checkpoints on eval_set_S3.pt, and at the final one also on eval_long_set_S3.pt.

    Uses the stacked model and the same evaluation loop as training, so element accuracy
    must reproduce metrics.jsonl (and final_long_eval.json); the largest differences are
    returned in result["checks"] for assert_checks (so a failed check keeps the data). The long
    set runs in chunks of long_chunk_size (2,000 sequences of 257 tokens for 12 members
    would not fit in an L4's memory), so its check is reported only. As a cross-check of
    unstack(), each member's reference model is also scored at the final checkpoint
    (reported, not asserted: its explicit softmax rounds differently from SDPA).
    """
    from .config import JobConfig
    from .model import build_model

    job = load_job_dir(Path(job_dir))
    if job["group"] != "S3":
        raise ValueError(f"{job_dir} is a {job['group']} job; the decomposition is for S3")
    cfg = JobConfig.from_dict(job["config"])
    ec, bos = cfg.eval, 6
    model = build_model(cfg, device, init=False)
    eval_set = _load_eval_set(Path(data_dir) / "eval_set_S3.pt")
    long_set = _load_eval_set(Path(data_dir) / "eval_long_set_S3.pt")
    assert eval_set["tokens"].shape == (ec.n_eval, cfg.max_len)
    logged = {(r["member"], r["step"]): r["acc"] for r in job["metrics"]}
    steps = last_steps(member_history(job, 0), n_last)

    result: dict[str, Any] = {"tag": job["tag"], "depth": job["depth"], "steps": steps,
                              "members": job["members"], "by_step": {}, "checks": {}}
    max_diff, flips, entries, ties_there = 0.0, 0, 0, 0
    for step in steps:
        state, meta = load_weights(Path(job_dir) / "weights" / f"step_{step:06d}.safetensors")
        assert meta["step"] == step
        model.load_state_dict(state)
        res = decomposed_metrics(model, eval_set["tokens"], eval_set["targets"], bos,
                                 ec.chunk_size, device)
        logged_acc = torch.tensor([logged[(m["index"], step)] for m in job["members"]],
                                  dtype=torch.float64)
        delta = (res["element"] - logged_acc).abs()
        diff = float(delta.max())
        max_diff = max(max_diff, diff)
        differs = delta > 1e-9
        flips += int(torch.round(delta * ec.n_eval).sum())
        entries += int(differs.sum())
        ties_there += int(res["near_tie_count"][differs].sum())
        result["by_step"][str(step)] = {k: _as_lists(res[k]) for k in S3_METRICS}
        log(f"[{job['tag']}/depth{job['depth']}] step {step}: max |element acc - metrics| = {diff:.2e}")
    result["checks"]["element_vs_metrics_max_abs_diff"] = max_diff
    # Where they differ: how many (member, step, position) entries, the net number of
    # sequences that changed, and the near-tie predictions at those entries.
    result["checks"]["element_vs_metrics_entries_differing"] = entries
    result["checks"]["element_vs_metrics_sequences_differing"] = flips
    result["checks"]["near_ties_at_differing_entries"] = ties_there
    result["checks"]["entries_total"] = len(steps) * len(job["members"]) * cfg.max_len

    # Final checkpoint (the model still holds it): the long evaluation set, to 2 x L_max.
    res = decomposed_metrics(model, long_set["tokens"], long_set["targets"], bos,
                             long_chunk_size, device)
    result["long"] = {"step": steps[-1], "length": int(long_set["tokens"].shape[1]),
                      "n_seqs": int(long_set["tokens"].shape[0]),
                      **{k: _as_lists(res[k]) for k in S3_METRICS}}
    fle = json.loads((Path(job_dir) / "final_long_eval.json").read_text())
    assert fle["step"] == steps[-1]
    logged_long = torch.tensor([mm["acc"] for mm in sorted(fle["members"], key=lambda x: x["member"])],
                               dtype=torch.float64)
    long_diff = float((res["element"] - logged_long).abs().max())
    result["checks"]["long_element_vs_final_long_eval_max_abs_diff"] = long_diff

    # unstack() cross-check at the final checkpoint, on the main evaluation set.
    ref_diffs = []
    for m in job["members"]:
        single = _Single(unstack(model, m["index"]))
        r = decomposed_metrics(single, eval_set["tokens"], eval_set["targets"], bos,
                               ec.chunk_size, device)
        stacked = torch.tensor(result["by_step"][str(steps[-1])]["element"][m["index"]],
                               dtype=torch.float64)
        ref_diffs.append(float((r["element"][0] - stacked).abs().max()))
    result["checks"]["unstacked_vs_stacked_max_abs_diff"] = max(ref_diffs)
    log(f"[{job['tag']}/depth{job['depth']}] checks: {result['checks']}")
    return result


def assert_checks(result: dict, tol: float = 1e-6) -> None:
    """Element accuracy of decompose_s3_job must reproduce metrics.jsonl within tol."""
    diff = result["checks"]["element_vs_metrics_max_abs_diff"]
    if diff > tol:
        raise AssertionError(f"{result['tag']}/depth{result['depth']}: element accuracy "
                             f"differs from metrics.jsonl by {diff:.2e} > {tol}")


def s3_member_rows(raw: list[dict], ec_thresholds: float = 0.99) -> list[dict]:
    """Step 2d: one row per S3 member from decompose_s3_job outputs."""
    rows = []
    for job in raw:
        steps = [str(s) for s in job["steps"]]
        final = steps[-1]
        for m in job["members"]:
            i, L = m["index"], m["L"]
            row = {"tag": job["tag"], "group": "S3", "depth": job["depth"], "L": L,
                   "seed": m["seed"], "member": i, "first_step": int(steps[0]),
                   "last_step": int(final)}
            for kind in ("element", "sign", "rotation"):
                fs = [frontier(job["by_step"][s][kind][i], L, ec_thresholds) for s in steps]
                row[f"{kind}_f99_final"] = fs[-1]
                row[f"{kind}_f99_median"] = _median(fs)
                row[f"{kind}_f99_max"] = max(fs)
            f_el = row["element_f99_final"]
            fin = job["by_step"][final]
            longd = job["long"]
            for kind in ("sign", "rotation", "rotation_given_sign"):
                past = [x for x in fin[kind][i][f_el:L] if x is not None]
                beyond = [x for x in longd[kind][i][L:] if x is not None]
                row[f"{kind}_mean_past_frontier_to_L"] = round(sum(past) / len(past), 4) if past else ""
                row[f"{kind}_mean_L+1_to_{longd['length']}"] = (
                    round(sum(beyond) / len(beyond), 4) if beyond else "")
            row["sign_min_acc_to_L"] = round(min(fin["sign"][i][:L]), 4)
            rows.append(row)
    order = {"S3": 0}
    return sorted(rows, key=lambda r: (order.get(r["tag"], 1), r["tag"], r["depth"], r["L"], r["seed"]))


# --- writing -----------------------------------------------------------------------


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with atomic_path(path) as tmp, open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def pick_unstable(rows: list[dict], n: int = 6, must_have: tuple[str, ...] = ("A5", "S3")
                  ) -> list[dict]:
    """The n members with the largest 0.99-frontier range, with at least one of each tag
    in must_have: a missing tag's best member replaces the lowest-ranked pick whose tag
    appears more than once."""
    ranked = sorted(rows, key=lambda r: (-r["f99_range"], r["tag"], r["depth"], r["L"], r["seed"]))
    picked = ranked[:n]
    for tag in must_have:
        best = next((r for r in ranked if r["tag"] == tag), None)
        if best is None or best in picked:
            continue
        tags = [r["tag"] for r in picked]
        j = max(i for i, t in enumerate(tags) if tags.count(t) > 1)
        picked[j] = best
    return sorted(picked, key=lambda r: (-r["f99_range"], r["tag"], r["depth"], r["L"], r["seed"]))


def write_analysis(sweep_dir: Path, out_dir: Path, raw_s3: list[dict] | None,
                   n_last: int = N_LAST) -> list[str]:
    """Write every step-1 and step-2d output under out_dir; return a printable report."""
    sweep_dir, out_dir = Path(sweep_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = load_sweep(sweep_dir)
    report: list[str] = []

    robust = robust_rows(jobs, n_last)
    means = robust_means(robust)
    write_csv(robust, out_dir / "frontier_robust.csv")
    write_csv(means, out_dir / "frontier_robust_means.csv")
    report.append(f"1a. robust frontier statistics over the last {n_last} evaluations "
                  f"({len(robust)} members): frontier_robust.csv, frontier_robust_means.csv")

    drops = instability_rows(jobs, n_last)
    counts = instability_counts(drops, jobs)
    write_csv(drops, out_dir / "instability.csv")
    write_csv(counts, out_dir / "instability_counts.csv")
    report.append(f"1b. {len(drops)} drops of >= {DROP_MIN} positions: instability.csv, "
                  "instability_counts.csv")

    by_key = {(j["tag"], j["depth"]): j for j in jobs}
    for r in pick_unstable(robust):
        job = by_key[(r["tag"], r["depth"])]
        name = f"instability_{r['tag']}_d{r['depth']}_L{r['L']}_s{r['seed']}.png"
        plot_instability(job, r["member"], out_dir / name, n_last,
                         [d for d in drops if d["tag"] == r["tag"] and d["depth"] == r["depth"]
                          and d["member"] == r["member"]])
        report.append(f"1c. {name} (0.99-frontier range {r['f99_range']})")

    if raw_s3:
        s3 = s3_member_rows(raw_s3)
        write_csv(s3, out_dir / "s3_decomposition.csv")
        report.append(f"2d. s3_decomposition.csv ({len(s3)} members)")
        for job in raw_s3:
            if job["tag"] == "S3":
                name = f"s3_by_position_d{job['depth']}.png"
                plot_s3_by_position(job, out_dir / name)
                report.append(f"2d. {name}")
        atomic_write_json(out_dir / "s3_checks.json",
                          [{"tag": j["tag"], "depth": j["depth"], **j["checks"]} for j in raw_s3])
    atomic_write_text(out_dir / "README.txt", "\n".join(report) + "\n")
    return report


# --- plots -------------------------------------------------------------------------

# Reference palette (light mode): categorical slots in fixed order, and the blue ramp
# (steps 250..700) as an ordinal scale for the 10 evaluations, oldest lightest.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BLUE_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
             "#1757ac", "#0f4a96", "#0e3d7e"]
CRITICAL = "#ec4647"
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=10.5, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def plot_instability(job: dict, index: int, path: Path, n_last: int, drops: list[dict]) -> None:
    """Top: per-position accuracy at each of the last n_last evaluations (full range and a
    zoom near 0.99). Below, on one step axis: train loss, then the 0.99-frontier."""
    plt = _plt()
    from matplotlib.ticker import MaxNLocator

    m = next(mm for mm in job["members"] if mm["index"] == index)
    L = m["L"]
    hist = member_history(job, index)
    tail = hist[-n_last:]
    window = hist[-(n_last + 1):]  # include the evaluation before the window, for drops
    t0, t1 = window[0]["step"], window[-1]["step"]
    colors = BLUE_RAMP[-len(tail):] if len(tail) <= len(BLUE_RAMP) else [BLUE_RAMP[-1]] * len(tail)

    fig = plt.figure(figsize=(11, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 0.8, 0.8], width_ratios=[1.6, 1],
                          hspace=0.5, wspace=0.18)
    ax_full, ax_zoom = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_loss = fig.add_subplot(gs[1, :])
    ax_f = fig.add_subplot(gs[2, :], sharex=ax_loss)

    fmax = max(r["frontier"][K99] for r in window)
    zoom_to = min(L, max(fmax + 4, 8))
    pos = list(range(1, L + 1))
    for r, c in zip(tail, colors):
        acc = r["acc"][:L]
        ax_full.plot(pos, acc, color=c, linewidth=1.3)
        ax_zoom.plot(pos[:zoom_to], acc[:zoom_to], color=c, linewidth=1.3, marker="o",
                     markersize=3)
    for ax in (ax_full, ax_zoom):
        ax.axhline(0.99, color=TEXT_2, linewidth=1, linestyle="--")
    ax_full.axhline(0.97, color=REF, linewidth=0.8, linestyle=":")
    ax_zoom.axhline(0.97, color=REF, linewidth=0.8, linestyle=":")
    ax_full.text(L, 0.99, " 0.99", color=TEXT_2, fontsize=8, va="bottom", ha="right")
    ax_zoom.text(zoom_to, 0.99, "0.99 ", color=TEXT_2, fontsize=8, va="bottom", ha="right")
    ax_zoom.text(zoom_to, 0.97, "0.97 ", color=TEXT_2, fontsize=8, va="bottom", ha="right")
    ax_full.set_ylim(-0.02, 1.02)
    ax_full.set_xlim(0.5, L + 0.5)
    lo = min(min(r["acc"][:zoom_to]) for r in tail)
    ax_zoom.set_ylim(max(0.9, lo - 0.005) if lo > 0.9 else 0.9, 1.002)
    ax_zoom.set_xlim(0.5, zoom_to + 0.5)
    ax_zoom.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style(ax_full, f"Per-position accuracy, last {len(tail)} evaluations (positions 1 to L = {L})",
           "position", "accuracy")
    _style(ax_zoom, "Zoom near the threshold", "position", "accuracy")
    # Legend: first and last evaluation only (the ramp runs light -> dark with step).
    from matplotlib.lines import Line2D
    ax_full.legend(handles=[Line2D([], [], color=colors[0], label=f"step {tail[0]['step']:,}"),
                            Line2D([], [], color=colors[-1], label=f"step {tail[-1]['step']:,}")],
                   frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT)

    logs = [r for r in job["train_log"] if t0 - 2000 <= r["step"] <= t1]
    ax_loss.plot([r["step"] for r in logs], [r["loss"][index] for r in logs], color=SERIES[0],
                 linewidth=1.5, marker="o", markersize=3)
    spikes = loss_spikes(job["train_log"], len(job["members"]))[index]
    sp = [(s, v) for s, (v, _) in spikes.items() if t0 - 2000 <= s <= t1]
    if sp:
        ax_loss.scatter(*zip(*sp), s=60, facecolors="none", edgecolors=CRITICAL, linewidths=1.6,
                        zorder=3, label="loss spike (> 2x median of previous 10)")
        ax_loss.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)
    _style(ax_loss, "Train loss (mean over each 500 steps)", "", "loss")

    ax_f.step([r["step"] for r in window], [r["frontier"][K99] for r in window], where="post",
              color=SERIES[1], linewidth=2)
    ax_f.plot([r["step"] for r in window], [r["frontier"][K99] for r in window], "o",
              color=SERIES[1], markersize=4)
    for d in drops:
        ax_f.annotate(d["kind"], (d["step"], d["frontier"]), textcoords="offset points",
                      xytext=(0, -13), ha="center", fontsize=7.5, color=TEXT_2)
        for ax in (ax_loss, ax_f):
            ax.axvline(d["step"], color=REF, linewidth=0.8, linestyle=":", zorder=0)
    ax_f.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_f.set_ylim(bottom=-0.5)
    _style(ax_f, "0.99-frontier at each evaluation (dotted lines: drops of 3 or more)", "step",
           "frontier")
    ax_f.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.suptitle(f"{job['tag']}  depth {job['depth']}  L = {L}  seed {m['seed']}", x=0.06,
                 ha="left", color=TEXT, fontsize=12.5)
    with atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=130, bbox_inches="tight", format="png")
    plt.close(fig)


def plot_s3_by_position(job: dict, path: Path) -> None:
    """Final checkpoint, long evaluation set: element, sign and rotation accuracy per
    position, one panel per training length, seed 0, chance levels and L marked."""
    plt = _plt()

    members = sorted((m for m in job["members"] if m["seed"] == 0), key=lambda m: m["L"])
    longd = job["long"]
    n = len(members)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6), sharey=True, squeeze=False)
    series = [("element", "element", SERIES[0], 1 / 6), ("sign", "sign", SERIES[1], 1 / 2),
              ("rotation", "rotation", SERIES[2], 1 / 3)]
    pos = list(range(1, longd["length"] + 1))
    for ax, m in zip(axes[0], members):
        for key, label, color, chance in series:
            ax.plot(pos, longd[key][m["index"]], color=color, linewidth=1.3, label=label)
            ax.axhline(chance, color=color, linewidth=0.9, linestyle=":", alpha=0.9)
        ax.axvline(m["L"], color=TEXT_2, linewidth=1, linestyle="--")
        ax.text(m["L"], 1.03, f" L = {m['L']}", color=TEXT_2, fontsize=8, ha="left", va="bottom")
        ax.set_ylim(-0.02, 1.08)
        ax.set_xlim(0, longd["length"] + 1)
        _style(ax, f"L = {m['L']}", "position", "accuracy" if ax is axes[0][0] else "")
    for key, label, color, chance in series:  # chance labels at the right edge
        axes[0][-1].text(longd["length"], chance + 0.015, f"{label} chance {chance:.2f}",
                         color=TEXT_2, fontsize=7.5, ha="right", va="bottom",
                         bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.85))
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right", labelcolor=TEXT)
    fig.suptitle(f"S3 depth {job['depth']}, seed 0, step {longd['step']:,}: accuracy by "
                 f"position on {longd['n_seqs']:,} sequences of length {longd['length']} "
                 "(dotted: chance)", x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    with atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=130, bbox_inches="tight", format="png")
    plt.close(fig)
