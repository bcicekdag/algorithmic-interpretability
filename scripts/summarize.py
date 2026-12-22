"""Frontier table and plots from a downloaded sweep.

    python scripts/summarize.py results/sweep            # -> results/sweep/summary/

Writes frontier_table.csv, frontier_vs_depth.png, frontier_over_training.png,
accuracy_by_position.png, and, if the strict-fp32 precision-check jobs are present,
precision_check.csv, precision_check.png and a TF32-vs-strict comparison on stdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator  # noqa: E402

from a5frontier.evaluate import plateau_status, threshold_key  # noqa: E402

# Reference categorical palette (light mode), slots in fixed order: one per training length.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
K99 = threshold_key(0.99)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []


def load_jobs(sweep_dir: Path) -> list[dict]:
    """One record per job directory: tag (A5, S3, S3_strict_fp32), depth, config, metrics."""
    jobs = []
    for job_json in sorted(sweep_dir.glob("*/depth*/job.json")):
        d = job_json.parent
        info = json.loads(job_json.read_text())
        long_eval = d / "final_long_eval.json"
        jobs.append({
            "tag": d.parent.name, "group": info["group"], "depth": info["depth"],
            "max_len": info["max_len"], "members": info["members"], "config": info["config"],
            "metrics": read_jsonl(d / "metrics.jsonl"),
            "summary": json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None,
            "long_eval": json.loads(long_eval.read_text()) if long_eval.exists() else None,
        })
    return jobs


def member_rows(jobs: list[dict]) -> list[dict]:
    rows = []
    for job in jobs:
        ec = job["config"]["eval"]
        for m in job["members"]:
            hist = sorted((r for r in job["metrics"] if r["member"] == m["index"]),
                          key=lambda r: r["step"])
            if not hist:
                continue
            status, last_change = plateau_status(
                [(r["step"], r["frontier"][K99], r["mean_acc_in_range"]) for r in hist],
                ec["plateau_window"], ec["plateau_acc_tol"])
            last = hist[-1]
            rows.append({
                "tag": job["tag"], "group": job["group"], "depth": job["depth"], "L": m["L"],
                "seed": m["seed"], "member": m["index"], "final_step": last["step"],
                **{f"frontier_{k}": v for k, v in last["frontier"].items()},
                "mean_acc_in_range": last["mean_acc_in_range"], "plateau": status,
                "frontier_last_changed_step": last_change,
                "_history": hist,
            })
    return rows


def write_table(rows: list[dict], path: Path) -> None:
    cols = [c for c in rows[0] if not c.startswith("_")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["tag"], r["depth"], r["L"], r["seed"])):
            w.writerow(r)


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def length_colors(tags_rows: list[dict]) -> dict[int, str]:
    lens = sorted({r["L"] for r in tags_rows})
    return {L: SERIES[i] for i, L in enumerate(lens)}


def main_tags(rows: list[dict]) -> list[str]:
    return [t for t in ("A5", "S3") if any(r["tag"] == t for r in rows)] + sorted(
        {r["tag"] for r in rows if not r["tag"].endswith(STRICT_SUFFIX)} - {"A5", "S3"})


def plot_frontier_vs_depth(rows: list[dict], path: Path) -> None:
    tags = main_tags(rows)
    fig, axes = plt.subplots(1, len(tags), figsize=(5.2 * len(tags), 4.2), squeeze=False)
    for ax, tag in zip(axes[0], tags):
        mine = [r for r in rows if r["tag"] == tag]
        colors = length_colors(mine)
        depths = sorted({r["depth"] for r in mine})
        dd = [depths[0] - 0.15, depths[-1] + 0.15]
        for k, ls in ((2, "--"), (3, ":")):
            xs = [d for d in range(1, max(depths) + 1)]
            ax.plot(xs, [k ** d for d in xs], ls, color=REF, linewidth=1.5, zorder=1)
            ax.annotate(f"k = {k}", (xs[-1], k ** xs[-1]), xytext=(6, 0),
                        textcoords="offset points", color=TEXT_2, fontsize=9, va="center")
        n_L = len(colors)
        for i, (L, c) in enumerate(colors.items()):
            off = (i - (n_L - 1) / 2) * 0.06  # dodge so the ranges do not overlap
            xs, mean, lo, hi = [], [], [], []
            for d in depths:
                v = [r[f"frontier_{K99}"] for r in mine if r["depth"] == d and r["L"] == L]
                if v:
                    xs.append(d + off)
                    mean.append(sum(v) / len(v))
                    lo.append(min(v))
                    hi.append(max(v))
            ax.vlines(xs, lo, hi, color=c, linewidth=2, zorder=2)
            ax.plot(xs, mean, "-o", color=c, linewidth=2, markersize=7, label=f"L = {L}",
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.axhline(L, color=c, linewidth=0.8, alpha=0.35, zorder=0)
        # Symmetric log keeps a frontier of 0 on the axis; ticks at 0 and powers of 2.
        ax.set_yscale("symlog", base=2, linthresh=1, linscale=0.5)
        top = max([r["L"] for r in mine] + [3 ** max(depths)])
        ax.set_ylim(-0.1, top * 1.3)
        ax.yaxis.set_major_locator(FixedLocator([0] + [2 ** i for i in range(top.bit_length())]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xticks(depths)
        ax.set_xlim(dd[0] - 0.2, dd[1] + 0.5)
        style(ax, f"{tag}: 0.99-frontier by depth", "depth (layers)",
              "0.99-frontier (positions, log scale)")
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.01, "Mean over seeds (dots) and range (bars); faint lines mark each L "
             "(the cap); dashed/dotted: k^d.", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _facets(rows: list[dict]):
    tags = main_tags(rows)
    depths = sorted({r["depth"] for r in rows})
    fig, axes = plt.subplots(len(tags), len(depths), figsize=(4.2 * len(depths), 3.4 * len(tags)),
                             squeeze=False)
    return tags, depths, fig, axes


def plot_frontier_over_training(rows: list[dict], path: Path) -> None:
    tags, depths, fig, axes = _facets(rows)
    for i, tag in enumerate(tags):
        colors = length_colors([r for r in rows if r["tag"] == tag])
        for j, d in enumerate(depths):
            ax = axes[i][j]
            for r in rows:
                if r["tag"] != tag or r["depth"] != d:
                    continue
                h = r["_history"]
                ax.plot([x["step"] for x in h], [x["frontier"][K99] for x in h], "-",
                        color=colors[r["L"]], linewidth=1.5, alpha=0.85, drawstyle="steps-post",
                        label=f"L = {r['L']}" if r["seed"] == min(
                            s["seed"] for s in rows if s["tag"] == tag and s["L"] == r["L"]) else None)
            style(ax, f"{tag}, depth {d}", "step", "0.99-frontier")
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if j == 0:
                ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.005, "One line per member (seeds share their L's color).",
             color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_accuracy_by_position(jobs: list[dict], rows: list[dict], path: Path) -> None:
    tags, depths, fig, axes = _facets(rows)
    for i, tag in enumerate(tags):
        colors = length_colors([r for r in rows if r["tag"] == tag])
        for j, d in enumerate(depths):
            ax = axes[i][j]
            job = next((jb for jb in jobs if jb["tag"] == tag and jb["depth"] == d), None)
            if job is None or job["long_eval"] is None:
                ax.set_visible(False)
                continue
            seen = set()
            for m in job["long_eval"]["members"]:
                c = colors[m["L"]]
                ax.plot(range(1, len(m["acc"]) + 1), m["acc"], "-", color=c, linewidth=1.2,
                        alpha=0.85, label=None if m["L"] in seen else f"L = {m['L']}")
                if m["L"] not in seen:
                    ax.axvline(m["L"], color=c, linewidth=1, linestyle="--", alpha=0.7)
                seen.add(m["L"])
            ax.set_ylim(-0.02, 1.02)
            style(ax, f"{tag}, depth {d}", "position", "accuracy (long eval)")
            if j == 0:
                ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper right")
    fig.text(0.01, 0.005, "Final per-position accuracy on sequences of twice L_max; dashed "
             "lines mark each training length L.", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


STRICT_SUFFIX = "_strict_fp32"


def precision_records(rows: list[dict]) -> list[dict]:
    """One record per strict-fp32 member, paired with the TF32 member of the same group,
    depth, L and seed. `tf32_seed_spread` is max - min of the final 0.99-frontier across
    the TF32 seeds at that (depth, L)."""
    recs = []
    for r in rows:
        if not r["tag"].endswith(STRICT_SUFFIX):
            continue
        base = r["tag"][: -len(STRICT_SUFFIX)]
        tf32 = [t for t in rows if t["tag"] == base and t["depth"] == r["depth"] and t["L"] == r["L"]]
        twin = next((t for t in tf32 if t["seed"] == r["seed"]), None)
        if twin is None:
            continue
        seeds = [t[f"frontier_{K99}"] for t in sorted(tf32, key=lambda t: t["seed"])]
        fa = {x["step"]: x["frontier"][K99] for x in twin["_history"]}
        gap = max((abs(x["frontier"][K99] - fa[x["step"]]) for x in r["_history"]
                   if x["step"] in fa), default=0)
        recs.append({
            "group": base, "depth": r["depth"], "L": r["L"], "seed": r["seed"],
            "frontier_0.99_tf32": twin[f"frontier_{K99}"],
            "frontier_0.99_strict": r[f"frontier_{K99}"],
            "difference_strict_minus_tf32": r[f"frontier_{K99}"] - twin[f"frontier_{K99}"],
            "plateau_tf32": twin["plateau"], "plateau_strict": r["plateau"],
            "tf32_frontiers_by_seed": " ".join(map(str, seeds)),
            "tf32_seed_spread": max(seeds) - min(seeds),
            "largest_gap_during_training": gap,
            "_tf32": twin, "_strict": r,
        })
    return sorted(recs, key=lambda x: (x["group"], x["depth"], x["L"], x["seed"]))


def write_precision_csv(recs: list[dict], path: Path) -> None:
    cols = [c for c in recs[0] if not c.startswith("_")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)


def plot_precision_check(recs: list[dict], path: Path) -> None:
    depths = sorted({x["depth"] for x in recs})
    colors = {L: SERIES[i] for i, L in enumerate(sorted({x["L"] for x in recs}))}
    fig, axes = plt.subplots(1, len(depths), figsize=(4.4 * len(depths), 3.6), squeeze=False)
    for ax, d in zip(axes[0], depths):
        for x in (x for x in recs if x["depth"] == d):
            c = colors[x["L"]]
            for key, ls, lw, label in (("_tf32", "-", 1.5, f"L = {x['L']}"), ("_strict", ":", 2.2, None)):
                h = x[key]["_history"]
                ax.plot([e["step"] for e in h], [e["frontier"][K99] for e in h], ls, color=c,
                        linewidth=lw, alpha=0.9, drawstyle="steps-post", label=label)
        group = recs[0]["group"]
        style(ax, f"{group} depth {d}, seed {recs[0]['seed']}", "step", "0.99-frontier")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.01, "Solid: TF32 matmuls. Dotted: strict fp32. Same init and data stream.",
             color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def precision_report(recs: list[dict]) -> list[str]:
    mean_abs = sum(abs(x["difference_strict_minus_tf32"]) for x in recs) / len(recs)
    mean_spread = sum(x["tf32_seed_spread"] for x in recs) / len(recs)
    mean_signed = sum(x["difference_strict_minus_tf32"] for x in recs) / len(recs)
    lines = [f"{'depth':>5} {'L':>4}  TF32  strict  diff  TF32 seeds   spread  plateau (TF32/strict)"]
    for x in recs:
        lines.append(f"{x['depth']:>5} {x['L']:>4}  {x['frontier_0.99_tf32']:>4}  "
                     f"{x['frontier_0.99_strict']:>6}  {x['difference_strict_minus_tf32']:>+4}  "
                     f"{x['tf32_frontiers_by_seed']:<11}  {x['tf32_seed_spread']:>6}  "
                     f"{x['plateau_tf32']}/{x['plateau_strict']}")
    lines.append(f"mean |strict - TF32| = {mean_abs:.2f} positions vs mean spread across the "
                 f"{len(recs[0]['tf32_frontiers_by_seed'].split())} TF32 seeds = {mean_spread:.2f} "
                 f"(mean signed difference {mean_signed:+.2f})")
    beats = [x for x in recs if x["difference_strict_minus_tf32"] > x["tf32_seed_spread"]]
    if beats:
        lines.append("strict fp32 beats TF32 by more than the TF32 seed spread at: " + ", ".join(
            f"(depth {x['depth']}, L {x['L']}: +{x['difference_strict_minus_tf32']} vs spread "
            f"{x['tf32_seed_spread']})" for x in beats))
    else:
        lines.append("strict fp32 never beats TF32 by more than the TF32 seed spread")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sweep_dir", help="downloaded sweep, e.g. results/sweep")
    ap.add_argument("--out", help="output directory (default: <sweep_dir>/summary)")
    args = ap.parse_args(argv)
    sweep_dir = Path(args.sweep_dir)
    out = Path(args.out) if args.out else sweep_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)

    jobs = load_jobs(sweep_dir)
    rows = member_rows(jobs)
    if not rows:
        print(f"no metrics found under {sweep_dir}")
        return 1
    write_table(rows, out / "frontier_table.csv")
    plot_frontier_vs_depth(rows, out / "frontier_vs_depth.png")
    plot_frontier_over_training(rows, out / "frontier_over_training.png")
    plot_accuracy_by_position(jobs, rows, out / "accuracy_by_position.png")
    recs = precision_records(rows)
    if recs:
        write_precision_csv(recs, out / "precision_check.csv")
        plot_precision_check(recs, out / "precision_check.png")

    print(f"{len(rows)} members from {len(jobs)} jobs -> {out}")
    by = defaultdict(list)
    for r in rows:
        by[(r["tag"], r["depth"], r["L"])].append(r)
    print(f"{'job':<16}{'depth':>6}{'L':>5}  0.99-frontier by seed   plateau")
    for (tag, d, L), rs in sorted(by.items()):
        rs.sort(key=lambda r: r["seed"])
        print(f"{tag:<16}{d:>6}{L:>5}  {str([r[f'frontier_{K99}'] for r in rs]):<22}  "
              f"{[r['plateau'] for r in rs]}")
    rising = [r for r in rows if r["plateau"] == "rising"]
    if rising:
        print(f"\nRising (candidates for a longer run): {len(rising)}")
        for r in rising:
            print(f"  {r['tag']} d{r['depth']} L{r['L']} s{r['seed']} "
                  f"(frontier {r[f'frontier_{K99}']}, last changed at step "
                  f"{r['frontier_last_changed_step']})")
    if recs:
        print(f"\nPrecision check ({recs[0]['group']} seed {recs[0]['seed']}, final 0.99-frontier). "
              "Runs drift apart by float\nrounding even at equal precision, so judge differences "
              "against the seed spread:\n  " + "\n  ".join(precision_report(recs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
