"""Local smoke run: train a tiny job on CPU (or MPS) and check every output file exists.

    python scripts/run_local.py                      # configs/local.yaml on CPU
    python scripts/run_local.py --device mps --out runs_local

Outputs mirror the Modal volume layout under --out (eval sets at the top, runs below).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from a5frontier.config import expand_job_configs, load_sweep
from a5frontier.train import train_job

ROOT = Path(__file__).resolve().parents[1]


def expected_files(root: Path, sweep_name: str, job) -> list[Path]:
    run = root / "runs" / sweep_name
    d = run / job.job_dir
    steps = sorted({0, job.train.steps,
                    *range(job.log.weights_every, job.train.steps + 1, job.log.weights_every)})
    files = [root / f"eval_set_{job.group}.pt", run / "sweep_config.yaml",
             d / "job.json", d / "train_log.jsonl", d / "metrics.jsonl",
             d / "state/latest.pt", d / "state/final.pt", d / "summary.json"]
    if job.eval.final_long_eval:
        files += [root / f"eval_long_set_{job.group}.pt", d / "final_long_eval.json"]
    files += [d / f"weights/step_{s:06d}.safetensors" for s in steps]
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/local.yaml"))
    ap.add_argument("--device", default="cpu", help="cpu or mps (or cuda)")
    ap.add_argument("--out", default=str(ROOT / "runs_local"))
    ap.add_argument("--fresh", action="store_true", help="delete this sweep's old run first")
    args = ap.parse_args(argv)

    cfg = load_sweep(args.config)
    root = Path(args.out)
    sweep_dir = root / "runs" / cfg.sweep_name
    if args.fresh and sweep_dir.exists():
        shutil.rmtree(sweep_dir)
    missing = []
    for job in expand_job_configs(cfg):
        summary = train_job(job.to_dict(), out_dir=sweep_dir / job.job_dir, data_dir=root,
                            sweep_dir=sweep_dir, device=args.device)
        print(json.dumps({k: summary[k] for k in ("job_name", "gpu", "compile_mode",
                                                  "steps_per_sec", "wall_clock_sec")}))
        for m in summary["members"]:
            print(f"  member {m['member']} L={m['L']} seed={m['seed']} "
                  f"frontier={m['frontier']} plateau={m['plateau']}")
        missing += [p for p in expected_files(root, cfg.sweep_name, job) if not p.exists()]
    if missing:
        print("MISSING OUTPUT FILES:\n  " + "\n  ".join(map(str, missing)))
        return 1
    print(f"OK: every output file written under {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
