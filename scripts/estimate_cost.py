"""Project the full sweep's time and cost from a downloaded pilot.

    python scripts/estimate_cost.py results/pilot --rate 3.95 --config configs/sweep.yaml

--rate is the GPU's price in USD per hour (look it up on Modal's pricing page for the
GPU in the config; it is not hard-coded here). Per job, projected hours =
sweep steps / pilot steps-per-sec, scaled by the pilot's wall-clock / training-time ratio
so evaluation and checkpoint overhead are included. Every job the config expands to is
counted, the strict-fp32 precision-check jobs too (their speed is measured from the
pilot's own precision-check jobs, which have the same 4 members).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from a5frontier.config import expand_job_configs, load_sweep

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pilot_dir", help="downloaded pilot, e.g. results/pilot")
    ap.add_argument("--rate", type=float, required=True, help="GPU price, USD per hour")
    ap.add_argument("--config", default=str(ROOT / "configs/sweep.yaml"))
    args = ap.parse_args(argv)

    cfg = load_sweep(args.config)
    total_h, longest_h, strict_h, lines = 0.0, 0.0, 0.0, []
    for job in expand_job_configs(cfg):
        path = Path(args.pilot_dir) / job.job_dir / "summary.json"
        if not path.exists():
            print(f"missing {path}; run and download the pilot first")
            return 1
        s = json.loads(path.read_text())
        sps, wall, train = s["steps_per_sec"], s["wall_clock_sec"], s["train_time_sec"]
        hours = job.train.steps / sps / 3600 * (wall / train)
        total_h += hours
        strict_h += hours if job.train.strict_fp32 else 0.0
        longest_h = max(longest_h, hours)
        flag = "  EXCEEDS the job timeout" if hours > cfg.modal.timeout_hours else ""
        lines.append(f"{job.job_name:<22} {len(job.members):>2} members  {s['gpu']:<22} {sps:8.2f} steps/s "
                     f"(overhead x{wall / train:.2f}) -> {hours:6.2f} h{flag}")
    print("\n".join(lines))
    print(f"\nfull sweep: {total_h:.2f} GPU-hours ({strict_h:.2f} of them precision check), "
          f"wall-clock ~{longest_h:.2f} h (the jobs run in parallel), "
          f"cost ~${total_h * args.rate:,.2f} at ${args.rate}/h "
          f"(precision check ~${strict_h * args.rate:,.2f})")
    if longest_h > cfg.modal.timeout_hours:
        print(f"WARNING: a job exceeds timeout_hours={cfg.modal.timeout_hours}; raise it in "
              f"configs/sweep.yaml (Modal allows up to 24 h)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
