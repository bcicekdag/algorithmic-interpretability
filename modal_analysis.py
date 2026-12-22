"""Modal wrapper for the post-hoc analysis of a finished sweep (no training).

    modal run modal_analysis.py --sweep sweep
    modal volume get a5-frontier runs/sweep/analysis results/sweep/analysis

1. `s3_decompose` (one L4 GPU, or an A10G when no L4 is free): for every S3 job, the sign / rotation decomposition at
   the last 10 weight checkpoints -> runs/<sweep>/analysis/raw/s3_<tag>_depth<d>.json.
2. `analysis_report` (CPU): robust frontier statistics, instability diagnosis, the S3
   tables and every plot -> runs/<sweep>/analysis/.
Existing run files are only read; everything new goes under runs/<sweep>/analysis/.
A separate app from modal_app.py so `modal run modal_app.py` keeps its single entrypoint.
"""

import modal

app = modal.App("a5-frontier-analysis")
vol = modal.Volume.from_name("a5-frontier")
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pyyaml", "safetensors", "matplotlib")
    .add_local_python_source("a5frontier")
)


# L4 first; A10G (same 24 GB, similar price) if no L4 is free: on 2026-12-22 the L4 queue
# held the job for 30 minutes without a container.
@app.function(image=image, gpu=["L4", "A10G"], volumes={VOL: vol}, timeout=3 * 60 * 60)
def s3_decompose(sweep: str) -> list[dict]:
    """Step 2b for every S3 job of the sweep, on this container's one GPU."""
    import json
    from pathlib import Path

    import torch

    from a5frontier.analysis import decompose_s3_job, load_sweep
    from a5frontier.checkpoint import atomic_write_json

    sweep_dir = Path(VOL) / "runs" / sweep
    raw_dir = sweep_dir / "analysis" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    checks = []
    for job in load_sweep(sweep_dir):
        if job["group"] != "S3":
            continue
        result = decompose_s3_job(job["dir"], Path(VOL), "cuda", log=lambda s: print(s, flush=True))
        result["device"] = torch.cuda.get_device_name(0)
        result["torch_version"] = torch.__version__
        atomic_write_json(raw_dir / f"s3_{job['tag']}_depth{job['depth']}.json", result)
        vol.commit()
        checks.append({"tag": result["tag"], "depth": result["depth"], **result["checks"]})
        print(json.dumps(checks[-1]), flush=True)
    return checks


@app.function(image=image, volumes={VOL: vol}, timeout=60 * 60)
def analysis_report(sweep: str) -> list[str]:
    """Step 1 and step 2d from the logs on the volume and the raw S3 results."""
    import json
    from pathlib import Path

    from a5frontier.analysis import write_analysis

    vol.reload()
    sweep_dir = Path(VOL) / "runs" / sweep
    raw = [json.loads(p.read_text())
           for p in sorted((sweep_dir / "analysis" / "raw").glob("s3_*_depth*.json"))]
    report = write_analysis(sweep_dir, sweep_dir / "analysis", raw)
    vol.commit()
    return report


@app.local_entrypoint()
def main(sweep: str = "sweep", skip_decompose: bool = False):
    from a5frontier.analysis import assert_checks

    checks = [] if skip_decompose else s3_decompose.remote(sweep)
    for line in analysis_report.remote(sweep):
        print(line)
    for c in checks:
        print(c)
    for c in checks:  # element accuracy must reproduce metrics.jsonl within 1e-6
        assert_checks({"tag": c["tag"], "depth": c["depth"], "checks": c})
    print(f"analysis written to runs/{sweep}/analysis/ on the volume")
