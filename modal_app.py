"""Modal wrapper: one GPU container per (group, depth) job, all writing to one Volume.

    modal run modal_app.py --config configs/pilot.yaml                 # pilot
    modal run --detach modal_app.py --config configs/sweep.yaml        # full sweep
    modal run modal_app.py --config configs/pilot.yaml --only S3_depth1 --stop-after 2500

`--only` takes comma-separated job names (A5_depth1, ..., S3_strict_fp32_depth3).
`--stop-after N` makes each selected job return after step N, as if it were killed;
rerunning without it resumes from the last full checkpoint (pilot acceptance check).
GPU type, timeout and retries come from the config's `modal` section.
"""

import modal

app = modal.App("a5-frontier")
vol = modal.Volume.from_name("a5-frontier", create_if_missing=True)
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pyyaml", "safetensors")  # pin exact versions after the pilot
    .add_local_python_source("a5frontier")
)


@app.function(image=image, gpu="H100", volumes={VOL: vol},
              timeout=4 * 60 * 60, retries=2)
def train_depth(job: dict, stop_after: int | None = None) -> dict:
    from a5frontier.train import train_job

    sweep_dir = f"{VOL}/runs/{job['sweep_name']}"
    out_dir = f"{sweep_dir}/{job['job_dir']}"  # job_dir = "<group>/depth<d>"
    summary = train_job(job, out_dir=out_dir, on_checkpoint=vol.commit, data_dir=VOL,
                        sweep_dir=sweep_dir, stop_after=stop_after)
    vol.commit()
    return summary


@app.local_entrypoint()
def main(config: str = "configs/pilot.yaml", only: str = "", stop_after: int = 0):
    import json

    from a5frontier.config import expand_jobs, load_sweep

    cfg = load_sweep(config)
    jobs = expand_jobs(cfg)
    if only:
        wanted = {s.strip() for s in only.split(",") if s.strip()}
        unknown = wanted - {j["job_name"] for j in jobs}
        if unknown:
            raise SystemExit(f"unknown job names {sorted(unknown)}; "
                             f"choose from {[j['job_name'] for j in jobs]}")
        jobs = [j for j in jobs if j["job_name"] in wanted]
    fn = train_depth.with_options(gpu=cfg.modal.gpu,
                                  timeout=int(cfg.modal.timeout_hours * 3600),
                                  retries=cfg.modal.retries)
    print(f"sweep {cfg.sweep_name!r}: {len(jobs)} jobs on {cfg.modal.gpu}: "
          + ", ".join(f"{j['job_name']} ({len(j['members'])} members)" for j in jobs))
    kwargs = {"stop_after": stop_after} if stop_after else {}
    failed = 0
    # Outputs come back in input order; enumerate (not zip) so the map is fully consumed.
    for i, result in enumerate(fn.map(jobs, kwargs=kwargs, return_exceptions=True)):
        job = jobs[i]
        if isinstance(result, BaseException):
            failed += 1
            print(f"[{job['job_name']}] FAILED: {result!r}")
            continue
        if "stopped_at" in result:
            print(f"[{job['job_name']}] stopped at step {result['stopped_at']}")
            continue
        brief = {k: result.get(k) for k in ("job_name", "gpu", "torch_version", "compile_mode",
                                             "steps_per_sec", "wall_clock_sec")}
        print(json.dumps(brief))
        for m in result["members"]:
            print(f"  m{m['member']:<2} L={m['L']:<3} seed={m['seed']} "
                  f"frontier={m['frontier']} {m['plateau']}")
    if failed:
        raise SystemExit(f"{failed} job(s) failed")
