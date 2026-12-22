"""The summary and cost scripts run end to end on a tiny local run."""

import importlib.util
from pathlib import Path

from a5frontier.config import expand_job_configs
from a5frontier.train import train_job

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summarize_and_unstack(tmp_path):
    from conftest import tiny_sweep
    import csv, json
    sweep = tmp_path / "runs" / "tiny"
    jobs = expand_job_configs(tiny_sweep(precision_check={"group": "S3", "seeds": [0]}))
    assert [j.job_dir for j in jobs] == ["S3/depth1", "S3_strict_fp32/depth1"]
    for job in jobs:
        train_job(job, sweep / job.job_dir, data_dir=tmp_path, sweep_dir=sweep, device="cpu")
    assert (sweep / "sweep_config.yaml").exists()
    for job_dir, strict in (("S3/depth1", False), ("S3_strict_fp32/depth1", True)):
        assert json.loads((sweep / job_dir / "job.json").read_text())["strict_fp32"] is strict
        assert json.loads((sweep / job_dir / "summary.json").read_text())["strict_fp32"] is strict
    assert load_script("summarize").main([str(sweep)]) == 0
    for f in ("frontier_table.csv", "frontier_vs_depth.png", "frontier_over_training.png",
              "accuracy_by_position.png", "precision_check.csv", "precision_check.png"):
        assert (sweep / "summary" / f).stat().st_size > 0
    table = (sweep / "summary/frontier_table.csv").read_text().splitlines()
    assert len(table) == 1 + 4 + 2  # header + 4 main members + 2 strict members
    prec = list(csv.DictReader(open(sweep / "summary/precision_check.csv")))
    assert [(r["depth"], r["L"], r["seed"]) for r in prec] == [("1", "8", "0"), ("1", "16", "0")]
    for r in prec:
        assert int(r["difference_strict_minus_tf32"]) == (
            int(r["frontier_0.99_strict"]) - int(r["frontier_0.99_tf32"]))
        assert r["plateau_tf32"] in ("plateaued", "rising") and r["plateau_strict"] in ("plateaued", "rising")
    n = load_script("download").unstack_sweep(sweep)
    assert n == (4 + 2) * 3  # members x weights at steps 0, 10, 20
    assert (sweep / "models/S3_d1_L16_s1/step_000020.safetensors").exists()
