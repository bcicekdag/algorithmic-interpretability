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
    sweep = tmp_path / "runs" / "tiny"
    for job in expand_job_configs(tiny_sweep()):
        train_job(job, sweep / job.job_dir, data_dir=tmp_path, sweep_dir=sweep, device="cpu")
    assert (sweep / "sweep_config.yaml").exists()
    assert load_script("summarize").main([str(sweep)]) == 0
    for f in ("frontier_table.csv", "frontier_vs_depth.png", "frontier_over_training.png",
              "accuracy_by_position.png"):
        assert (sweep / "summary" / f).stat().st_size > 0
    table = (sweep / "summary/frontier_table.csv").read_text().splitlines()
    assert len(table) == 1 + 4  # header + one row per member
    n = load_script("download").unstack_sweep(sweep)
    assert n == 4 * 3  # 4 members x weights at steps 0, 10, 20
    assert (sweep / "models/S3_d1_L16_s1/step_000020.safetensors").exists()
