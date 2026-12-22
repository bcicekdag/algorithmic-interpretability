import copy
from pathlib import Path

import pytest
import yaml

from a5frontier.config import expand_job_configs, parse_sweep

ROOT = Path(__file__).resolve().parents[1]


def tiny_sweep(**overrides):
    """The pilot config shrunk to something that trains in seconds on a CPU."""
    raw = yaml.safe_load((ROOT / "configs/pilot.yaml").read_text())
    raw = copy.deepcopy(raw)
    raw.update(sweep_name="tiny", groups={"S3": {"train_lens": [8, 16]}}, depths=[1],
               seeds=[0, 1], precision_check=None)
    raw["train"].update(batch_size=16, steps=20, warmup_steps=5, compile=False)
    raw["log"].update(train_log_every=1, eval_every=10, weights_every=10, full_ckpt_every=10)
    raw["eval"].update(n_eval=200, chunk_size=100, long_eval_n=50, plateau_window=2)
    for section, values in overrides.items():
        if isinstance(values, dict) and isinstance(raw.get(section), dict):
            raw[section].update(values)
        else:
            raw[section] = values
    return parse_sweep(raw)


@pytest.fixture
def tiny_job():
    return expand_job_configs(tiny_sweep())[0]
