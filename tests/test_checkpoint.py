import json

import torch

from a5frontier.checkpoint import load_weights, restack, unstack, unstacked_state_dict
from a5frontier.model import build_model
from a5frontier.model_ref import Transformer
from a5frontier.train import train_job


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def test_resume_matches_uninterrupted_run(tiny_job, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    train_job(tiny_job, a, device="cpu")
    assert train_job(tiny_job, b, device="cpu", stop_after=10) == {"stopped_at": 10}
    assert (b / "state/latest.pt").exists() and not (b / "state/final.pt").exists()
    # A stale line logged after the checkpoint (as if preempted later) must be dropped.
    with open(b / "metrics.jsonl", "a") as f:
        f.write(json.dumps({"step": 15, "member": 0}) + "\n")
    train_job(tiny_job, b, device="cpu")

    log_a, log_b = read_jsonl(a / "train_log.jsonl"), read_jsonl(b / "train_log.jsonl")
    assert [r["step"] for r in log_a] == list(range(1, 21))
    assert [r["step"] for r in log_b] == list(range(1, 21))
    for ra, rb in zip(log_a, log_b):
        assert ra["loss"] == rb["loss"], ra["step"]  # step 11 onward: the resumed steps
    strip = lambda rows: [{k: v for k, v in r.items()} for r in rows]  # noqa: E731
    assert strip(read_jsonl(a / "metrics.jsonl")) == strip(read_jsonl(b / "metrics.jsonl"))
    wa, _ = load_weights(a / "weights/step_000020.safetensors")
    wb, _ = load_weights(b / "weights/step_000020.safetensors")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_finished_job_does_nothing(tiny_job, tmp_path):
    s1 = train_job(tiny_job, tmp_path, device="cpu")
    mtimes = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    s2 = train_job(tiny_job, tmp_path, device="cpu")
    assert s1 == s2
    assert mtimes == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}


def test_unstack_restack_round_trip_from_file(tiny_job, tmp_path):
    from a5frontier.checkpoint import save_weights
    model = build_model(tiny_job)
    save_weights(model, tmp_path / "w.safetensors", {"step": 0})
    state, meta = load_weights(tmp_path / "w.safetensors")
    assert meta == {"step": 0}
    refs = []
    for m in range(model.n_members):
        ref = Transformer(**model.ref_kwargs())
        ref.load_state_dict(unstacked_state_dict(state, model.n_layers, m))
        un = unstack(model, m).state_dict()
        assert all(torch.equal(v, un[k]) for k, v in ref.state_dict().items())
        refs.append(ref)
    again = restack(refs).state_dict()
    assert all(torch.equal(again[k], v) for k, v in model.state_dict().items())


def test_unstacked_files_reproduce_stacked_forward(tiny_job, tmp_path):
    from a5frontier.checkpoint import load_unstacked, save_weights, unstack_weights_file
    model = build_model(tiny_job)
    meta = {"step": 7, "group": tiny_job.group, "depth": tiny_job.depth,
            "members": [{"index": m.index, "L": m.train_len, "seed": m.seed,
                         "init_seed": m.init_seed} for m in tiny_job.members]}
    save_weights(model, tmp_path / "step_000007.safetensors", meta)
    paths = unstack_weights_file(tmp_path / "step_000007.safetensors", tmp_path / "models",
                                 "S3", model.ref_kwargs())
    assert [p.parent.name for p in paths] == ["S3_d1_L8_s0", "S3_d1_L8_s1", "S3_d1_L16_s0", "S3_d1_L16_s1"]
    tokens = torch.randint(0, 7, (model.n_members, 3, 17))
    with torch.no_grad():
        stacked = model(tokens)
        for m, p in enumerate(paths):
            ref, info = load_unstacked(p)
            assert info["step"] == 7 and info["member"] == m
            torch.testing.assert_close(ref(tokens[m]), stacked[m], atol=1e-5, rtol=0)


def test_job_refuses_another_jobs_directory(tmp_path):
    """A strict-fp32 rerun pointed at the main run's directory must not touch it."""
    import pytest
    from conftest import tiny_sweep
    from a5frontier.config import expand_job_configs

    jobs = expand_job_configs(tiny_sweep(precision_check={"group": "S3", "seeds": [0]}))
    main = next(j for j in jobs if not j.train.strict_fp32)
    strict = next(j for j in jobs if j.train.strict_fp32)
    assert strict.job_dir == "S3_strict_fp32/depth1" != main.job_dir
    train_job(main, tmp_path, device="cpu")
    info = json.loads((tmp_path / "job.json").read_text())
    assert info["strict_fp32"] is False
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        train_job(strict, tmp_path, device="cpu")
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
