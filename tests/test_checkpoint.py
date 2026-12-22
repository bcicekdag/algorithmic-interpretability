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
