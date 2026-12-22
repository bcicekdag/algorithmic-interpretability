"""Post-hoc analysis: jsonl dedup, robust statistics, drop classification, S3 split."""

import json

import torch

from a5frontier import analysis as an
from a5frontier.config import expand_job_configs
from a5frontier.evaluate import per_position_metrics
from a5frontier.group import get_group, s3_rotation, s3_sign
from a5frontier.model import build_model
from a5frontier.train import train_job


def test_read_jsonl_last_keeps_the_last_row_per_key(tmp_path):
    p = tmp_path / "m.jsonl"
    rows = [{"member": 0, "step": 0, "v": 1}, {"member": 1, "step": 0, "v": 2},
            {"member": 0, "step": 10, "v": 3}, {"member": 0, "step": 10, "v": 4}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = an.read_jsonl_last(p, ("member", "step"))
    assert [(r["member"], r["step"], r["v"]) for r in out] == [(0, 0, 1), (0, 10, 4), (1, 0, 2)]


def test_classify_drop():
    assert an.classify_drop([1.0, 0.985, 0.99, 0.995, 0.2], prev_frontier=4)[:2] == ("flicker", 0.985)
    kind, worst, pos = an.classify_drop([1.0, 0.99, 0.5, 0.995, 0.2], prev_frontier=4)
    assert (kind, worst, pos) == ("collapse", 0.5, 3)
    # Positions past the previous frontier do not count.
    assert an.classify_drop([1.0, 0.98, 0.1], prev_frontier=2)[0] == "flicker"


def test_loss_spikes_need_twice_the_median_of_the_previous_ten():
    losses = [1.0] * 10 + [2.5, 1.0, 1.9] + [1.0] * 3
    log = [{"step": 500 * (i + 1), "loss": [v, 1.0]} for i, v in enumerate(losses)]
    spikes = an.loss_spikes(log, n_members=2)
    assert list(spikes[0]) == [5500] and spikes[1] == {}
    assert spikes[0][5500] == (2.5, 1.0)


def _job(acc_by_step, frontier_by_step, train_log=(), L=8):
    metrics = [{"member": 0, "step": s, "acc": acc_by_step[s],
                "frontier": {"0.99": frontier_by_step[s], "0.9": frontier_by_step[s]}}
               for s in sorted(acc_by_step)]
    return {"tag": "S3", "group": "S3", "depth": 2, "members": [{"index": 0, "L": L, "seed": 0}],
            "metrics": metrics, "train_log": list(train_log)}


def test_instability_rows_and_robust_stats():
    good = [1.0] * 6 + [0.5, 0.5]
    flick = [1.0, 0.985] + [1.0] * 4 + [0.5, 0.5]
    coll = [1.0, 0.6] + [1.0] * 4 + [0.5, 0.5]
    acc = {0: good, 2000: flick, 4000: good, 6000: coll, 8000: good}
    fr = {0: 6, 2000: 1, 4000: 6, 6000: 1, 8000: 6}
    log = [{"step": 500 * (i + 1), "loss": [9.0 if 500 * (i + 1) == 5500 else 1.0]}
           for i in range(16)]
    job = _job(acc, fr, log)
    drops = an.instability_rows([job], n_last=10)
    assert [(d["step"], d["kind"], d["loss_spike"]) for d in drops] == [
        (2000, "flicker", False), (6000, "collapse", True)]
    assert drops[0]["frontier_next"] == 6 and drops[1]["spike_steps"] == "5500"
    counts = an.instability_counts(drops, [job])[0]
    assert (counts["flicker"], counts["collapse"], counts["collapse_with_spike"]) == (1, 1, 1)
    # Only the last n_last evaluations are diagnosed.
    assert [d["step"] for d in an.instability_rows([job], n_last=2)] == [6000]
    r = an.robust_rows([job], n_last=4)[0]
    assert (r["first_step"], r["f99_final"], r["f99_median"], r["f99_max"], r["f99_min"],
            r["f99_range"]) == (2000, 6, 3.5, 6, 1, 5)
    means = an.robust_means([r, {**r, "seed": 1, "f99_final": 2}])
    assert means[0]["mean_f99_final"] == 4 and means[0]["pred_k2"] == ""


def test_pick_unstable_keeps_one_of_each_group():
    rows = [{"tag": "S3", "depth": 3, "L": 16, "seed": s, "f99_range": 20 - s} for s in range(8)]
    rows.append({"tag": "A5", "depth": 1, "L": 16, "seed": 0, "f99_range": 1})
    picked = an.pick_unstable(rows, n=6)
    assert len(picked) == 6 and {r["tag"] for r in picked} == {"A5", "S3"}
    assert [r["seed"] for r in picked if r["tag"] == "S3"] == [0, 1, 2, 3, 4]


def test_decomposed_metrics_match_brute_force(tiny_job):
    torch.manual_seed(0)
    model = build_model(tiny_job, init=True)
    G = get_group("S3")
    tokens = torch.randint(0, 6, (50, 16))
    from a5frontier.data import prefix_products
    targets = prefix_products(tokens, G.mult)
    res = an.decomposed_metrics(model, tokens, targets, bos=6, chunk_size=20, device="cpu")
    acc, _ = per_position_metrics(model, tokens, targets, bos=6, chunk_size=20, device="cpu")
    assert torch.equal(res["element"], acc)
    with torch.no_grad():
        from a5frontier.data import add_bos
        pred = model(add_bos(tokens, 6).unsqueeze(0).expand(model.n_members, -1, -1))[:, :, 1:].argmax(-1)
    y = targets.unsqueeze(0)
    s_ok, r_ok = s3_sign[pred] == s3_sign[y], s3_rotation[pred] == s3_rotation[y]
    assert torch.allclose(res["sign"], s_ok.double().mean(1))
    assert torch.allclose(res["rotation"], r_ok.double().mean(1))
    both = (s_ok & r_ok).double().sum(1)
    assert torch.allclose(res["rotation_given_sign"], both / s_ok.double().sum(1), equal_nan=True)
    assert torch.equal((s_ok & r_ok), pred == y)  # (r, s) determines the element


def test_end_to_end_on_a_tiny_sweep(tmp_path):
    from conftest import tiny_sweep
    sweep = tmp_path / "runs" / "tiny"
    job = expand_job_configs(tiny_sweep())[0]
    train_job(job, sweep / job.job_dir, data_dir=tmp_path, sweep_dir=sweep, device="cpu")
    # A duplicated (member, step) line, as after a resume, must not change anything.
    mpath = sweep / job.job_dir / "metrics.jsonl"
    lines = mpath.read_text().splitlines()
    mpath.write_text("\n".join(lines + [lines[-1]]) + "\n")
    before = {p: p.stat().st_mtime_ns for p in sweep.rglob("*") if p.is_file()}

    raw = an.decompose_s3_job(sweep / job.job_dir, tmp_path, "cpu", log=lambda s: None)
    assert raw["steps"] == [0, 10, 20]
    assert raw["checks"]["element_vs_metrics_max_abs_diff"] == 0.0
    assert raw["checks"]["long_element_vs_final_long_eval_max_abs_diff"] == 0.0
    an.assert_checks(raw)
    assert len(raw["long"]["sign"][0]) == 2 * 16

    out = sweep / "analysis"
    an.write_analysis(sweep, out, [json.loads(json.dumps(raw))])
    for f in ("frontier_robust.csv", "frontier_robust_means.csv", "instability.csv",
              "instability_counts.csv", "s3_decomposition.csv", "s3_by_position_d1.png",
              "s3_checks.json", "README.txt"):
        assert (out / f).exists(), f
    assert len(list(out.glob("instability_S3_d1_L*_s*.png"))) == 4  # all 4 members (n = 6)
    rows = (out / "s3_decomposition.csv").read_text().splitlines()
    assert len(rows) == 1 + 4
    # Nothing outside analysis/ was modified.
    assert all(p.stat().st_mtime_ns == t for p, t in before.items())
