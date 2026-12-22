import json
from pathlib import Path

from a5frontier.config import JobConfig, expand_job_configs, expand_jobs, load_sweep

ROOT = Path(__file__).resolve().parents[1]


def test_sweep_expands_to_six_jobs():
    jobs = expand_job_configs(load_sweep(ROOT / "configs/sweep.yaml"))
    assert len(jobs) == 6
    a5 = [j for j in jobs if j.group == "A5"]
    s3 = [j for j in jobs if j.group == "S3"]
    assert [j.depth for j in a5] == [1, 2, 3] and [j.depth for j in s3] == [1, 2, 3]
    assert all(j.n_members == 9 and j.max_len == 64 for j in a5)
    assert all(j.n_members == 12 and j.max_len == 128 for j in s3)
    assert sum(j.n_members for j in jobs) == 63


def test_member_order_and_init_seeds():
    jobs = expand_job_configs(load_sweep(ROOT / "configs/sweep.yaml"))
    for job in jobs:
        pairs = [(m.train_len, m.seed) for m in job.members]
        assert pairs == sorted(pairs)
        assert [m.index for m in job.members] == list(range(job.n_members))
        for m in job.members:
            assert m.init_seed == 10_000 * job.depth + 100 * m.train_len + m.seed
    s3d2 = next(j for j in jobs if j.group == "S3" and j.depth == 2)
    assert [(m.train_len, m.seed) for m in s3d2.members][:4] == [(16, 0), (16, 1), (16, 2), (32, 0)]
    # Within a group every model starts from a different seed (the formula has no group
    # term; A5 and S3 differ anyway because their parameter shapes differ).
    for group, n in (("A5", 27), ("S3", 36)):
        assert len({m.init_seed for j in jobs if j.group == group for m in j.members}) == n


def test_jobs_are_json_round_trippable():
    for d in expand_jobs(load_sweep(ROOT / "configs/sweep.yaml")):
        d2 = json.loads(json.dumps(d))
        assert JobConfig.from_dict(d2).to_dict() == d


def test_pilot_adds_precision_check_jobs():
    jobs = expand_job_configs(load_sweep(ROOT / "configs/pilot.yaml"))
    main = [j for j in jobs if not j.train.strict_fp32]
    extra = [j for j in jobs if j.train.strict_fp32]
    assert len(main) == 6 and all(j.train.steps == 5000 for j in jobs)
    assert [j.job_dir for j in extra] == [f"S3_strict_fp32/depth{d}" for d in (1, 2, 3)]
    for j in extra:
        assert j.group == "S3" and j.max_len == 128
        assert [(m.train_len, m.seed) for m in j.members] == [(16, 0), (32, 0), (64, 0), (128, 0)]
        # Same init seeds as the TF32 members they are compared against.
        twin = next(t for t in main if t.group == "S3" and t.depth == j.depth)
        twin_seeds = {(m.train_len, m.seed): m.init_seed for m in twin.members}
        assert all(twin_seeds[(m.train_len, m.seed)] == m.init_seed for m in j.members)


def test_configs_share_the_grid():
    sweep, pilot = load_sweep(ROOT / "configs/sweep.yaml"), load_sweep(ROOT / "configs/pilot.yaml")
    assert sweep.groups == pilot.groups and sweep.depths == pilot.depths and sweep.seeds == pilot.seeds
    assert sweep.model == pilot.model
