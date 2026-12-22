"""Configuration: dataclasses, YAML loading, and expansion of the grid into jobs.

A *sweep* config (configs/sweep.yaml, configs/pilot.yaml) describes the whole grid.
`expand_jobs` turns it into one job per (group, depth), each a plain JSON-serializable
dict so it can be shipped to a Modal container unchanged. `JobConfig.from_dict`
rebuilds the typed view inside the job.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    d_model: int
    n_heads: int
    d_mlp: int
    rope_base: float
    rope_max_T: int
    init_std: float


@dataclass
class TrainConfig:
    batch_size: int
    steps: int
    lr: float
    betas: tuple[float, float]
    weight_decay: float
    warmup_steps: int
    grad_clip: float
    strict_fp32: bool = False
    compile: bool = True

    def __post_init__(self):
        self.betas = tuple(float(b) for b in self.betas)


@dataclass
class LogConfig:
    train_log_every: int
    eval_every: int
    weights_every: int
    full_ckpt_every: int


@dataclass
class EvalConfig:
    n_eval: int
    eval_seed: int
    chunk_size: int
    thresholds: list[float]
    final_long_eval: bool
    long_eval_n: int
    long_eval_seed: int
    long_eval_factor: int
    plateau_window: int
    plateau_acc_tol: float


@dataclass
class ModalConfig:
    gpu: str = "H100"
    timeout_hours: float = 4.0
    retries: int = 2


@dataclass
class PrecisionCheck:
    """Extra jobs: members of `group` with a seed in `seeds`, rerun with strict_fp32."""

    group: str
    seeds: list[int]


@dataclass
class SweepConfig:
    sweep_name: str
    groups: dict[str, list[int]]  # group name -> training lengths
    depths: list[int]
    seeds: list[int]
    init_seed_depth: int
    init_seed_len: int
    model: ModelConfig
    train: TrainConfig
    log: LogConfig
    eval: EvalConfig
    modal: ModalConfig = field(default_factory=ModalConfig)
    precision_check: PrecisionCheck | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def init_seed(self, depth: int, train_len: int, seed: int) -> int:
        return self.init_seed_depth * depth + self.init_seed_len * train_len + seed


@dataclass
class Member:
    index: int
    train_len: int
    seed: int
    init_seed: int


@dataclass
class JobConfig:
    sweep_name: str
    job_name: str  # e.g. "A5_depth2" or "S3_strict_fp32_depth1"
    job_dir: str  # relative to runs/<sweep_name>/, e.g. "A5/depth2"
    group: str
    depth: int
    max_len: int  # L_max: tensor length without BOS
    members: list[Member]
    model: ModelConfig
    train: TrainConfig
    log: LogConfig
    eval: EvalConfig
    sweep_config: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def n_members(self) -> int:
        return len(self.members)

    @property
    def train_lens(self) -> list[int]:
        return [m.train_len for m in self.members]

    @property
    def seeds(self) -> list[int]:
        return [m.seed for m in self.members]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["train"]["betas"] = list(d["train"]["betas"])
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any] | "JobConfig") -> "JobConfig":
        if isinstance(d, JobConfig):
            return d
        d = copy.deepcopy(d)
        return cls(
            sweep_name=d["sweep_name"],
            job_name=d["job_name"],
            job_dir=d["job_dir"],
            group=d["group"],
            depth=int(d["depth"]),
            max_len=int(d["max_len"]),
            members=[Member(**m) for m in d["members"]],
            model=ModelConfig(**d["model"]),
            train=TrainConfig(**d["train"]),
            log=LogConfig(**d["log"]),
            eval=EvalConfig(**d["eval"]),
            sweep_config=d.get("sweep_config", {}),
        )


def parse_sweep(raw: dict[str, Any]) -> SweepConfig:
    raw = copy.deepcopy(raw)
    groups = {name: [int(x) for x in g["train_lens"]] for name, g in raw["groups"].items()}
    pc = raw.get("precision_check")
    return SweepConfig(
        sweep_name=raw["sweep_name"],
        groups=groups,
        depths=[int(x) for x in raw["depths"]],
        seeds=[int(x) for x in raw["seeds"]],
        init_seed_depth=int(raw["init_seed_depth"]),
        init_seed_len=int(raw["init_seed_len"]),
        model=ModelConfig(**raw["model"]),
        train=TrainConfig(**raw["train"]),
        log=LogConfig(**raw["log"]),
        eval=EvalConfig(**raw["eval"]),
        modal=ModalConfig(**raw.get("modal", {})),
        precision_check=PrecisionCheck(**pc) if pc else None,
        raw=raw,
    )


def load_sweep(path: str | Path) -> SweepConfig:
    with open(path) as f:
        return parse_sweep(yaml.safe_load(f))


def _members(cfg: SweepConfig, group: str, depth: int, seeds: list[int]) -> list[Member]:
    # Member index is fixed by sorting on (L, seed).
    pairs = sorted((L, s) for L in cfg.groups[group] for s in seeds)
    return [
        Member(index=i, train_len=L, seed=s, init_seed=cfg.init_seed(depth, L, s))
        for i, (L, s) in enumerate(pairs)
    ]


def _job(cfg: SweepConfig, group: str, depth: int, seeds: list[int], precision_rerun: bool) -> JobConfig:
    train = copy.deepcopy(cfg.train)
    tag = group
    if precision_rerun:
        train.strict_fp32 = True
        tag = f"{group}_strict_fp32"
    return JobConfig(
        sweep_name=cfg.sweep_name,
        job_name=f"{tag}_depth{depth}",
        job_dir=f"{tag}/depth{depth}",
        group=group,
        depth=depth,
        # L_max is the group's longest training length, so every job of a group
        # (and the strict-precision reruns) shares one evaluation set.
        max_len=max(cfg.groups[group]),
        members=_members(cfg, group, depth, seeds),
        model=copy.deepcopy(cfg.model),
        train=train,
        log=copy.deepcopy(cfg.log),
        eval=copy.deepcopy(cfg.eval),
        sweep_config=copy.deepcopy(cfg.raw),
    )


def expand_job_configs(cfg: SweepConfig) -> list[JobConfig]:
    jobs = [
        _job(cfg, group, depth, cfg.seeds, precision_rerun=False)
        for group in cfg.groups
        for depth in cfg.depths
    ]
    pc = cfg.precision_check
    if pc is not None:
        if pc.group not in cfg.groups:
            raise ValueError(f"precision_check.group {pc.group!r} is not in the grid")
        jobs += [_job(cfg, pc.group, depth, list(pc.seeds), precision_rerun=True) for depth in cfg.depths]
    return jobs


def expand_jobs(cfg: SweepConfig) -> list[dict[str, Any]]:
    """One JSON-serializable dict per (group, depth) job."""
    return [j.to_dict() for j in expand_job_configs(cfg)]
