# a5frontier: conventions for Claude Code

The spec is the development doc "A5 and S3 composition frontier" (kept locally as the
untracked `claude.md` at the repo root; it is never committed). Treat it as the source
of truth; this file only records conventions and the decisions the doc leaves open.

This file lives in `.claude/` rather than at the root because macOS file systems are
case-insensitive: a root `CLAUDE.md` would overwrite the spec's `claude.md`.

## Conventions

- Nothing under `src/` imports Modal. `modal_app.py` is a thin wrapper around `train_job()`.
- All hyperparameters live in `configs/*.yaml`; none are hard-coded.
- Never write a bare `L` in code: `n_layers` (depth), `train_len` (a member's L),
  `max_len` (L_max, tensor length without BOS), `seq_len` (tensor length with BOS).
- Stacked weights are `(M, in, out)` for `x @ W`; the reference model uses `nn.Linear`
  `(out, in)`. `unstack()` transposes.
- Every file is written to a temporary name and renamed (`checkpoint.atomic_write`).
- Tests run on CPU: `.venv/bin/pytest -q`. They must pass before any Modal run.
- Never launch the full sweep before the pilot's cost estimate has been reported.

## Decisions

Choices where the spec is silent (simplest option taken):

- Repository root is this repo (the doc's `a5-frontier/` folder is the repo itself).
- `L_max` of a job is the largest training length of its group (64 for A5, 128 for S3).
- The pilot and the full sweep both expand to three extra jobs,
  `S3_strict_fp32/depth{1,2,3}`, holding the S3 seed-0 members (same init seeds and data
  stream as their TF32 twins) with `strict_fp32: true`; the `precision_check` block in
  each config controls them. Each job's `job.json` records `strict_fp32`, and
  `train_job` refuses to write into a directory whose `job.json` names another job
  (different name, group, depth, precision or members).
- The pilot writes a full checkpoint every 1,000 steps (the sweep: 10,000) so the
  kill-and-resume acceptance check has a mid-run checkpoint to resume from.
- The initialization-seed formula has no group term, so A5 and S3 members with the same
  (depth, L, seed) share a seed; their weights still differ because the shapes differ.
- `model_ref.py`: the user's original `Transformer` class was not in the repo, so it was
  written from the doc's interface (constructor arguments, state-dict keys, an explicit
  softmax with an `attn_pat` hook). Hook points are identity modules named `resid_pre`,
  `q`, `k`, `v`, `attn_scores`, `attn_pat`, `z`, `attn_out`, `resid_mid`, `mlp_pre`,
  `mlp_post`, `mlp_out`, `resid_post` per block, plus `embed` and `resid_final`;
  `run_with_cache()` collects them. If the original class is swapped in, keep the
  state-dict keys and `init_weights()`; `test_model.py` checks the rest.
- Initialization draws, per member and from one generator seeded with its init seed, the
  weight matrices in a fixed order (`model_ref.init_order`) and in the reference layout,
  so `Transformer(...).init_weights(seed)` reproduces a stacked member exactly.
- `get_group` accepts any "S<n>" or "A<n>" (n <= 6), so A4 or S4 need no code change.
- Warmup: the learning-rate factor at optimizer step s (0-based) is min(1, (s + 1) / 1000),
  so the first step is not wasted at lr 0.
- Per-member clipping uses clip_grad_norm_'s rule, max_norm / (norm + 1e-6) capped at 1.
- `train_log.jsonl` has one line per logging step, with the per-member mean losses as a
  list (plus lr, steps/sec and any members with a non-finite loss).
- Evaluation, weights and full checkpoints also happen at the last step when it is not a
  multiple of their cadence (the pilot's step 5,000). Weights are also saved at step 0.
- `metrics.jsonl` lines also carry `mean_acc_in_range` (mean accuracy over positions
  1..L, used by the plateau rule) and `acc_beyond` (positions L + 1..L_max).
- Plateau rule: "the last 10 evaluations (20,000 steps)" is read as 10 evaluation
  intervals, i.e. the last 11 evaluations; the accuracy change is max - min over them.
  Fewer evaluations than that means "rising".
- On resume, lines of `metrics.jsonl` and `train_log.jsonl` logged after the checkpoint
  step are dropped (they are recomputed identically).
- `torch.compile` is used on CUDA only (`compile: true`); CPU and MPS run eager. Fused
  AdamW falls back to the unfused one if the device does not support it.
- On non-CUDA devices the data generators run on the CPU and batches are copied over
  (MPS random kernels fail on some macOS versions). The default local device is CPU.
- The equivalence test of three full optimizer steps against standalone models runs in
  float64: Adam turns float32 rounding noise in near-zero gradients into +-lr updates.
- Modal: `train_depth` writes to `/vol/runs/<sweep>/<job_dir>`, eval sets to `/vol`.
  `--only <job names>` runs a subset; `--stop-after N` makes jobs return after step N as
  if killed (for the kill-and-resume acceptance check). GPU, timeout and retries come
  from the config's `modal` section via `with_options`.
- `scripts/estimate_cost.py` projects sweep time and cost from the pilot's summaries;
  the GPU's hourly price is a required flag, not hard-coded.
- `summarize.py` facets `frontier_over_training.png` and `accuracy_by_position.png` by
  group (rows) and depth (columns): one panel per group would hold 27-36 lines.
  `frontier_vs_depth.png` uses a symmetric log-2 axis so a frontier of 0 stays visible.
- Precision check: the TF32 and strict-fp32 runs drift apart from float rounding even at
  equal precision (on CPU, where TF32 does not exist, curves already differ by a position
  after a few hundred steps: different member counts change matmul blocking; on GPU,
  atomics in the embedding backward add more). "Matches" therefore means within the
  seed-to-seed spread, and `summarize.py` reports the gaps rather than an exact match.
- MPS: on this Mac (macOS 14, torch 2.16) MPS kernels fail to compile ("language version
  3.2 incompatible with this OS"), so the smoke run uses the CPU.
- `summarize.py` pairs each strict-fp32 member with its TF32 twin (same depth, L, seed)
  in `precision_check.csv` and `.png`. "Strict beats TF32 by more than the spread" means
  strict - TF32 (seed 0) > max - min of the final 0.99-frontier over the TF32 seeds at
  that (depth, L).
- Post-hoc analysis (`analysis.py`, `modal_analysis.py`, a separate Modal app so
  `modal run modal_app.py` keeps one entrypoint) writes only under `runs/<sweep>/analysis/`.
  A loss spike at a logged step is loss > 2 x the median of the previous 10 logged values
  (the logged loss is a 500-step mean); a drop at evaluation step s counts spikes logged
  in (s - 2000, s]. The 6 instability plots take the largest 0.99-frontier ranges, with
  the best A5 member swapped in for the lowest-ranked duplicate tag if none is A5.
- The S3 decomposition scores the stacked model with the training evaluation loop
  (`evaluate.iter_eval_logits`), so its element accuracy is the logged one; `unstack()`
  is a reported cross-check at the final checkpoint. The long set runs in chunks of 500
  (2,000 x 257 tokens x 12 members does not fit in 24 GB).
- On a different GPU than training (the A10G fallback, or CPU) element accuracy differs
  from `metrics.jsonl` by 1-2 sequences in 10,000 at about 1% of (member, step, position)
  entries, all past the frontier where accuracy <= 0.95 and the top-2 logits are near
  ties; no frontier changes. On the same device the match is exact (test_analysis.py).
  The 1e-6 assertion therefore fails off the training GPU and is reported, not waived.
