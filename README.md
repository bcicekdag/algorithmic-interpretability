# a5frontier

Trains small transformers on prefix composition in A5 (non-solvable) and S3 (solvable)
and measures each model's **frontier**: the number of leading positions predicted with
accuracy >= 0.99 inside its training length. The question is how the frontier scales
with depth (working hypothesis: frontier ~ k^d).

The sweep is 63 models (A5: 3 depths x 3 lengths x 3 seeds; S3: 3 x 4 x 3), run on
Modal as six GPU jobs, one per group and depth. Each job trains its 9 or 12 models at
once as one `StackedTransformer`; members never share weights, gradients, clipping or
optimizer state, and shorter training lengths are handled by loss masking.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q                          # CPU, about 10 s
.venv/bin/python scripts/run_local.py        # 200-step smoke run, checks every output file
```

## Running on Modal

```bash
modal setup                                                     # once: authenticate
modal run modal_app.py --config configs/pilot.yaml              # 5,000-step pilot
python scripts/download.py --sweep pilot
python scripts/summarize.py results/pilot                       # incl. precision check
python scripts/estimate_cost.py results/pilot --rate <USD per GPU-hour>
modal run --detach modal_app.py --config configs/sweep.yaml     # full sweep
python scripts/download.py --sweep sweep --unstack
python scripts/summarize.py results/sweep
```

Kill-and-resume check: `modal run modal_app.py --config configs/pilot.yaml --only
S3_depth1 --stop-after 2500`, then the same command without `--stop-after`.

## Layout

- `configs/` sweep, pilot and local configs (all hyperparameters live here)
- `src/a5frontier/` groups, data, model, reference model, training, evaluation, checkpoints
- `modal_app.py` thin Modal wrapper around `train_job()`
- `scripts/` local smoke run, download/unstack, summary plots, cost estimate
- `tests/` CPU test suite

Single models for analysis: `a5frontier.checkpoint.load_unstacked(path)` returns the
reference `Transformer` (with hook points and `run_with_cache`) for a file under
`results/<sweep>/models/`.
