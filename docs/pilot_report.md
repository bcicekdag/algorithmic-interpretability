# Pilot report (2026-12-22)

5,000 steps per job on Modal H100 80GB (torch 2.16.0+cu132, `torch.compile`
mode `reduce-overhead` on every job). Results: `results/pilot/` (not in git), made with
`scripts/download.py --sweep pilot` and `scripts/summarize.py results/pilot`.

## Acceptance

| Check | Result |
| --- | --- |
| All six jobs finish, `summary.json` for each | Yes, plus the three precision-check jobs |
| No NaN or infinite losses | None in any `train_log.jsonl` |
| Accuracy >= 0.99 at position 1 for every member | Yes: final accuracy at position 1 is 1.0 for all 75 members |
| Steps/sec logged, sweep time and cost estimated | Yes, below |
| Kill and rerun resumes from the last full checkpoint | Yes: A5 depth 1 (sweep name `pilot_resume`) stopped after step 2,500, resumed from step 2,000, finished 5,000 |
| Precision check: strict fp32 matches TF32 | Within noise, below. Keep TF32 |

## Speed and projected sweep (100,000 steps)

| Job | Steps/s | Projected hours (incl. eval and checkpoint overhead) |
| --- | --- | --- |
| A5 depth 1 | 163.0 | 0.31 |
| A5 depth 2 | 89.8 | 0.47 |
| A5 depth 3 | 61.3 | 0.65 |
| S3 depth 1 | 62.3 | 0.59 |
| S3 depth 2 | 33.7 | 1.05 |
| S3 depth 3 | 23.3 | 1.46 |

Total 4.5 GPU-hours. Wall-clock time is about 1.5 h (the jobs run in parallel), well
under the 4 h timeout. At Modal's listed H100 rate of about $4.29/h (modal.com/pricing,
checked 2026-12-22), the GPU cost is about $19, plus small CPU and memory charges.

An S3 step costs 2.6x an A5 step at depth 1, and 2.6x at depth 3 as well: more than
the 2x from sequence length alone, since the S3 jobs also have 12 members, not 9.

## Precision check (S3, seed 0, final 0.99-frontier)

| Depth | L | TF32, seeds 0/1/2 | Strict fp32, seed 0 | Difference from TF32 seed 0 |
| --- | --- | --- | --- | --- |
| 1 | 16 | 4, 4, 4 | 4 | 0 |
| 1 | 32 | 3, 3, 3 | 3 | 0 |
| 1 | 64 | 3, 2, 3 | 3 | 0 |
| 1 | 128 | 2, 3, 3 | 3 | +1 |
| 2 | 16 | 5, 6, 6 | 6 | +1 |
| 2 | 32 | 4, 4, 3 | 4 | 0 |
| 2 | 64 | 4, 4, 4 | 3 | -1 |
| 2 | 128 | 2, 5, 4 | 4 | +2 |
| 3 | 16 | 7, 11, 9 | 8 | +1 |
| 3 | 32 | 6, 7, 6 | 5 | -1 |
| 3 | 64 | 6, 6, 5 | 4 | -2 |
| 3 | 128 | 7, 7, 6 | 6 | -1 |

The mean signed difference is 0 and the mean absolute difference (0.8) is below the
mean seed-to-seed range (1.2), so strict fp32 does not change the frontier here. The
check is weak: at 5,000 steps every frontier is still far below the long positions
where TF32 rounding could cap S3's counting solution. If S3 frontiers stall
suspiciously in the full sweep, rerun the stalled cases in strict fp32.

## Early frontiers (5,000 steps, every member still rising)

A5 mean 0.99-frontier by depth: about 2, 3, 4. S3: about 3, 4, 6.5. All are below the
k = 2 predictions of 2, 4, 8 at depths 2 and 3, as expected this early.
