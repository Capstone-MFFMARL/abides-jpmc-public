# Stability and scaling notes (D4, D5)

Setup: `rmsc_density.build_config` with all role counts multiplied by k
(noise 1000k, value 102k, market makers 2k, momentum 12k), legacy seeding, seeds 1-3,
each run in a fresh process. Scripts: experiments/B_phase1/scale_run.py, scale_driver.py.
Raw rows: results/scaling_table.csv.

| k | agents | runtime (s) | messages | peak memory (MB) |
|---|---|---|---|---|
| 1 | 1117 | 0.6-0.8 | 42k-66k | ~165 |
| 2 | 2233 | 1.5-1.7 | 72k-91k | ~295 |
| 5 | 5581 | 6-7 | 199k-211k | ~1100 |
| 10 | 11161 | 30-32 | 464k-490k | 2960-3713 |

## Results
- 12/12 runs completed. No crashes, hangs or errors.
- Crossed or locked books: 0 in every run (checked on the exchange's L2 snapshots in memory).
- Messages grow about linearly with k; runtime about 44x from k=1 to k=10, so per-message cost grows.
- Memory is about quadratic in agent count (pairwise latency matrix); 10x peaks at 3-3.7 GB.

## Limits of this evidence
- Agent logs were off (`skip_log=True`), so price-time priority and volume conservation are NOT yet checked.
  They need runs with `skip_log=False` and `exchange_log_orders=True` (tape-based checker, D7).
- Three seeds per density, legacy seeding, no learning agents.
- Baseline cast is 2 market makers (rmsc04); `num_mm=1` is below baseline.
