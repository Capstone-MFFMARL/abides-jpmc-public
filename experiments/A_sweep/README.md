# A_sweep: ABIDES agent-count sweep
cat > experiments/A_sweep/README.md <<'EOF'
# ABIDES agent-count sweep (Phase 0)

Question: with fixed-rule (non-learning) market makers, does adding more of them make the market fragile?
Answer from this sweep: no. More market makers give tighter spreads, more depth and lower volatility, at a much higher compute cost. This is the non-learning baseline for Phase 1.

## Setup
- Config: `abides-markets/abides_markets/configs/rmsc_density.py` (a copy of rmsc04 with `num_mm` as a runtime parameter, same background traders).
- Grid: `num_mm` in {1, 2, 5, 10, 20} x seeds 1-5 = 25 runs.
- Each run is deterministic for a given (num_mm, seed).

## Install (macOS, uv, Python 3.9)
uv venv --python 3.9 .venv-abides
source .venv-abides/bin/activate
uv pip install "cython<3" wheel "setuptools<66"
uv pip install "numpy==1.23.5" "pandas==1.5.3" "scipy==1.10.1" psutil tqdm "coloredlogs==15.0.1" matplotlib
uv pip install --no-build-isolation "pomegranate==0.14.8"
uv pip install --no-deps -e abides-core -e abides-markets

If pomegranate fails with `Python.h not found`, use `uv venv --python-preference only-managed --python 3.9 .venv-abides`.
## Run (from the repo root)
python experiments/A_sweep/run_sweep.py
python experiments/A_sweep/plot_sweep.py
Takes about 4-6 minutes. `run_sweep.py` is resumable: it skips rows already in the CSV. Delete `sweep_results.csv` to start fresh.

## Outputs
- `sweep_results.csv`: one row per run: `run_id, num_mm, seed, runtime_s, messages, spread, depth, vol_bps, n_grid, n_valid`.
- `sweep_summary.csv`: mean and std per `num_mm`.
- `abides_sweep.png`: 5-panel figure (runtime, messages, spread, depth, volatility vs num_mm).
- `snapshots/<run_id>.npz`: per-run top-10 order book on a 10 s grid. Arrays: `times_ns` (T,), `bids` (T,10,2), `asks` (T,10,2); each entry is [price in cents, size]. Metrics can be recomputed from these without rerunning.

## Metric definitions
- Prices are in cents. A snapshot is valid only if both sides have size > 0.
- The book is resampled onto a 10 s grid using the last known value.
- spread = best ask - best bid (cents), averaged over the grid.
- depth = total size in the top 5 levels on both sides, averaged over the grid.
- vol_bps = standard deviation of log mid-price returns on the grid, times 1e4.
- runtime_s = wall-clock time of kernel.run(). messages = total kernel messages.

## Baseline results (mean over 5 seeds)
| num_mm | runtime_s | spread | depth | vol_bps |
|---|---|---|---|---|
| 1 | 2.35 | 2.25 | 1538 | 0.40 |
| 2 | 3.06 | 1.85 | 1555 | 0.31 |
| 5 | 4.03 | 1.54 | 1606 | 0.24 |
| 10 | 9.32 | 1.31 | 1773 | 0.19 |
| 20 | 30.37 | 1.38 | 2442 | 0.16 |

Runtime grows about 13x from 1 to 20 market makers. Spread tightens up to 10 and then flattens.

## Known limitations
- Metric definition is being aligned with Person A's sweep (clock-aligned grid, warm-up trim, ddof=1). Snapshots allow recomputing.
- The grid starts at the first valid quote, so it includes the book-formation period.
- Per-agent order flow is not measured: about 19% of ORDER_EXECUTED rows have EventTime 0 (77% of NoiseAgent), so per-agent binning needs a logging fix (Phase 1).
- Market makers are rule-based, so these results say nothing yet about learning agents.
EOF
git add experiments/A_sweep/README.md
git commit -m "A_sweep: README"
git push
