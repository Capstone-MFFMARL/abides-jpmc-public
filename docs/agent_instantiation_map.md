# Agent instantiation map (task N1)

File: `abides-markets/abides_markets/configs/rmsc_density.py`.
It is a copy of `rmsc04.py`. Verified by `diff`: the only code differences are the `num_mm`
parameter (line 64) and the market-maker parameter list being repeated `num_mm` times (lines 108-109).
`rmsc_density(num_mm=2)` reproduces `rmsc04` exactly for seeds 1-3 (experiments/B_phase1/test_k1.py).

## Where each role's count is set

| Role | Count parameter | Default | Lines | Notes |
|---|---|---|---|---|
| Exchange | none | 1 | (to confirm) | Always agent id 0 |
| Noise | `num_noise_agents` | 1000 | 45, 182-185 | |
| Value | `num_value_agents` | 102 | 47, 206-209 | |
| Market maker | `num_mm` | 2 | 64, 108-109, 223-237 | One parameter tuple per maker, all identical |
| Momentum | `num_momentum_agents` | 12 | 73, 261-264 | |
| Learner | none yet | 0 | - | To be added in Phase 1 |

## Findings

1. Every existing role count is already a run-time argument of `build_config`. Nothing is hard-coded
   to a fixed cast. The only structural fixed point is the market-maker list, now built by repetition.
2. Agent ids are assigned by a running `agent_count` that is advanced after each role
   (lines 182-264). Order: exchange, noise, value, market maker, momentum. Ids are therefore contiguous,
   and a role's ids shift when an earlier role grows.
3. All market makers share one parameter set, so `num_mm` scales total liquidity supply as well as
   agent count (`mm_pov` applies to each maker). See design doc section 10.

## Still to map (pending grep of seed, latency and oracle code)

- How per-agent random states are seeded and whether they depend on the counts.
- How latency positions are drawn and how the latency matrix is built.
- The oracle's seed and whether its value path depends on the counts.
- Logging defaults: `log_orders=True`, `exchange_log_orders=None` (must be True to log the order tape),
  and Kernel `skip_log=True` by default (must be False to save agent logs).
