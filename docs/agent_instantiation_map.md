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

## Seeds, latency and oracle (verified from rmsc_density.py)

- Line 86 seeds NumPy's global generator: `np.random.seed(seed)`. Every later random draw comes from it.
- Oracle seed: drawn first (lines 132-133), before any agent, so it does not depend on counts.
- Exchange, noise, value, market-maker and momentum agents each get a `RandomState` seeded from the next
  global draw (lines 158, 178, 202, 233, 257). Changing one role's count shifts all later seeds.
- Noise wake-up times: `get_wake_time(NOISE_MKT_OPEN, NOISE_MKT_CLOSE)` (line 175) takes no random state, so it
  also consumes the global stream.
- Kernel seed: drawn after all agents (line 268), so it depends on the total count.
- Latency: `generate_latency_model(agent_count)` (line 272) in `abides_markets/utils`. Internals not yet
  checked; the design doc says positions are drawn as one array over all agents.
- `seed` defaults to the current timestamp (line 32): a run that omits it is not reproducible.

## Still open

- Latency internals (`abides_markets/utils`).
- Whether the sparse oracle's realised fundamental path depends on agent count (it draws per query).
- Logging defaults: `log_orders=True`, `exchange_log_orders=None` (must be True to log the order tape),
  Kernel `skip_log=True` (must be False to save agent logs).
