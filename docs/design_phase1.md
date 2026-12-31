# Phase 1 design

## (a) Density parameterization (task N2, owner A)

Status: draft for team review. Based on `main`, file `abides-markets/abides_markets/configs/rmsc_density.py`. To be cross-checked against N1 (agent instantiation map).

### 1. Goal

Set the number of agents in every role at run time, and scale all roles together with one multiplier `k`, without changing how orders are matched.

### 2. Current behaviour

- `num_noise_agents`, `num_value_agents`, `num_mm` and `num_momentum_agents` are already arguments of `build_config`. There is no learner role yet.
- All seeds come one after another from NumPy's global generator (`np.random.seed(seed)`). Noise wake-up times use it too.
- So changing one role's count changes the random streams of everything created after it.
- Latency positions are drawn as one array over all agents, so they also depend on the counts.

### 3. Counts and `k`

`count[role] = k * base[role]`, with `k` a positive integer. The exchange is always exactly 1.

| Role | Base | 2x | 5x | 10x |
|---|---|---|---|---|
| Noise | 1000 | 2000 | 5000 | 10000 |
| Value | 102 | 204 | 510 | 1020 |
| Market maker | 2 | 4 | 10 | 20 |
| Momentum | 12 | 24 | 60 | 120 |
| Learner | 0 | 0 | 0 | 0 |
| Total incl. exchange | 1117 | 2233 | 5581 | 11161 |

Every role is multiplied by the same integer, so role ratios are preserved exactly.

### 4. Agent IDs

The kernel finds agents by list index, so IDs stay contiguous: exchange = 0, then noise, value, market maker, momentum, learner.

An agent's stable identity is `(role, index within role)`. Its integer ID is only an address, and it shifts when an earlier role grows. Seeds and latency positions depend on the identity, never on the ID.

### 5. Role-indexed seeding

    def derive_seed(base_seed, stream, index=0, role=0):
        ss = np.random.SeedSequence([base_seed, stream, role, index])
        return int(ss.generate_state(1)[0])

`stream` is a fixed integer for each purpose: exchange, noise, value, market maker, momentum, learner, noise wake-up, latency position, latency model, oracle, kernel. These numbers must never be reordered; new ones are added at the end.

Noise wake-up times currently use the global generator. `get_wake_time` will need an optional `random_state` argument (default unchanged).

### 6. Latency and oracle

- **Latency:** draw each agent's position on the Seattle to NYC line from its own stream, then build pairwise latencies as before. Adding agents then leaves existing pairs unchanged.
- **Memory:** the latency matrix grows with the square of the agent count. At 10x it is about 1 GB as int64, and more while being built. This may limit the largest density on a laptop (relevant to D5).
- **Oracle:** its seed does not depend on counts. However, the sparse oracle draws a value each time it is queried, so the realised fundamental path can still differ between densities. Do not treat it as identical across `k`.

### 7. Why price-time priority and tick size are unaffected

These changes are confined to how the configuration is built (counts, seeds, latency positions). The order book and matching code are not touched. Prices remain integer cents, so the tick stays 1 cent. More agents change which orders arrive and when, but not the rule that matches them. The invariant checker (N4, D7) verifies this on the logs.

### 8. `k=1` regression (D3)

Role-indexed seeds differ from the current sequential seeds, so they are not expected to reproduce `rmsc04` exactly. Proposal: `seeding="role"` (default) and `seeding="legacy"`.

- `legacy` keeps the current draw order. D3 compares `legacy`, `k=1`, against unmodified `rmsc04` with the same seed: same trade tape and spread series.
- `role` is used for all density experiments. Its own test: changing one role's count leaves the other agents' seeds, wake-up times and latency positions unchanged.

### 9. Proposed interface

    build_config(seed, num_noise_agents=1000, num_value_agents=102, num_mm=2,
                 num_momentum_agents=12, num_learners=0,
                 density_multiplier=1, seeding="role")

### 10. Decisions needed from reviewers

1. D2 says other agents' IDs must not shift. With contiguous IDs this is not possible for roles that come later. Can we require stable `(role, index)` identity instead?
2. Is the `legacy` mode acceptable for D3?
3. The task sheet says `src/rmsc_density.py`. Do we keep the file in `abides_markets/configs/`, where it is now?
4. Each market maker keeps `pov=0.025`, so total market-maker participation rises with `k`. Is that intended?

## (b) Contagion Index formula (task N3, owner D)

To be added.
