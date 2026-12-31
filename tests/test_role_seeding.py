"""D1 and D2: counts come from config, and one role's count does not disturb the others."""
import numpy as np
import pytest

from abides_markets.configs import rmsc_density

SMALL = dict(num_noise_agents=20, num_value_agents=6, num_mm=2, num_momentum_agents=3)


def build(**overrides):
    args = dict(SMALL, seed=7, stdout_log_level="CRITICAL")
    args.update(overrides)
    return rmsc_density.build_config(**args)


def by_identity(config):
    """Map (agent class, index within class) to the agent."""
    seen, out = {}, {}
    for agent in config["agents"]:
        name = type(agent).__name__
        out[(name, seen.get(name, 0))] = agent
        seen[name] = seen.get(name, 0) + 1
    return out


def test_counts_and_multiplier():
    agents = by_identity(build(density_multiplier=3))
    names = [name for name, _ in agents]
    assert names.count("ExchangeAgent") == 1
    assert names.count("NoiseAgent") == 60
    assert names.count("ValueAgent") == 18
    assert names.count("AdaptiveMarketMakerAgent") == 6
    assert names.count("MomentumAgent") == 9
    assert [a.id for a in build()["agents"]] == list(range(32))


@pytest.mark.parametrize(
    "role", ["num_noise_agents", "num_value_agents", "num_mm", "num_momentum_agents"]
)
def test_changing_one_role_leaves_the_others_alone(role):
    a, b = build(), build(**{role: SMALL[role] + 5})
    agents_a, agents_b = by_identity(a), by_identity(b)
    lat_a = a["agent_latency_model"].min_latency
    lat_b = b["agent_latency_model"].min_latency
    for key, agent in agents_a.items():
        other = agents_b[key]
        np.testing.assert_array_equal(
            agent.random_state.get_state()[1], other.random_state.get_state()[1]
        )
        if key[0] == "NoiseAgent":
            assert agent.wakeup_time == other.wakeup_time
        for key2, agent2 in agents_a.items():
            assert lat_a[agent.id][agent2.id] == lat_b[other.id][agents_b[key2].id]
    np.testing.assert_array_equal(
        a["random_state_kernel"].get_state()[1],
        b["random_state_kernel"].get_state()[1],
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(density_multiplier=0),
        dict(density_multiplier=1.5),
        dict(num_mm=-1),
        dict(seeding="other"),
    ],
)
def test_bad_values_are_rejected(bad):
    with pytest.raises((ValueError, TypeError)):
        build(**bad)


def test_learners_not_supported_yet():
    with pytest.raises(NotImplementedError):
        build(num_learners=1)
