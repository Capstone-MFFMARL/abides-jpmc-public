"""J1: one YAML file per run. Validate it, build the config and launch.

Usage (from the repo root): python src/config_loader.py configs/baseline.yaml
"""
import sys

import yaml

from abides_core import abides
from abides_markets.configs import rmsc_density

COUNT_ARGS = {
    "noise": "num_noise_agents",
    "value": "num_value_agents",
    "market_maker": "num_mm",
    "momentum": "num_momentum_agents",
    "learner": "num_learners",
}
REQUIRED = {"seed", "density_multiplier", "counts", "learning_rate", "exploration_budget"}
OPTIONAL = {"seeding", "end_time"}


class ConfigError(ValueError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects a repeated key instead of keeping the last one."""

    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(k, deep=deep) for k, _ in node.value]
        repeated = sorted({str(k) for k in keys if keys.count(k) > 1})
        if repeated:
            raise ConfigError("repeated keys: {}".format(", ".join(repeated)))
        return super().construct_mapping(node, deep=deep)


def _check_keys(where, data, required, optional=frozenset()):
    if not isinstance(data, dict):
        raise ConfigError("{} must be a mapping".format(where))
    unknown = sorted(str(k) for k in set(data) - required - optional)
    missing = sorted(required - set(data))
    if unknown:
        raise ConfigError("unknown keys in {}: {}".format(where, ", ".join(unknown)))
    if missing:
        raise ConfigError("missing keys in {}: {}".format(where, ", ".join(missing)))


def _check_int(name, value, minimum, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ConfigError("{} must be an integer >= {}, got {!r}".format(name, minimum, value))


def load_config(path):
    with open(path) as f:
        data = yaml.load(f, Loader=_UniqueKeyLoader)
    _check_keys("config", data, REQUIRED, OPTIONAL)
    _check_keys("counts", data["counts"], set(COUNT_ARGS))
    _check_int("seed", data["seed"], 0, 2**32 - 1)
    _check_int("density_multiplier", data["density_multiplier"], 1)
    for role, count in data["counts"].items():
        _check_int("counts." + role, count, 0)
    if data["counts"]["learner"]:
        raise ConfigError("counts.learner must be 0 until a learner agent exists")
    # Recorded for the learner, unused until one exists. null means "not set".
    for name in ("learning_rate", "exploration_budget"):
        value = data[name]
        if value is not None and (type(value) not in (int, float) or not 0 <= value < float("inf")):
            raise ConfigError("{} must be a non-negative number or null, got {!r}".format(name, value))
    if data.get("seeding", "role") not in ("role", "legacy"):
        raise ConfigError('seeding must be "role" or "legacy"')
    if not isinstance(data.get("end_time", "10:00:00"), str):
        raise ConfigError('end_time must be a quoted string such as "10:00:00"')
    return data


def build(data, **overrides):
    args = {COUNT_ARGS[role]: n for role, n in data["counts"].items()}
    args.update({k: data[k] for k in ("seed", "density_multiplier", "seeding", "end_time") if k in data})
    args.update(overrides)
    return rmsc_density.build_config(**args)


def main(path):
    config = build(load_config(path), stdout_log_level="CRITICAL")
    end_state = abides.run(config, log_dir="", kernel_random_state=config["random_state_kernel"])
    print("done: {} agents, seed {}".format(len(end_state["agents"]), config["seed"]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
