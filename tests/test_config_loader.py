"""J1: the YAML files load, and bad keys or counts are rejected."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config_loader import ConfigError, build, load_config  # noqa: E402


@pytest.mark.parametrize(
    "name, agents",
    [("baseline", 1117), ("density_2x", 2233), ("density_5x", 5581), ("density_10x", 11161)],
)
def test_shipped_files_load(name, agents):
    data = load_config(ROOT / "configs" / (name + ".yaml"))
    counts = data["counts"]
    assert 1 + data["density_multiplier"] * sum(counts.values()) == agents


def test_build_from_file():
    config = build(load_config(ROOT / "configs" / "baseline.yaml"), stdout_log_level="CRITICAL")
    assert len(config["agents"]) == 1117


@pytest.mark.parametrize(
    "old, new",
    [
        ("seed: 1", "seed: 1\nspeed: 3"),
        ("seed: 1", "seed: 1\nseed: 2"),
        ("seed: 1", "seed: -1"),
        ("noise: 1000", "noise: -5"),
        ("noise: 1000", "noise: 10.5"),
        ("noise: 1000", "nose: 1000"),
        ("learner: 0", "learner: 2"),
        ("density_multiplier: 1", "density_multiplier: 0"),
        ("learning_rate: null", "learning_rate: -0.1"),
    ],
)
def test_bad_files_are_rejected(tmp_path, old, new):
    text = (ROOT / "configs" / "baseline.yaml").read_text()
    assert old in text
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new))
    with pytest.raises(ConfigError):
        load_config(path)
