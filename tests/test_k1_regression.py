"""D3: rmsc_density(seeding="legacy", k=1) must match the unmodified rmsc04."""
import numpy as np
import pytest

from abides_core import abides
from abides_markets.configs import rmsc04, rmsc_density


def run(module, seed, **kwargs):
    """Run one simulation and return its trade tape and spread series."""
    config = module.build_config(
        seed=seed,
        stdout_log_level="CRITICAL",
        log_orders=False,
        exchange_log_orders=True,
        **kwargs,
    )
    end_state = abides.run(
        config, log_dir="", kernel_random_state=config["random_state_kernel"]
    )
    exchange = end_state["agents"][0]

    # order_id is left out: it is a process-wide counter, so it differs between runs.
    tape = [
        (t, e["agent_id"], str(e["side"]), e["quantity"], e["fill_price"])
        for t, kind, e in exchange.log
        if kind in ("ORDER_EXECUTED", "OrderExecutedMsg")
    ]

    book = exchange.order_books["ABM"].get_L2_snapshots(nlevels=1)
    bids, asks = np.asarray(book["bids"]), np.asarray(book["asks"])
    two_sided = (bids[:, 0, 1] > 0) & (asks[:, 0, 1] > 0)
    spread = np.column_stack(
        [book["times"], np.where(two_sided, asks[:, 0, 0] - bids[:, 0, 0], -1)]
    )
    return tape, spread


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_legacy_k1_matches_rmsc04(seed):
    base_tape, base_spread = run(rmsc04, seed)
    tape, spread = run(rmsc_density, seed, seeding="legacy", density_multiplier=1)
    assert len(base_tape) > 0
    assert tape == base_tape
    np.testing.assert_array_equal(spread, base_spread)


def test_role_mode_is_reproducible():
    first_tape, first_spread = run(rmsc_density, 1)
    tape, spread = run(rmsc_density, 1)
    assert len(first_tape) > 0
    assert tape == first_tape
    np.testing.assert_array_equal(spread, first_spread)
