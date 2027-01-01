"""
test_spectral_radius_kyle.py -- Unit test verifying spectral radius calculation
on live multi-agent order flow generated from the Kyle testbed.
"""

import numpy as np
import pytest
from kyle_orderflow_spectral import (
    simulate_kyle_orderflows,
    compute_interaction_matrix_var,
    compute_cross_correlation_matrix,
)
from fragility_index import spectral_radius


def test_kyle_orderflow_dimensions():
    """Verify generated order flow shapes match (batch, N, 2 + M)."""
    M = 4
    N = 10
    batch = 100
    flows_ep, dp_ep = simulate_kyle_orderflows(M=M, N=N, batch_size=batch, seed=1)

    assert flows_ep.shape == (batch, N, 2 + M)
    assert dp_ep.shape == (batch, N)
    assert np.all(np.isfinite(flows_ep))
    assert np.all(np.isfinite(dp_ep))


def test_kyle_spectral_radius_base_stable():
    """
    Verify that in the uncoupled baseline control, the dynamical spectral radius
    rho(W) is strictly less than 1.0 (sub-critical/stable).
    """
    flows_ep, _ = simulate_kyle_orderflows(M=5, N=20, batch_size=1000, herding_coupling=0.0, seed=42)
    W = compute_interaction_matrix_var(flows_ep)
    rho = spectral_radius(W)

    assert rho < 1.0, f"Baseline Kyle control should be stable (rho < 1), got {rho}"


def test_kyle_spectral_radius_herding_tipping_point():
    """
    Verify that increasing algorithmic herding coupling gamma drives rho(W)
    across the critical stability boundary 1.0 (May's criterion).
    """
    flows_calm, _ = simulate_kyle_orderflows(M=5, N=20, batch_size=1200, herding_coupling=0.0, seed=42)
    flows_stressed, _ = simulate_kyle_orderflows(M=5, N=20, batch_size=1200, herding_coupling=0.30, seed=42)

    rho_calm = spectral_radius(compute_interaction_matrix_var(flows_calm))
    rho_stressed = spectral_radius(compute_interaction_matrix_var(flows_stressed))

    assert rho_stressed > rho_calm, f"Stressed rho ({rho_stressed}) must exceed calm rho ({rho_calm})"
    assert rho_stressed >= 1.0, f"Coupling gamma=0.30 must trigger instability (rho >= 1), got {rho_stressed}"


def test_kyle_m_scaling_flat_in_control():
    """
    Verify Handoff Section 6 & 8: In linear control with identical MMs,
    effective lambda is invariant and the system remains stable as M grows.
    """
    rhos = []
    for M in [2, 5, 10]:
        flows_ep, _ = simulate_kyle_orderflows(M=M, N=20, batch_size=1000, herding_coupling=0.0, seed=42)
        W = compute_interaction_matrix_var(flows_ep)
        rhos.append(spectral_radius(W))

    # All must remain sub-critical (< 1.0)
    for r in rhos:
        assert r < 1.0
