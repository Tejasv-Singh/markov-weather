"""
Unit tests for Markov chain estimation and simulation functions.
"""

import pytest
import numpy as np
from markov_weather.estimation import (
    estimate_transition_matrix,
    stationary_distribution,
    log_likelihood,
)
from markov_weather.simulation import simulate_chain


def test_estimate_transition_matrix_basic():
    """Test basic transition matrix estimation."""
    states = ["A", "B", "A", "B", "A", "B"]
    P, labels, counts = estimate_transition_matrix(states, alpha=0.0)
    
    assert len(labels) == 2
    assert "A" in labels and "B" in labels
    assert P.shape == (2, 2)
    assert np.allclose(P.sum(axis=1), 1.0)  # Rows sum to 1
    
    # Check counts
    assert counts.sum() == len(states) - 1  # N-1 transitions


def test_estimate_transition_matrix_smoothing():
    """Test transition matrix estimation with Laplace smoothing."""
    states = ["A", "B", "A", "B"]
    P, labels, _ = estimate_transition_matrix(states, alpha=0.1)
    
    # With smoothing, all probabilities should be > 0
    assert np.all(P > 0)
    assert np.allclose(P.sum(axis=1), 1.0)


def test_estimate_transition_matrix_single_state():
    """Test handling of single-state sequence."""
    states = ["A", "A", "A"]
    P, labels, counts = estimate_transition_matrix(states, alpha=0.0)
    
    assert len(labels) == 1
    assert P.shape == (1, 1)
    assert np.isclose(P[0, 0], 1.0)


def test_stationary_distribution_convergence():
    """Test stationary distribution computation on a known matrix."""
    # Simple 2-state chain: A -> B -> A (periodic)
    P = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])
    
    pi = stationary_distribution(P, tol=1e-10)
    
    # Should converge to [0.5, 0.5]
    assert np.allclose(pi, [0.5, 0.5])
    assert np.isclose(pi.sum(), 1.0)


def test_stationary_distribution_identity():
    """Test stationary distribution on identity matrix."""
    P = np.eye(3)
    pi = stationary_distribution(P, tol=1e-10)
    
    # Any distribution is stationary for identity matrix
    # Should converge to uniform
    assert np.allclose(pi, [1/3, 1/3, 1/3], atol=1e-6)
    assert np.isclose(pi.sum(), 1.0)


def test_stationary_distribution_absorbing():
    """Test stationary distribution on absorbing chain."""
    # State 0 is absorbing
    P = np.array([
        [1.0, 0.0],
        [0.5, 0.5],
    ])
    
    pi = stationary_distribution(P, tol=1e-10)
    
    # Should converge to [1.0, 0.0] (absorbed in state 0)
    assert np.isclose(pi[0], 1.0, atol=1e-6)
    assert np.isclose(pi[1], 0.0, atol=1e-6)
    assert np.isclose(pi.sum(), 1.0)


def test_log_likelihood():
    """Test log-likelihood computation."""
    states = ["A", "B", "A", "B"]
    P, labels, _ = estimate_transition_matrix(states, alpha=0.0)
    
    ll = log_likelihood(states, P, labels)
    
    # Log-likelihood should be finite
    assert np.isfinite(ll)
    # For this simple chain, should be negative (log of probabilities < 1)
    assert ll <= 0


def test_log_likelihood_zero_transitions():
    """Test log-likelihood with zero-probability transitions."""
    states = ["A", "B"]
    P = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])
    labels = ["A", "B"]
    
    ll = log_likelihood(states, P, labels)
    
    # Should handle zero probabilities (returns -inf for impossible transitions)
    assert not np.isnan(ll)


def test_simulate_chain_length():
    """Test that simulated chain has correct length."""
    P = np.array([
        [0.7, 0.3],
        [0.4, 0.6],
    ])
    labels = ["A", "B"]
    start_state = "A"
    steps = 100
    
    simulated = simulate_chain(P, labels, start_state, steps=steps, rng_seed=42)
    
    assert len(simulated) == steps + 1  # Includes start state
    assert simulated[0] == start_state


def test_simulate_chain_valid_labels():
    """Test that all simulated states are valid labels."""
    P = np.array([
        [0.7, 0.3],
        [0.4, 0.6],
    ])
    labels = ["A", "B"]
    start_state = "A"
    steps = 1000
    
    simulated = simulate_chain(P, labels, start_state, steps=steps, rng_seed=42)
    
    # All states should be in labels
    assert all(s in labels for s in simulated)


def test_simulate_chain_stationary_convergence():
    """Test that simulated chain converges to stationary distribution."""
    P = np.array([
        [0.7, 0.3],
        [0.4, 0.6],
    ])
    labels = ["A", "B"]
    
    # Compute stationary distribution
    pi = stationary_distribution(P, tol=1e-10)
    
    # Simulate long chain
    simulated = simulate_chain(P, labels, "A", steps=10000, rng_seed=42)
    
    # Count state frequencies
    from collections import Counter
    counts = Counter(simulated)
    total = len(simulated)
    
    # Compare to stationary distribution (allow some variance)
    sim_freq_A = counts["A"] / total
    sim_freq_B = counts["B"] / total
    
    # Should be close to stationary distribution (within 5%)
    assert abs(sim_freq_A - pi[0]) < 0.05
    assert abs(sim_freq_B - pi[1]) < 0.05


def test_estimate_transition_matrix_empty():
    """Test handling of empty or too-short state sequence."""
    with pytest.raises(ValueError):
        estimate_transition_matrix([], alpha=0.0)
    
    with pytest.raises(ValueError):
        estimate_transition_matrix(["A"], alpha=0.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

