"""
Markov chain simulation utilities.
"""

import logging
import numpy as np
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


def predict_next_day(
    state_today: str,
    P: np.ndarray,
    labels: List[str],
    mode: str = "prob",
) -> Tuple[str, Optional[np.ndarray]]:
    """
    Predict next day's state given today's state.

    Args:
        state_today: Current state label.
        P: Transition probability matrix (n_states x n_states).
        labels: List of state labels (ordered to match P).
        mode: 'prob' (probabilistic, sample from distribution) or 'det' (deterministic, most likely).

    Returns:
        Tuple of (predicted_state, probabilities) where probabilities is None for deterministic mode.
    """
    if state_today not in labels:
        raise ValueError(f"State '{state_today}' not in labels: {labels}")
    
    state_idx = labels.index(state_today)
    probs = P[state_idx, :]
    
    if mode == "det":
        # Deterministic: most likely next state
        pred_idx = np.argmax(probs)
        return labels[pred_idx], None
    
    elif mode == "prob":
        # Probabilistic: sample from distribution
        rng = np.random.default_rng()
        pred_idx = rng.choice(len(labels), p=probs)
        return labels[pred_idx], probs
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'prob' or 'det'.")


def simulate_chain(
    P: np.ndarray,
    labels: List[str],
    start_state: str,
    steps: int = 1000,
    rng_seed: Optional[int] = None,
) -> List[str]:
    """
    Simulate a Markov chain trajectory.

    Args:
        P: Transition probability matrix (n_states x n_states).
        labels: List of state labels (ordered to match P).
        start_state: Initial state label.
        steps: Number of steps to simulate (default: 1000).
        rng_seed: Random seed for reproducibility (default: None).

    Returns:
        List of state labels (length = steps + 1, including start_state).

    Raises:
        ValueError: If start_state is not in labels.
    """
    if start_state not in labels:
        raise ValueError(f"Start state '{start_state}' not in labels: {labels}")
    
    rng = np.random.default_rng(rng_seed)
    
    sequence = [start_state]
    current_state = start_state
    current_idx = labels.index(current_state)
    
    for _ in range(steps):
        # Sample next state from transition distribution
        probs = P[current_idx, :]
        next_idx = rng.choice(len(labels), p=probs)
        next_state = labels[next_idx]
        
        sequence.append(next_state)
        current_state = next_state
        current_idx = next_idx
    
    logger.info(f"Simulated {steps} steps starting from '{start_state}'")
    return sequence

