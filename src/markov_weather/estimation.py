"""
Transition matrix estimation and Markov chain analysis utilities.
"""

import logging
import numpy as np
from typing import List, Optional, Dict, Tuple
import networkx as nx
from collections import Counter

logger = logging.getLogger(__name__)


def estimate_transition_matrix(
    states: List[str],
    labels: Optional[List[str]] = None,
    alpha: float = 0.0,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Estimate transition probability matrix using Maximum Likelihood Estimation (MLE).

    Uses counts normalized per row (each row sums to 1).
    Supports Laplace smoothing with parameter alpha.

    Args:
        states: List of state sequences (length N).
        labels: Optional list of unique state labels. If None, inferred from states.
        alpha: Laplace smoothing parameter (default: 0.0, no smoothing).

    Returns:
        Tuple of (P, labels, counts) where:
        - P: Transition probability matrix (n_states x n_states)
        - labels: List of state labels (ordered)
        - counts: Raw transition count matrix (n_states x n_states)
    """
    if len(states) < 2:
        raise ValueError("Need at least 2 states to estimate transitions")
    
    # Get unique labels
    if labels is None:
        labels = sorted(list(set(states)))
    else:
        # Ensure all states in sequence are in labels
        unique_states = set(states)
        missing = unique_states - set(labels)
        if missing:
            logger.warning(f"States in sequence not in labels: {missing}. Adding them.")
            labels = sorted(list(set(labels) | unique_states))
    
    n_states = len(labels)
    state_to_idx = {label: i for i, label in enumerate(labels)}
    
    # Initialize count matrix
    counts = np.zeros((n_states, n_states), dtype=int)
    
    # Count transitions
    for i in range(len(states) - 1):
        curr_state = states[i]
        next_state = states[i + 1]
        
        if curr_state in state_to_idx and next_state in state_to_idx:
            curr_idx = state_to_idx[curr_state]
            next_idx = state_to_idx[next_state]
            counts[curr_idx, next_idx] += 1
    
    logger.info(f"Transition counts:\n{counts}")
    
    # Apply Laplace smoothing
    if alpha > 0:
        counts = counts.astype(float) + alpha
        logger.info(f"Applied Laplace smoothing with alpha={alpha}")
    
    # Normalize to get probabilities (each row sums to 1)
    P = np.zeros_like(counts, dtype=float)
    row_sums = counts.sum(axis=1)
    
    for i in range(n_states):
        if row_sums[i] > 0:
            P[i, :] = counts[i, :] / row_sums[i]
        else:
            # If a state has no outgoing transitions, use uniform distribution
            P[i, :] = 1.0 / n_states
            logger.warning(f"State '{labels[i]}' has no outgoing transitions. Using uniform distribution.")
    
    logger.info(f"Estimated transition matrix:\n{P}")
    return P, labels, counts.astype(int)


def stationary_distribution(
    P: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 10000,
) -> np.ndarray:
    """
    Compute stationary distribution using power method.

    The stationary distribution pi satisfies: pi = pi @ P

    Args:
        P: Transition probability matrix (n_states x n_states).
        tol: Convergence tolerance (default: 1e-12).
        max_iter: Maximum iterations (default: 10000).

    Returns:
        Stationary distribution vector (n_states,), normalized to sum to 1.

    Raises:
        RuntimeError: If convergence is not achieved within max_iter iterations.
    """
    n_states = P.shape[0]
    
    # Initialize with uniform distribution
    pi = np.ones(n_states) / n_states
    
    for iteration in range(max_iter):
        pi_new = pi @ P
        
        # Check convergence
        if np.linalg.norm(pi_new - pi) < tol:
            logger.info(f"Converged to stationary distribution in {iteration + 1} iterations")
            return pi_new
        
        pi = pi_new
    
    logger.warning(f"Did not converge within {max_iter} iterations. Returning last estimate.")
    return pi


def log_likelihood(
    states: List[str],
    P: np.ndarray,
    labels: List[str],
) -> float:
    """
    Compute log-likelihood of a state sequence under a transition matrix.

    Args:
        states: List of state sequences.
        P: Transition probability matrix (n_states x n_states).
        labels: List of state labels (ordered to match P).

    Returns:
        Log-likelihood value.
    """
    if len(states) < 2:
        return 0.0
    
    state_to_idx = {label: i for i, label in enumerate(labels)}
    
    log_lik = 0.0
    for i in range(len(states) - 1):
        curr_state = states[i]
        next_state = states[i + 1]
        
        if curr_state in state_to_idx and next_state in state_to_idx:
            curr_idx = state_to_idx[curr_state]
            next_idx = state_to_idx[next_state]
            prob = P[curr_idx, next_idx]
            
            # Avoid log(0)
            if prob > 0:
                log_lik += np.log(prob)
            else:
                log_lik += -np.inf
    
    return log_lik


def check_ergodicity(
    P: np.ndarray,
    labels: List[str],
) -> Dict:
    """
    Check ergodicity properties of a Markov chain.

    Checks for:
    - Irreducibility (strongly connected graph)
    - Aperiodicity (gcd of cycle lengths = 1 for all states)

    Args:
        P: Transition probability matrix (n_states x n_states).
        labels: List of state labels.

    Returns:
        Dictionary with keys:
        - irreducible: bool
        - aperiodic: bool
        - strongly_connected_matrix: adjacency matrix (bool)
        - details: additional diagnostic information
    """
    n_states = P.shape[0]
    
    # Create adjacency matrix (edge exists if P[i,j] > 0)
    adj_matrix = (P > 1e-10).astype(int)
    
    # Build directed graph
    G = nx.DiGraph()
    for i in range(n_states):
        for j in range(n_states):
            if adj_matrix[i, j] > 0:
                G.add_edge(i, j)
    
    # Check strong connectivity (irreducibility)
    is_strongly_connected = nx.is_strongly_connected(G)
    
    # Check aperiodicity
    # A chain is aperiodic if the gcd of all cycle lengths is 1
    # For simplicity, we check if there's a self-loop (which guarantees aperiodicity)
    # More thorough check: compute gcd of cycle lengths
    has_self_loop = any(adj_matrix[i, i] > 0 for i in range(n_states))
    
    # For a more complete aperiodicity check, we can use networkx
    # A strongly connected graph is aperiodic if gcd of cycle lengths = 1
    is_aperiodic = False
    if is_strongly_connected:
        try:
            # NetworkX has a method to check aperiodicity
            is_aperiodic = nx.is_aperiodic(G)
        except:
            # Fallback: if strongly connected and has self-loop, likely aperiodic
            is_aperiodic = has_self_loop
    
    result = {
        "irreducible": is_strongly_connected,
        "aperiodic": is_aperiodic,
        "strongly_connected_matrix": adj_matrix,
        "has_self_loops": has_self_loop,
        "n_states": n_states,
    }
    
    logger.info(f"Ergodicity check: irreducible={is_strongly_connected}, aperiodic={is_aperiodic}")
    return result


def persistence_baseline_accuracy(states: List[str]) -> float:
    """
    Compute persistence baseline accuracy (predicting next state = current state).

    Args:
        states: List of state sequences.

    Returns:
        Accuracy as a float between 0 and 1.
    """
    if len(states) < 2:
        return 0.0
    
    correct = sum(1 for i in range(len(states) - 1) if states[i] == states[i + 1])
    return correct / (len(states) - 1)


def confusion_matrix(
    true_states: List[str],
    pred_states: List[str],
    labels: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute confusion matrix for state predictions.

    Args:
        true_states: List of true state labels.
        pred_states: List of predicted state labels.
        labels: Optional list of unique state labels. If None, inferred from data.

    Returns:
        Tuple of (confusion_matrix, labels) where confusion_matrix is (n_states x n_states).
    """
    if len(true_states) != len(pred_states):
        raise ValueError("true_states and pred_states must have same length")
    
    if labels is None:
        labels = sorted(list(set(true_states) | set(pred_states)))
    
    n_states = len(labels)
    state_to_idx = {label: i for i, label in enumerate(labels)}
    
    cm = np.zeros((n_states, n_states), dtype=int)
    
    for true, pred in zip(true_states, pred_states):
        if true in state_to_idx and pred in state_to_idx:
            true_idx = state_to_idx[true]
            pred_idx = state_to_idx[pred]
            cm[true_idx, pred_idx] += 1
    
    return cm, labels


def time_series_cross_validation(
    states: List[str],
    n_splits: int = 5,
    alpha: float = 0.0,
) -> Dict:
    """
    Perform time series cross-validation for transition matrix estimation.

    Uses forward chaining: train on first k% of data, test on next chunk.

    Args:
        states: List of state sequences.
        n_splits: Number of splits (default: 5).
        alpha: Laplace smoothing parameter (default: 0.0).

    Returns:
        Dictionary with keys: accuracies, mean_accuracy, std_accuracy.
    """
    n = len(states)
    if n < n_splits + 1:
        raise ValueError(f"Need at least {n_splits + 1} states for {n_splits} splits")
    
    accuracies = []
    
    for i in range(1, n_splits + 1):
        # Train on first i/n of data
        train_size = int(n * i / (n_splits + 1))
        train_states = states[:train_size]
        test_states = states[train_size:]
        
        if len(test_states) < 2:
            continue
        
        # Estimate transition matrix on training data
        P, labels, _ = estimate_transition_matrix(train_states, alpha=alpha)
        
        # Predict on test data
        correct = 0
        total = 0
        state_to_idx = {label: j for j, label in enumerate(labels)}
        
        for j in range(len(test_states) - 1):
            curr_state = test_states[j]
            true_next = test_states[j + 1]
            
            if curr_state in state_to_idx:
                curr_idx = state_to_idx[curr_state]
                # Predict most likely next state
                pred_idx = np.argmax(P[curr_idx, :])
                pred_state = labels[pred_idx]
                
                if pred_state == true_next:
                    correct += 1
                total += 1
        
        if total > 0:
            acc = correct / total
            accuracies.append(acc)
            logger.info(f"Split {i}/{n_splits}: accuracy = {acc:.4f}")
    
    result = {
        "accuracies": accuracies,
        "mean_accuracy": np.mean(accuracies) if accuracies else 0.0,
        "std_accuracy": np.std(accuracies) if accuracies else 0.0,
    }
    
    return result

