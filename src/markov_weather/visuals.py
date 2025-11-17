"""
Visualization utilities for Markov chain analysis.
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


def plot_transition_heatmap(
    P: np.ndarray,
    labels: List[str],
    figsize: Tuple[int, int] = (8, 6),
    title: str = "Transition Probability Matrix",
    cmap: str = "Blues",
) -> plt.Figure:
    """
    Plot transition probability matrix as a heatmap.

    Args:
        P: Transition probability matrix (n_states x n_states).
        labels: List of state labels.
        figsize: Figure size (default: (8, 6)).
        title: Plot title (default: "Transition Probability Matrix").
        cmap: Colormap name (default: "Blues").

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(P, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    
    # Add text annotations
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.text(j, i, f"{P[i, j]:.2f}",
                          ha="center", va="center", color="black" if P[i, j] < 0.5 else "white")
    
    ax.set_xlabel("Next State")
    ax.set_ylabel("Current State")
    ax.set_title(title)
    
    plt.colorbar(im, ax=ax, label="Probability")
    plt.tight_layout()
    
    return fig


def plot_stationary(
    pi: np.ndarray,
    labels: List[str],
    figsize: Tuple[int, int] = (8, 5),
    title: str = "Stationary Distribution",
) -> plt.Figure:
    """
    Plot stationary distribution as a bar chart.

    Args:
        pi: Stationary distribution vector (n_states,).
        labels: List of state labels.
        figsize: Figure size (default: (8, 5)).
        title: Plot title (default: "Stationary Distribution").

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    bars = ax.bar(labels, pi, color="steelblue", alpha=0.7)
    
    # Add value labels on bars
    for bar, val in zip(bars, pi):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f"{val:.3f}",
                ha="center", va="bottom")
    
    ax.set_xlabel("State")
    ax.set_ylabel("Probability")
    ax.set_title(title)
    ax.set_ylim(0, max(pi) * 1.1)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    
    return fig


def plot_convergence_to_stationary(
    P: np.ndarray,
    labels: List[str],
    k_max: int = 100,
    figsize: Tuple[int, int] = (10, 6),
    title: str = "Convergence to Stationary Distribution",
) -> plt.Figure:
    """
    Plot convergence of initial distribution to stationary distribution.

    Shows how P^k converges as k increases.

    Args:
        P: Transition probability matrix (n_states x n_states).
        labels: List of state labels.
        k_max: Maximum power to compute (default: 100).
        figsize: Figure size (default: (10, 6)).
        title: Plot title (default: "Convergence to Stationary Distribution").

    Returns:
        Matplotlib Figure object.
    """
    n_states = len(labels)
    
    # Start with uniform initial distribution
    pi_0 = np.ones(n_states) / n_states
    
    # Compute P^k for k = 1, 2, ..., k_max
    P_k = np.eye(n_states)  # P^0 = I
    pi_k = pi_0.copy()
    
    # Store evolution
    k_values = []
    state_probs = {label: [] for label in labels}
    
    for k in range(k_max + 1):
        k_values.append(k)
        for i, label in enumerate(labels):
            state_probs[label].append(pi_k[i])
        
        if k < k_max:
            P_k = P_k @ P
            pi_k = pi_0 @ P_k
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    for label in labels:
        ax.plot(k_values, state_probs[label], label=label, marker="o", markersize=3, linewidth=1.5)
    
    ax.set_xlabel("k (Power of P)")
    ax.set_ylabel("Probability")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    figsize: Tuple[int, int] = (8, 6),
    title: str = "Confusion Matrix",
    normalize: bool = False,
) -> plt.Figure:
    """
    Plot confusion matrix.

    Args:
        cm: Confusion matrix (n_states x n_states).
        labels: List of state labels.
        figsize: Figure size (default: (8, 6)).
        title: Plot title (default: "Confusion Matrix").
        normalize: Whether to normalize by row sums (default: False).

    Returns:
        Matplotlib Figure object.
    """
    if normalize:
        cm = cm.astype(float)
        row_sums = cm.sum(axis=1)
        cm = cm / row_sums[:, np.newaxis]
        cm = np.nan_to_num(cm)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    
    # Add text annotations
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}",
                          ha="center", va="center", color="black" if cm[i, j] < cm.max() / 2 else "white")
    
    ax.set_xlabel("Predicted State")
    ax.set_ylabel("True State")
    ax.set_title(title)
    
    plt.colorbar(im, ax=ax, label="Normalized Count" if normalize else "Count")
    plt.tight_layout()
    
    return fig


def plot_simulated_sequence(
    seq: List[str],
    title: str = "Simulated Markov Chain Sequence",
    figsize: Tuple[int, int] = (12, 4),
    max_points: int = 200,
) -> plt.Figure:
    """
    Plot a simulated state sequence.

    Args:
        seq: List of state labels.
        title: Plot title (default: "Simulated Markov Chain Sequence").
        figsize: Figure size (default: (12, 4)).
        max_points: Maximum number of points to plot (default: 200).
                     If sequence is longer, will downsample.

    Returns:
        Matplotlib Figure object.
    """
    # Get unique states and map to integers for plotting
    unique_states = sorted(list(set(seq)))
    state_to_int = {state: i for i, state in enumerate(unique_states)}
    
    # Convert sequence to integers
    seq_int = [state_to_int[s] for s in seq]
    
    # Downsample if needed
    if len(seq_int) > max_points:
        indices = np.linspace(0, len(seq_int) - 1, max_points, dtype=int)
        seq_int = [seq_int[i] for i in indices]
        x_values = indices
    else:
        x_values = np.arange(len(seq_int))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(x_values, seq_int, marker="o", markersize=3, linewidth=1, alpha=0.7)
    ax.set_yticks(range(len(unique_states)))
    ax.set_yticklabels(unique_states)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("State")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig

