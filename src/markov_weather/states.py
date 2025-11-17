"""
State mapping utilities for converting weather observations to discrete states.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Any
from sklearn.cluster import KMeans, GaussianMixture
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Default thresholds for threshold-based state mapping
DEFAULT_THRESHOLDS = {
    "precip_high": 5.0,  # mm
    "precip_low": 0.1,   # mm
    "temp_max_high": 35.0,  # Celsius
    "temp_max_low": 20.0,   # Celsius
    "humidity_high": 80.0,  # percent
    "humidity_low": 40.0,   # percent
}


def to_state(
    row: pd.Series,
    method: str = "threshold",
    thresholds: Optional[Dict[str, float]] = None,
    cluster_model: Optional[Any] = None,
    cluster_labels: Optional[List[str]] = None,
) -> str:
    """
    Convert a single weather observation row to a discrete state.

    Two modes:
    (A) threshold-based: Maps based on precipitation, temperature, and humidity thresholds.
        States: Sunny, Cloudy, Rainy, Humid, Extreme
    (B) clustering-based: Uses a pre-fitted clustering model to assign state labels.

    Args:
        row: Pandas Series with columns: temp_max, temp_min, precip_mm, humidity.
        method: 'threshold' or 'cluster'.
        thresholds: Dictionary of threshold values (for threshold method).
        cluster_model: Fitted clustering model (for cluster method).
        cluster_labels: List of state labels for each cluster (for cluster method).

    Returns:
        State label as string.

    Raises:
        ValueError: If method is invalid or required parameters are missing.
    """
    if method == "threshold":
        if thresholds is None:
            thresholds = DEFAULT_THRESHOLDS
        
        precip = row.get("precip_mm", 0.0)
        temp_max = row.get("temp_max", 25.0)
        humidity = row.get("humidity", 50.0)
        
        # State logic: prioritize precipitation, then temperature extremes, then humidity
        if precip >= thresholds["precip_high"]:
            return "Rainy"
        elif temp_max >= thresholds["temp_max_high"]:
            return "Extreme"
        elif humidity >= thresholds["humidity_high"]:
            return "Humid"
        elif precip >= thresholds["precip_low"]:
            return "Cloudy"
        else:
            return "Sunny"
    
    elif method == "cluster":
        if cluster_model is None or cluster_labels is None:
            raise ValueError("cluster_model and cluster_labels required for cluster method")
        
        # Extract features
        features = row[["temp_max", "temp_min", "precip_mm", "humidity"]].values.reshape(1, -1)
        cluster_id = cluster_model.predict(features)[0]
        return cluster_labels[cluster_id]
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'threshold' or 'cluster'.")


def df_to_states(
    df: pd.DataFrame,
    method: str = "threshold",
    thresholds: Optional[Dict[str, float]] = None,
    n_clusters: int = 5,
    cluster_labels: Optional[List[str]] = None,
    random_state: Optional[int] = None,
) -> pd.DataFrame:
    """
    Convert a DataFrame of weather observations to discrete states.

    Args:
        df: DataFrame with columns: temp_max, temp_min, precip_mm, humidity.
        method: 'threshold' or 'cluster'.
        thresholds: Dictionary of threshold values (for threshold method).
        n_clusters: Number of clusters for clustering method (default: 5).
        cluster_labels: Optional list of state labels for clusters.
                       If None, will use generic labels like 'State_0', 'State_1', etc.
        random_state: Random seed for clustering (default: None).

    Returns:
        DataFrame with added 'state' column.

    Raises:
        ValueError: If method is invalid or required columns are missing.
    """
    required_cols = ["temp_max", "temp_min", "precip_mm", "humidity"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    df = df.copy()
    
    if method == "threshold":
        logger.info("Using threshold-based state mapping")
        if thresholds is None:
            thresholds = DEFAULT_THRESHOLDS
            logger.info(f"Using default thresholds: {thresholds}")
        
        df["state"] = df.apply(
            lambda row: to_state(row, method="threshold", thresholds=thresholds),
            axis=1
        )
    
    elif method == "cluster":
        logger.info(f"Using clustering-based state mapping with {n_clusters} clusters")
        
        # Extract features and normalize
        features = df[required_cols].values
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Fit clustering model
        # Try KMeans first, fallback to GMM if needed
        try:
            cluster_model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
            cluster_model.fit(features_scaled)
            cluster_ids = cluster_model.predict(features_scaled)
        except Exception as e:
            logger.warning(f"KMeans failed: {e}, trying GaussianMixture")
            cluster_model = GaussianMixture(n_components=n_clusters, random_state=random_state)
            cluster_model.fit(features_scaled)
            cluster_ids = cluster_model.predict(features_scaled)
        
        # Assign state labels
        if cluster_labels is None:
            cluster_labels = [f"State_{i}" for i in range(n_clusters)]
        elif len(cluster_labels) != n_clusters:
            logger.warning(
                f"cluster_labels length ({len(cluster_labels)}) != n_clusters ({n_clusters}). "
                f"Using generic labels."
            )
            cluster_labels = [f"State_{i}" for i in range(n_clusters)]
        
        df["state"] = [cluster_labels[cid] for cid in cluster_ids]
        
        # Store the model and scaler for potential future use
        df.attrs["cluster_model"] = cluster_model
        df.attrs["scaler"] = scaler
        df.attrs["cluster_labels"] = cluster_labels
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'threshold' or 'cluster'.")
    
    logger.info(f"State distribution:\n{df['state'].value_counts()}")
    return df

