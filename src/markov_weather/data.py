"""
Data loading and validation utilities for weather data.
"""

import logging
import pandas as pd
from typing import Optional

logger = logging.getLogger(__name__)


def load_csv(path: str, date_col: str = "date") -> pd.DataFrame:
    """
    Load and validate daily weather CSV file.

    Expected columns: date, temp_max, temp_min, precip_mm, humidity.

    Args:
        path: Path to the CSV file.
        date_col: Name of the date column (default: 'date').

    Returns:
        DataFrame with validated columns.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If required columns are missing.
    """
    logger.info(f"Loading weather data from {path}")
    
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        logger.error(f"File not found: {path}")
        raise
    
    # Required columns
    required_cols = ["temp_max", "temp_min", "precip_mm", "humidity"]
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in CSV. Available columns: {df.columns.tolist()}")
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Available columns: {df.columns.tolist()}"
        )
    
    # Convert date column to datetime
    try:
        df[date_col] = pd.to_datetime(df[date_col])
    except Exception as e:
        logger.warning(f"Could not parse date column '{date_col}': {e}")
        raise ValueError(f"Could not parse date column '{date_col}': {e}")
    
    # Sort by date
    df = df.sort_values(date_col).reset_index(drop=True)
    
    # Validate data types
    for col in required_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            logger.warning(f"Column '{col}' is not numeric, attempting conversion")
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Check for missing values
    missing = df[required_cols].isnull().sum()
    if missing.any():
        logger.warning(f"Found missing values:\n{missing[missing > 0]}")
    
    logger.info(f"Loaded {len(df)} rows of weather data")
    return df

