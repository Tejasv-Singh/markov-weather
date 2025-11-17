"""
Helper script for fetching real weather data from external sources.

This script provides templates and instructions for fetching weather data
from sources like:
- India Meteorological Department (IMD)
- Kaggle datasets
- OpenWeatherMap API
- Other public weather APIs

IMPORTANT NOTES:
- For Kaggle: You must accept dataset terms and provide API credentials
- For APIs: You must provide your own API keys
- Always check licensing and terms of service before using data
- This script does NOT automatically download data - it provides templates
"""

import os
import pandas as pd
from pathlib import Path
from typing import Optional


def fetch_kaggle_dataset(
    dataset_name: str,
    output_path: str = "data/weather_data.csv",
    kaggle_username: Optional[str] = None,
    kaggle_key: Optional[str] = None,
) -> pd.DataFrame:
    """
    Template for fetching weather data from Kaggle.

    PREREQUISITES:
    1. Install kaggle: pip install kaggle
    2. Accept dataset terms on Kaggle website
    3. Get API credentials from https://www.kaggle.com/account
    4. Place kaggle.json in ~/.kaggle/ (or set KAGGLE_USERNAME and KAGGLE_KEY env vars)

    Example datasets:
    - "pratyushakar/indian-weather-repository-daily-data"
    - "selfishgene/historical-hourly-weather-data"
    - "berkeleyearth/climate-change-earth-surface-temperature-data"

    Args:
        dataset_name: Kaggle dataset identifier (format: username/dataset-name)
        output_path: Path to save the CSV file
        kaggle_username: Kaggle username (or use KAGGLE_USERNAME env var)
        kaggle_key: Kaggle API key (or use KAGGLE_KEY env var)

    Returns:
        DataFrame with weather data

    Example:
        df = fetch_kaggle_dataset("pratyushakar/indian-weather-repository-daily-data")
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise ImportError(
            "kaggle package not installed. Install with: pip install kaggle\n"
            "Then set up credentials as described in the function docstring."
        )

    # Initialize API
    api = KaggleApi()
    
    # Set credentials (prefer env vars, then function args)
    username = kaggle_username or os.getenv("KAGGLE_USERNAME")
    key = kaggle_key or os.getenv("KAGGLE_KEY")
    
    if username and key:
        os.environ["KAGGLE_USERNAME"] = username
        os.environ["KAGGLE_KEY"] = key
    
    api.authenticate()
    
    # Download dataset
    print(f"Downloading dataset: {dataset_name}")
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    api.dataset_download_files(dataset_name, path=str(output_dir), unzip=True)
    
    # Note: You'll need to find the actual CSV file name in the downloaded files
    # and load it. This is dataset-specific.
    print(f"Files downloaded to {output_dir}")
    print("Please locate the CSV file and load it manually, or modify this function")
    print("to automatically find and load the correct file.")
    
    # Example: if the file is named 'daily_weather.csv'
    # csv_file = output_dir / "daily_weather.csv"
    # if csv_file.exists():
    #     return pd.read_csv(csv_file)
    
    raise NotImplementedError(
        "Please modify this function to load the specific CSV file "
        "from the downloaded dataset."
    )


def fetch_imd_data(
    station_id: str,
    start_date: str,
    end_date: str,
    output_path: str = "data/imd_weather.csv",
) -> pd.DataFrame:
    """
    Template for fetching data from India Meteorological Department (IMD).

    NOTE: IMD data access typically requires:
    1. Registration on IMD website
    2. API access or manual download
    3. Compliance with IMD data usage terms

    This is a placeholder function. Actual implementation depends on
    IMD's current API/documentation.

    Args:
        station_id: IMD station identifier
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        output_path: Path to save CSV

    Returns:
        DataFrame with weather data

    Resources:
    - IMD website: https://mausam.imd.gov.in/
    - Check for API documentation or data portal access
    """
    print("IMD data fetching not implemented.")
    print("Please refer to IMD's official website for data access:")
    print("https://mausam.imd.gov.in/")
    print("\nYou may need to:")
    print("1. Register for data access")
    print("2. Use their web portal or API")
    print("3. Download and format data manually")
    
    raise NotImplementedError(
        "IMD data fetching requires manual setup. "
        "Please download data from IMD website and format it according to "
        "the expected schema (date, temp_max, temp_min, precip_mm, humidity)."
    )


def fetch_openweathermap(
    city: str,
    start_date: str,
    end_date: str,
    api_key: Optional[str] = None,
    output_path: str = "data/owm_weather.csv",
) -> pd.DataFrame:
    """
    Template for fetching historical weather data from OpenWeatherMap.

    NOTE: OpenWeatherMap requires:
    1. API key (sign up at https://openweathermap.org/api)
    2. Historical data may require paid subscription
    3. Check API rate limits and terms

    Args:
        city: City name
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        api_key: OpenWeatherMap API key (or use OPENWEATHERMAP_API_KEY env var)
        output_path: Path to save CSV

    Returns:
        DataFrame with weather data

    Example:
        df = fetch_openweathermap("Mumbai", "2024-01-01", "2024-02-01", api_key="your_key")
    """
    api_key = api_key or os.getenv("OPENWEATHERMAP_API_KEY")
    
    if not api_key:
        raise ValueError(
            "OpenWeatherMap API key required. "
            "Get one at https://openweathermap.org/api "
            "or set OPENWEATHERMAP_API_KEY environment variable."
        )
    
    print("OpenWeatherMap historical data fetching not fully implemented.")
    print("You may need to use their Historical Weather Data API:")
    print("https://openweathermap.org/api/historical-data")
    print("\nNote: Historical data access may require a paid subscription.")
    
    # Example structure (actual API calls would go here):
    # import requests
    # url = f"https://api.openweathermap.org/data/2.5/..."
    # response = requests.get(url, params={"q": city, "appid": api_key, ...})
    # data = response.json()
    # ... process and convert to DataFrame ...
    
    raise NotImplementedError(
        "Please implement OpenWeatherMap API calls based on their current documentation. "
        "Ensure the output DataFrame has columns: date, temp_max, temp_min, precip_mm, humidity"
    )


def format_weather_data(
    df: pd.DataFrame,
    date_col: str = "date",
    temp_max_col: Optional[str] = None,
    temp_min_col: Optional[str] = None,
    precip_col: Optional[str] = None,
    humidity_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Format a DataFrame to match the expected schema.

    This helper function can be used to rename/select columns from
    external datasets to match the expected format.

    Args:
        df: Input DataFrame
        date_col: Name of date column (default: "date")
        temp_max_col: Name of max temperature column (auto-detect if None)
        temp_min_col: Name of min temperature column (auto-detect if None)
        precip_col: Name of precipitation column (auto-detect if None)
        humidity_col: Name of humidity column (auto-detect if None)

    Returns:
        Formatted DataFrame with columns: date, temp_max, temp_min, precip_mm, humidity
    """
    df = df.copy()
    
    # Auto-detect column names (case-insensitive)
    col_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if "date" in col_lower and date_col not in col_map:
            col_map["date"] = col
        elif ("temp" in col_lower or "temperature" in col_lower) and ("max" in col_lower or "high" in col_lower):
            if temp_max_col is None:
                col_map["temp_max"] = col
        elif ("temp" in col_lower or "temperature" in col_lower) and ("min" in col_lower or "low" in col_lower):
            if temp_min_col is None:
                col_map["temp_min"] = col
        elif "precip" in col_lower or "rain" in col_lower or "rainfall" in col_lower:
            if precip_col is None:
                col_map["precip_mm"] = col
        elif "humidity" in col_lower or "rh" in col_lower:
            if humidity_col is None:
                col_map["humidity"] = col
    
    # Use provided column names if given
    if temp_max_col:
        col_map["temp_max"] = temp_max_col
    if temp_min_col:
        col_map["temp_min"] = temp_min_col
    if precip_col:
        col_map["precip_mm"] = precip_col
    if humidity_col:
        col_map["humidity"] = humidity_col
    
    # Rename columns
    df = df.rename(columns={v: k for k, v in col_map.items()})
    
    # Select only required columns
    required = ["date", "temp_max", "temp_min", "precip_mm", "humidity"]
    missing = [col for col in required if col not in df.columns]
    
    if missing:
        raise ValueError(
            f"Could not map required columns: {missing}. "
            f"Available columns: {df.columns.tolist()}. "
            f"Please specify column names manually."
        )
    
    return df[required]


if __name__ == "__main__":
    print("=" * 60)
    print("Weather Data Fetching Helper Script")
    print("=" * 60)
    print("\nThis script provides templates for fetching weather data.")
    print("Actual implementation requires:")
    print("1. API keys/credentials for the data source")
    print("2. Accepting terms of service")
    print("3. Understanding data licensing")
    print("\nSee function docstrings for detailed instructions.")
    print("\nExample usage:")
    print("  from fetch_real_data import format_weather_data")
    print("  df = pd.read_csv('your_data.csv')")
    print("  df_formatted = format_weather_data(df)")
    print("=" * 60)

