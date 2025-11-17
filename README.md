# 🌤️ Markov Chain Weather Prediction Engine

A complete Python project for building discrete-time Markov chain models to predict weather states from daily weather data. This repository includes code, Jupyter notebooks, a Streamlit web app, unit tests, and comprehensive documentation.

## 🎯 Quick Demo

**To run the main demo:**
1. **Jupyter Notebooks**: Open `notebooks/01_explore_and_build_states.ipynb` and `notebooks/02_transition_estimation_and_evaluation.ipynb` in Jupyter to explore data, build states (threshold or clustering methods), estimate transition matrices, compute stationary distributions, validate ergodicity, compare to persistence baseline, and simulate Markov chains with visualizations.
2. **Streamlit App**: Run `streamlit run streamlit_app.py` for an interactive web interface where you can upload CSV data, choose state-mapping methods, adjust thresholds, view transition heatmaps, get next-day predictions, see stationary distributions, and run simulations with downloadable results.

**To customize state thresholds**: Edit `src/markov_weather/states.py` to modify `DEFAULT_THRESHOLDS`, or use the Streamlit sidebar sliders, or pass custom thresholds to `df_to_states()` in Python code.

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd markov-weather

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode (optional)
pip install -e .
```

### Run the Demo

**1. Jupyter Notebooks:**
```bash
# Start Jupyter
jupyter notebook

# Open and run:
# - notebooks/01_explore_and_build_states.ipynb
# - notebooks/02_transition_estimation_and_evaluation.ipynb
```

**2. Streamlit Web App:**
```bash
streamlit run streamlit_app.py
```

**3. Command-Line Interface:**
```bash
python -m markov_weather.cli --data data/sample_daily_weather.csv --method threshold --simulate 1000
```

## 📋 Project Overview

This project demonstrates how to:
- Convert continuous weather observations into discrete states
- Estimate transition probability matrices using Maximum Likelihood Estimation (MLE)
- Compute stationary distributions
- Validate ergodicity properties
- Simulate Markov chain trajectories
- Predict next-day weather states
- Evaluate model performance against baselines

## 🏗️ Repository Structure

```
markov-weather/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── streamlit_app.py                  # Streamlit web application
├── data/
│   ├── sample_daily_weather.csv      # Sample synthetic weather data
│   └── fetch_real_data.py            # Helper script for fetching real data
├── notebooks/
│   ├── 01_explore_and_build_states.ipynb
│   └── 02_transition_estimation_and_evaluation.ipynb
├── src/
│   └── markov_weather/
│       ├── __init__.py
│       ├── data.py                   # Data loading utilities
│       ├── states.py                 # State mapping functions
│       ├── estimation.py             # Transition matrix estimation
│       ├── simulation.py             # Chain simulation
│       ├── visuals.py                # Plotting functions
│       └── cli.py                    # Command-line interface
├── tests/
│   └── test_estimation.py            # Unit tests
└── .github/
    └── workflows/
        └── ci.yml                    # CI/CD workflow
```

## 📊 State Definitions

### Threshold-Based States

The default threshold-based method maps weather observations to five states:

- **Sunny**: Low precipitation (< 0.1 mm), moderate temperature, moderate humidity
- **Cloudy**: Some precipitation (0.1-5.0 mm), moderate conditions
- **Rainy**: High precipitation (≥ 5.0 mm)
- **Humid**: High humidity (≥ 80%) with low precipitation
- **Extreme**: Very high temperature (≥ 35°C)

### Customizing Thresholds

You can customize thresholds in several ways:

**1. In Python code:**
```python
from markov_weather.states import df_to_states

custom_thresholds = {
    "precip_high": 10.0,    # mm
    "precip_low": 0.5,      # mm
    "temp_max_high": 38.0,  # Celsius
    "temp_max_low": 22.0,   # Celsius
    "humidity_high": 85.0,  # percent
    "humidity_low": 45.0,   # percent
}

df = df_to_states(df, method='threshold', thresholds=custom_thresholds)
```

**2. In Streamlit app:**
Use the sidebar sliders to adjust threshold values interactively.

**3. In CLI:**
Modify `src/markov_weather/states.py` to change `DEFAULT_THRESHOLDS`.

### Clustering-Based States

Alternatively, use unsupervised learning (KMeans/GMM) to discover natural weather patterns:

```python
df = df_to_states(df, method='cluster', n_clusters=5, random_state=42)
```

## 🔬 Methodology

### Transition Matrix Estimation

The transition probability matrix **P** is estimated using Maximum Likelihood Estimation (MLE):

1. **Count transitions**: C[i,j] = number of times state i → state j
2. **Normalize rows**: P[i,j] = C[i,j] / Σ C[i,:]
3. **Optional smoothing**: Add small constant (alpha) to all counts before normalization (Laplace smoothing)

### Stationary Distribution

The stationary distribution **π** satisfies: **π = π @ P**

It represents the long-term probability of being in each state. Computed using the power method (iterative multiplication until convergence).

### Ergodicity

A Markov chain is **ergodic** if:
- **Irreducible**: All states are reachable from any other state (strongly connected graph)
- **Aperiodic**: The chain doesn't get stuck in periodic cycles

Ergodicity guarantees that the stationary distribution exists and is unique.

## 📈 Evaluation Metrics

- **Persistence Baseline**: Accuracy of predicting "tomorrow = today"
- **Markov Chain Accuracy**: Accuracy of deterministic predictions (most likely next state)
- **Log-Likelihood**: How well the model explains the observed sequence
- **Time Series Cross-Validation**: Forward chaining to assess generalization
- **Confusion Matrix**: Detailed breakdown of prediction errors

## 🧪 Testing

Run unit tests:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ -v --cov=src/markov_weather --cov-report=term-missing
```

## 📝 Data Format

Expected CSV columns:
- `date`: Date column (will be parsed as datetime)
- `temp_max`: Maximum temperature (°C)
- `temp_min`: Minimum temperature (°C)
- `precip_mm`: Precipitation (mm)
- `humidity`: Humidity (%)

Example:
```csv
date,temp_max,temp_min,precip_mm,humidity
2024-01-01,28.5,18.2,0.0,45.0
2024-01-02,30.1,19.5,0.0,42.0
...
```

## 🔧 Using Real Data

The `data/fetch_real_data.py` script provides templates for fetching data from:
- **Kaggle**: Requires API credentials and dataset acceptance
- **IMD (India Meteorological Department)**: Requires registration
- **OpenWeatherMap**: Requires API key (may need paid subscription)

See the script for detailed instructions and licensing requirements.

## 🎯 Skills Demonstrated

- **Markov Chain Theory**: Transition matrices, stationary distributions, ergodicity
- **Maximum Likelihood Estimation**: Parameter estimation from data
- **Time Series Analysis**: State sequence modeling and prediction
- **Unsupervised Learning**: Clustering for state discovery
- **Data Visualization**: Heatmaps, time series, distributions
- **Software Engineering**: Modular code, type hints, docstrings, testing, CI/CD
- **Web Development**: Interactive Streamlit application
- **Documentation**: Comprehensive README and inline documentation

## 🚀 Extensions & Future Work

- **Seasonal Transition Matrices**: Separate matrices for different seasons
- **Hidden Markov Models (HMM)**: Model unobserved states
- **Higher-Order Markov Chains**: Dependencies on multiple previous states
- **Continuous-Time Models**: Model weather as continuous process
- **External Features**: Incorporate additional variables (wind, pressure, etc.)
- **Deep Learning**: Neural network-based state embeddings
- **Ensemble Methods**: Combine multiple Markov chains

## 📄 License

This project is provided as-is for educational and research purposes. Please check licensing requirements for any external data sources you use.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Badges:**
- Python: 3.8+
- Tests: [![CI](https://github.com/yourusername/markov-weather/workflows/CI/badge.svg)](https://github.com/yourusername/markov-weather/actions)
- License: MIT (or your chosen license)

