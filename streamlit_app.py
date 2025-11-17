"""
Streamlit web application for Markov Chain Weather Prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from markov_weather.data import load_csv
from markov_weather.states import df_to_states, DEFAULT_THRESHOLDS
from markov_weather.estimation import (
    estimate_transition_matrix,
    stationary_distribution,
    check_ergodicity,
    persistence_baseline_accuracy,
)
from markov_weather.simulation import predict_next_day, simulate_chain
from markov_weather.visuals import (
    plot_transition_heatmap,
    plot_stationary,
    plot_simulated_sequence,
)

st.set_page_config(page_title="Markov Weather Predictor", page_icon="🌤️", layout="wide")

st.title("🌤️ Markov Chain Weather Prediction Engine")
st.markdown("Predict weather states using discrete-time Markov chains")

# Sidebar for configuration
st.sidebar.header("Configuration")

# Data source selection
data_source = st.sidebar.radio(
    "Data Source",
    ["Sample Data", "Upload CSV"],
    help="Choose to use sample data or upload your own CSV file"
)

# Load data
if data_source == "Sample Data":
    data_path = Path("data/sample_daily_weather.csv")
    try:
        df = load_csv(str(data_path))
        st.sidebar.success("✓ Loaded sample data")
    except Exception as e:
        st.sidebar.error(f"Error loading sample data: {e}")
        st.stop()
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            # Try to convert date column
            date_col = st.sidebar.selectbox("Date column", df.columns.tolist())
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(date_col).reset_index(drop=True)
            st.sidebar.success("✓ File uploaded")
        except Exception as e:
            st.sidebar.error(f"Error loading file: {e}")
            st.stop()
    else:
        st.info("👈 Please upload a CSV file or select 'Sample Data'")
        st.stop()

# State mapping method
method = st.sidebar.selectbox(
    "State Mapping Method",
    ["threshold", "cluster"],
    help="Threshold: rule-based mapping. Cluster: unsupervised learning"
)

# Method-specific parameters
if method == "threshold":
    st.sidebar.subheader("Threshold Parameters")
    precip_high = st.sidebar.number_input("Precipitation High (mm)", value=DEFAULT_THRESHOLDS["precip_high"], min_value=0.0)
    precip_low = st.sidebar.number_input("Precipitation Low (mm)", value=DEFAULT_THRESHOLDS["precip_low"], min_value=0.0)
    temp_max_high = st.sidebar.number_input("Max Temp High (°C)", value=DEFAULT_THRESHOLDS["temp_max_high"])
    temp_max_low = st.sidebar.number_input("Max Temp Low (°C)", value=DEFAULT_THRESHOLDS["temp_max_low"])
    humidity_high = st.sidebar.number_input("Humidity High (%)", value=DEFAULT_THRESHOLDS["humidity_high"], min_value=0.0, max_value=100.0)
    humidity_low = st.sidebar.number_input("Humidity Low (%)", value=DEFAULT_THRESHOLDS["humidity_low"], min_value=0.0, max_value=100.0)
    
    thresholds = {
        "precip_high": precip_high,
        "precip_low": precip_low,
        "temp_max_high": temp_max_high,
        "temp_max_low": temp_max_low,
        "humidity_high": humidity_high,
        "humidity_low": humidity_low,
    }
    n_clusters = None
else:
    n_clusters = st.sidebar.number_input("Number of Clusters", value=5, min_value=2, max_value=10)
    thresholds = None

# Laplace smoothing
alpha = st.sidebar.slider("Laplace Smoothing (alpha)", 0.0, 1.0, 0.0, 0.01)

# Convert to states
try:
    if method == "threshold":
        df_states = df_to_states(df.copy(), method="threshold", thresholds=thresholds)
    else:
        df_states = df_to_states(df.copy(), method="cluster", n_clusters=n_clusters, random_state=42)
    
    states = df_states["state"].tolist()
    
    # Estimate transition matrix
    P, labels, counts = estimate_transition_matrix(states, alpha=alpha)
    
    # Compute stationary distribution
    pi = stationary_distribution(P)
    
    # Check ergodicity
    ergodicity = check_ergodicity(P, labels)
    
except Exception as e:
    st.error(f"Error processing data: {e}")
    st.stop()

# Main content
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Data Overview")
    st.write(f"**Total days:** {len(df)}")
    st.write(f"**Date range:** {df['date'].min().date()} to {df['date'].max().date()}")
    st.write(f"**Unique states:** {len(labels)}")
    
    st.write("\n**State Distribution:**")
    state_counts = pd.Series(states).value_counts()
    st.bar_chart(state_counts)

with col2:
    st.subheader("🔍 Model Properties")
    st.write(f"**Transition matrix shape:** {P.shape[0]} × {P.shape[1]}")
    st.write(f"**Irreducible:** {'✓ Yes' if ergodicity['irreducible'] else '✗ No'}")
    st.write(f"**Aperiodic:** {'✓ Yes' if ergodicity['aperiodic'] else '✗ No'}")
    if ergodicity['irreducible'] and ergodicity['aperiodic']:
        st.success("✓ Chain is ERGODIC")
    else:
        st.warning("⚠ Chain is not ergodic")
    
    # Persistence baseline
    persistence_acc = persistence_baseline_accuracy(states)
    st.write(f"**Persistence baseline accuracy:** {persistence_acc:.2%}")

# Transition Matrix Visualization
st.subheader("🔄 Transition Probability Matrix")
fig = plot_transition_heatmap(P, labels)
st.pyplot(fig)

# Stationary Distribution
st.subheader("📈 Stationary Distribution")
col1, col2 = st.columns([2, 1])

with col1:
    fig = plot_stationary(pi, labels)
    st.pyplot(fig)

with col2:
    st.write("**Long-term probabilities:**")
    for state, prob in zip(labels, pi):
        st.write(f"{state}: {prob:.3f}")

# Next-Day Prediction
st.subheader("🔮 Next-Day Prediction")
col1, col2, col3 = st.columns(3)

latest_state = states[-1]
latest_date = df['date'].max()

with col1:
    st.write(f"**Latest date:** {latest_date.date()}")
    st.write(f"**Current state:** {latest_state}")

with col2:
    st.write("**Deterministic Prediction:**")
    pred_det, _ = predict_next_day(latest_state, P, labels, mode='det')
    st.success(f"**{pred_det}**")

with col3:
    st.write("**Probabilistic Prediction:**")
    pred_prob, probs = predict_next_day(latest_state, P, labels, mode='prob')
    st.info(f"**{pred_prob}**")
    
    st.write("**Probabilities:**")
    for state, prob in zip(labels, probs):
        st.progress(prob, text=f"{state}: {prob:.3f}")

# Simulation
st.subheader("🎲 Markov Chain Simulation")
sim_steps = st.slider("Number of steps to simulate", 100, 2000, 1000, 100)
start_state_sim = st.selectbox("Start state", labels, index=labels.index(latest_state) if latest_state in labels else 0)

if st.button("Run Simulation"):
    with st.spinner("Simulating..."):
        simulated = simulate_chain(P, labels, start_state_sim, steps=sim_steps, rng_seed=42)
        
        # Plot
        fig = plot_simulated_sequence(simulated, title=f"Simulated Sequence ({sim_steps} steps)")
        st.pyplot(fig)
        
        # Statistics
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Simulated state distribution:**")
            sim_counts = pd.Series(simulated).value_counts(normalize=True).sort_index()
            st.bar_chart(sim_counts)
        
        with col2:
            st.write("**Comparison with stationary distribution:**")
            comparison_df = pd.DataFrame({
                "Simulated": [sim_counts.get(s, 0.0) for s in labels],
                "Stationary": pi,
            }, index=labels)
            comparison_df["Difference"] = (comparison_df["Simulated"] - comparison_df["Stationary"]).abs()
            st.dataframe(comparison_df.style.format("{:.3f}"))
        
        # Download option
        sim_df = pd.DataFrame({
            "step": range(len(simulated)),
            "state": simulated
        })
        csv = sim_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Simulated Sequence as CSV",
            data=csv,
            file_name=f"simulated_sequence_{sim_steps}steps.csv",
            mime="text/csv"
        )

# Footer
st.markdown("---")
st.markdown(
    "**Markov Chain Weather Prediction Engine** | "
    "Built with Python, Streamlit, and NumPy"
)

