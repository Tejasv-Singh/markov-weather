"""
Command-line interface for Markov weather prediction pipeline.
"""

import argparse
import logging
import sys
from pathlib import Path

from .data import load_csv
from .states import df_to_states
from .estimation import estimate_transition_matrix, stationary_distribution, log_likelihood
from .simulation import simulate_chain
from .visuals import plot_transition_heatmap, plot_stationary, plot_simulated_sequence

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Markov Chain Weather Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with threshold method
  python -m markov_weather.cli --data data/sample_daily_weather.csv --method threshold

  # With simulation
  python -m markov_weather.cli --data data/sample_daily_weather.csv --method threshold --simulate 1000

  # With clustering
  python -m markov_weather.cli --data data/sample_daily_weather.csv --method cluster --n-clusters 5
        """
    )
    
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to CSV file with weather data",
    )
    
    parser.add_argument(
        "--method",
        type=str,
        choices=["threshold", "cluster"],
        default="threshold",
        help="State mapping method (default: threshold)",
    )
    
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=5,
        help="Number of clusters for cluster method (default: 5)",
    )
    
    parser.add_argument(
        "--simulate",
        type=int,
        default=0,
        help="Number of steps to simulate (default: 0, no simulation)",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for plots and results (default: output)",
    )
    
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Laplace smoothing parameter (default: 0.0)",
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    try:
        # Load data
        logger.info(f"Loading data from {args.data}")
        df = load_csv(args.data)
        
        # Convert to states
        logger.info(f"Converting to states using {args.method} method")
        if args.method == "cluster":
            df = df_to_states(df, method="cluster", n_clusters=args.n_clusters)
        else:
            df = df_to_states(df, method="threshold")
        
        states = df["state"].tolist()
        logger.info(f"State distribution: {df['state'].value_counts().to_dict()}")
        
        # Estimate transition matrix
        logger.info("Estimating transition matrix")
        P, labels, counts = estimate_transition_matrix(states, alpha=args.alpha)
        
        logger.info(f"Transition matrix shape: {P.shape}")
        logger.info(f"States: {labels}")
        
        # Compute stationary distribution
        logger.info("Computing stationary distribution")
        pi = stationary_distribution(P)
        logger.info(f"Stationary distribution: {dict(zip(labels, pi))}")
        
        # Compute log-likelihood
        ll = log_likelihood(states, P, labels)
        logger.info(f"Log-likelihood: {ll:.4f}")
        
        # Save plots
        logger.info("Generating plots")
        fig1 = plot_transition_heatmap(P, labels)
        fig1.savefig(output_dir / "transition_heatmap.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved transition heatmap to {output_dir / 'transition_heatmap.png'}")
        
        fig2 = plot_stationary(pi, labels)
        fig2.savefig(output_dir / "stationary_distribution.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved stationary distribution to {output_dir / 'stationary_distribution.png'}")
        
        # Simulation
        if args.simulate > 0:
            logger.info(f"Simulating {args.simulate} steps")
            start_state = states[-1]  # Start from last observed state
            simulated = simulate_chain(P, labels, start_state, steps=args.simulate, rng_seed=42)
            
            fig3 = plot_simulated_sequence(simulated, title=f"Simulated Sequence ({args.simulate} steps)")
            fig3.savefig(output_dir / "simulated_sequence.png", dpi=150, bbox_inches="tight")
            logger.info(f"Saved simulated sequence to {output_dir / 'simulated_sequence.png'}")
            
            # Save simulated sequence as CSV
            import pandas as pd
            sim_df = pd.DataFrame({"step": range(len(simulated)), "state": simulated})
            sim_df.to_csv(output_dir / "simulated_sequence.csv", index=False)
            logger.info(f"Saved simulated sequence CSV to {output_dir / 'simulated_sequence.csv'}")
        
        logger.info("Pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

