# experiments/scripts/analysis/analyze_sweep.py

import pandas as pd
from pathlib import Path

def analyze_sweep_results():
    """
    Parses all sweep result files, finds the best hyperparameter,
    and prints a summary table for the paper's appendix.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    results_root = project_root / "results/non_meta_rl/td3_bc"
    
    print(f"--- Analyzing Sweep Results in: {results_root} ---")
    
    all_final_returns = []
    
    # Find all evaluation curve CSVs
    csv_files = list(results_root.glob("**/task_40/*_eval_curve.csv"))
    
    if not csv_files:
        print("ERROR: No sweep result files found. Did you run the sweep?")
        return

    for file in csv_files:
        # Extract params from filename, e.g., "quality_mixed_alpha_2.5_seed_0_eval_curve.csv"
        parts = file.name.split('_')
        quality = parts[1]
        alpha = float(parts[3])
        seed = int(parts[5])
        benchmark = file.parent.parent.name

        df = pd.read_csv(file)
        # Get the final performance at the end of training
        final_return = df.iloc[-1]['eval_return_mean']
        
        all_final_returns.append({
            "benchmark": benchmark,
            "quality": quality,
            "alpha": alpha,
            "seed": seed,
            "final_return": final_return
        })
        
    if not all_final_returns:
        print("No data loaded. Exiting.")
        return

    # --- Create Summary Table ---
    results_df = pd.DataFrame(all_final_returns)
    
    # Group by alpha, then calculate mean and std of final returns across all benchmarks and seeds
    summary = results_df.groupby('alpha')['final_return'].agg(['mean', 'std']).reset_index()
    summary = summary.sort_values(by='mean', ascending=False)
    
    best_alpha = summary.iloc[0]['alpha']
    
    print("\n--- Hyperparameter Sweep Summary ---")
    print(f"The best performing alpha is: {best_alpha}\n")
    print("Results table for appendix (copy-paste the Markdown below):")
    
    # Format for easy pasting into a paper
    summary['Mean Return (± Std)'] = summary.apply(
        lambda row: f"{row['mean']:.1f} ± {row['std']:.1f}", axis=1
    )
    summary_table = summary[['alpha', 'Mean Return (± Std)']]
    
    print(summary_table.to_markdown(index=False))
    print("\n------------------------------------")

if __name__ == "__main__":
    analyze_sweep_results()