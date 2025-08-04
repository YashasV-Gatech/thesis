import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# --- Configuration ---
INPUT_CSV = Path(__file__).resolve().parent.parent.parent / "results/aggregated/offline_dataset_episode_returns.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "results/aggregated"

BENCHMARK_NAME_MAP = {
    "ant_dir": "Ant-Dir", "ant_param": "Ant-Param",
    "cheetah_vel": "Cheetah-Vel", "cheetah_param": "Cheetah-Param",
    "hopper_vel": "Hopper-Vel", "hopper_param": "Hopper-Param",
    "humanoid_dir": "Humanoid-Dir", "humanoid_param": "Humanoid-Param",
    "walker_vel": "Walker-Vel", "walker_param": "Walker-Param"
}
QUALITY_ORDER = ['Expert', 'High', 'Medium', 'Low', 'Mixed']
QUALITY_NAME_MAP = {
    'Expert': 'Expert', 'High': 'High', 'Medium': 'Medium', 
    'Low': 'Low', 'Mixed': 'Mixed'
}

def generate_returns_table(df: pd.DataFrame):
    """Calculates statistics on episode returns and prints a formatted LaTeX table."""
    print("\n--- Generating LaTeX Table for Dataset Returns ---")
    stats = df.groupby(['benchmark', 'quality'])['return'].agg(['mean', 'std']).reset_index()
    stats['formatted'] = stats.apply(lambda r: f"${r['mean']:.0f} \\pm {r['std']:.0f}$", axis=1)
    pivot = stats.pivot_table(index='benchmark', columns='quality', values='formatted', aggfunc='first')
    pivot.columns = pivot.columns.str.capitalize()
    pivot = pivot[[q for q in QUALITY_ORDER if q in pivot.columns]]
    pivot.index = pivot.index.map(BENCHMARK_NAME_MAP)
    pivot.index.name = "Benchmark"
    latex_string = pivot.to_latex(escape=False, column_format='lccccc')
    print("\nCopy the following LaTeX code into your appendix:\n")
    print(latex_string)
    print("-" * 50)


def generate_returns_point_plot(df: pd.DataFrame):
    """Generates and saves a point plot visualizing the mean and std. dev. of episode returns."""
    print(f"\n--- Generating Point Plot for Dataset Returns ---")

    # Define the desired order for the x-axis to group benchmarks logically.
    benchmark_order = [
        "Ant-Dir", "Ant-Param",
        "Cheetah-Vel", "Cheetah-Param",
        "Hopper-Vel", "Hopper-Param",
        "Humanoid-Dir", "Humanoid-Param",
        "Walker-Vel", "Walker-Param",
    ]

    # Prepare data for plotting and apply the custom order
    df['quality'] = pd.Categorical(df['quality'].str.capitalize(), categories=QUALITY_ORDER, ordered=True)
    df['benchmark'] = df['benchmark'].map(BENCHMARK_NAME_MAP)
    df['benchmark'] = pd.Categorical(df['benchmark'], categories=benchmark_order, ordered=True)

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(16, 9))

    sns.pointplot(
        data=df,
        x='benchmark',
        y='return',
        hue='quality',
        hue_order=QUALITY_ORDER,
        palette='viridis',
        errorbar='sd',
        dodge=0.4,
        linestyle='none',
        markers='o',
        ax=ax
    )

    ax.set_title("Average Episode Returns in Generated Datasets by Quality", fontsize=18, pad=20)
    ax.set_xlabel("Benchmark", fontsize=14)
    ax.set_ylabel("Average Episode Return", fontsize=14)
    ax.tick_params(axis='y', labelsize=12)
    ax.tick_params(axis='x', labelsize=12)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove() 

    fig.legend(
        handles,
        [QUALITY_NAME_MAP.get(label, label) for label in labels],
        title='Quality',
        fontsize=12,
        title_fontsize=14,
        loc='center left',
        bbox_to_anchor=(0.975, 0.75)
    )
    plt.subplots_adjust(right=0.975)

    output_path = OUTPUT_DIR / "dataset_return_distributions.pdf"
    plt.savefig(output_path, bbox_inches='tight')
    
    print(f"✅ Plot saved successfully to: {output_path}")
    print("-" * 50)


def main():
    """Main function to load the analyzed data and generate the appendix visuals."""
    if not INPUT_CSV.exists():
        print(f"ERROR: Analysis CSV file not found at {INPUT_CSV}")
        print("Please run the `verify_and_analyze_datasets.py` script first.")
        return

    df = pd.read_csv(INPUT_CSV)
    
    generate_returns_table(df)
    generate_returns_point_plot(df)


if __name__ == "__main__":
    main()