import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# --- Configuration (No Changes) ---
BENCHMARK_NAME_MAP = {
    "ant_dir": "Ant-Dir",
    "ant_param": "Ant-Param",
    "cheetah_vel": "Cheetah-Vel",
    "cheetah_param": "Cheetah-Param",
    "hopper_vel": "Hopper-Vel",
    "hopper_param": "Hopper-Param",
    "humanoid_dir": "Humanoid-Dir",
    "humanoid_param": "Humanoid-Param",
    "walker_vel": "Walker-Vel",
    "walker_param": "Walker-Param"
}

QUALITY_ORDER = ['expert', 'high', 'medium', 'low']
QUALITY_NAME_MAP = {
    'expert': 'Expert',
    'high': 'High',
    'medium': 'Medium',
    'low': 'Low'
}

def generate_markdown_table(df: pd.DataFrame, output_path: Path):
    """
    Calculates statistics and saves a formatted Markdown table to a file.
    """
    print(f"\n--- Generating Markdown Table ---")

    stats_df = df.groupby(['benchmark', 'quality'])['timestep_k'].agg(['mean', 'std']).reset_index()
    stats_df['formatted_stats'] = stats_df.apply(
        lambda row: f"{row['mean']:.0f}K ± {row['std']:.0f}K", axis=1
    )
    pivoted_table = stats_df.pivot_table(
        index='benchmark',
        columns='quality',
        values='formatted_stats',
        aggfunc='first'
    )
    pivoted_table = pivoted_table[QUALITY_ORDER]
    pivoted_table = pivoted_table.rename(columns=QUALITY_NAME_MAP)
    
    pivoted_table.index.name = "Benchmark"

    # Define the desired order and reindex the table rows.
    benchmark_order = [
        "Ant-Dir", "Ant-Param",
        "Cheetah-Vel", "Cheetah-Param",
        "Hopper-Vel", "Hopper-Param",
        "Humanoid-Dir", "Humanoid-Param",
        "Walker-Vel", "Walker-Param",
    ]
    pivoted_table = pivoted_table.reindex(benchmark_order)

    # Prepare content for the markdown file
    caption = "Table X: Mean Training Timesteps (± Std. Dev.) for Selected Policy Qualities. Timesteps are measured in thousands (K)."
    table_string = pivoted_table.to_markdown()
    markdown_content = f"{caption}\n\n{table_string}\n"
    
    output_path.write_text(markdown_content)
    print(f"✅ Markdown table saved successfully to: {output_path}")
    print("-" * 50)


def generate_point_plot(df: pd.DataFrame, output_path: Path):
    """
    Generates and saves a point plot visualizing the timestep distributions.
    """
    print(f"\n--- Generating Point Plot ---")

    # Define the desired order and apply it to the 'benchmark' column for plotting.
    benchmark_order = [
        "Ant-Dir", "Ant-Param",
        "Cheetah-Vel", "Cheetah-Param",
        "Hopper-Vel", "Hopper-Param",
        "Humanoid-Dir", "Humanoid-Param",
        "Walker-Vel", "Walker-Param",
    ]
    df['benchmark'] = pd.Categorical(df['benchmark'], categories=benchmark_order, ordered=True)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(16, 9))

    sns.pointplot(
        data=df,
        x='benchmark',
        y='timestep_k',
        hue='quality',
        hue_order=QUALITY_ORDER,
        palette='viridis',
        errorbar='sd',
        dodge=0.4,
        linestyle='none',
        markers='o',
        ax=ax
    )

    ax.set_title("Average Timesteps for Checkpoint Quality, by Benchmark", fontsize=18, pad=20)
    ax.set_xlabel("Benchmark", fontsize=14)
    ax.set_ylabel("Timesteps (in Thousands)", fontsize=14)
    ax.tick_params(axis='y', labelsize=12) 

    ax.tick_params(axis='x', labelsize=12)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove() 

    fig.legend(
        handles,
        [QUALITY_NAME_MAP[label] for label in labels],
        title='Quality',
        fontsize=12,
        title_fontsize=14,
        loc='center left',
        bbox_to_anchor=(0.975, 0.75)
    )
    
    plt.subplots_adjust(right=0.975)
    plt.savefig(output_path, bbox_inches='tight')
    
    print(f"✅ Plot saved successfully to: {output_path}")
    print("-" * 50)


def main():
    """
    Main function to load data and generate appendix visuals.
    """
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    input_csv_path = project_root / "data_collection/results/aggregated/selected_checkpoints.csv"
    output_dir = project_root / "data_collection/results/aggregated"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_output_path = output_dir / "policy_quality_vs_timesteps.pdf"
    table_output_path = output_dir / "summary_table.md"

    if not input_csv_path.exists():
        print(f"ERROR: Master CSV file not found at {input_csv_path}")
        print("Please run `select_checkpoints.py` first.")
        return

    df = pd.read_csv(input_csv_path)
    df['timestep_k'] = df['timestep'] / 1000
    
    # Map to the pretty names used in the ordering list
    df['benchmark'] = df['benchmark'].map(BENCHMARK_NAME_MAP)

    generate_markdown_table(df, table_output_path)
    generate_point_plot(df, plot_output_path)


if __name__ == "__main__":
    main()