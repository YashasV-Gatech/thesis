import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ...envs.mapping import env_map

TRAIN_TASK_END_ID = 39
REWARD_TAG = 'rollout/ep_rew_mean'

def parse_tensorboard(log_path: Path) -> pd.DataFrame:
    """Parses a TensorBoard event file."""
    try:
        event_acc = EventAccumulator(str(log_path), size_guidance={'scalars': 0})
        event_acc.Reload()

        if REWARD_TAG not in event_acc.Tags()['scalars']:
            return pd.DataFrame()
        
        reward_events = event_acc.Scalars(REWARD_TAG)
        
        df = pd.DataFrame([
            {'step': event.step, 'return': event.value} for event in reward_events
        ])
        return df
    except Exception as e:
        print(f"Error processing {log_path}: {e}")
        return pd.DataFrame()

def _plot_single_figure(
    task_dfs: dict, 
    title: str, 
    output_path: Path, 
    colors: list,
    y_lims: tuple
):
    """Helper function to create and save one plot for a given set of tasks."""
    
    # Create a new, single figure for this plot
    plt.figure(figsize=(8, 6))
    ax = plt.gca() # Get current axis

    for task_id, df in task_dfs.items():
        ax.plot(df['step'], df['return'], color=colors[task_id], alpha=0.7, linewidth=1.5)

    # --- Formatting ---
    ax.set_title(title, fontsize=16)
    ax.set_ylabel('Returns', fontsize=12)
    ax.set_xlabel('Timesteps (1e5)', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e5:.1f}'))
    
    # Apply the consistent y-axis limits
    ax.set_ylim(y_lims)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close() # Close the figure to free up memory
    print(f"Plot saved to {output_path}")


def generate_individual_plots(benchmark: str, project_root: Path):
    """
    Creates two separate plot files (train and test) for a benchmark.
    """
    logs_dir = project_root / f"data_collection/logs/policy_training/{benchmark}"
    if not logs_dir.exists():
        raise FileNotFoundError(f"Logs directory not found: {logs_dir}")

    # --- 1. Load all data and find global y-axis range for consistency ---
    all_task_dfs = {}
    max_return, min_return = -np.inf, np.inf

    for task_id in range(50):
        task_log_dir = logs_dir / f"{benchmark}_{task_id}"
        event_files = list(task_log_dir.rglob("events.out.tfevents.*"))
        
        if not event_files:
            continue

        df = parse_tensorboard(event_files[0])
        if df.empty:
            continue
        
        all_task_dfs[task_id] = df

        if not df['return'].isna().all():
            current_max = df['return'].max()
            current_min = df['return'].min()
            if np.isfinite(current_max) and np.isfinite(current_min):
                max_return = max(max_return, current_max)
                min_return = min(min_return, current_min)
    
    if not all_task_dfs:
        print(f"No data found for benchmark {benchmark}. Exiting.")
        return

    y_lims = (min_return, max_return)
    if np.isfinite(max_return) and np.isfinite(min_return) and max_return > min_return:
        y_padding = (max_return - min_return) * 0.05
        y_lims = (min_return - y_padding, max_return + y_padding)
    
    # --- 2. Prepare shuffled colors ---
    num_tasks = 50
    colors = plt.cm.hsv(np.linspace(0, 1, num_tasks))
    np.random.seed(0)
    np.random.shuffle(colors)

    # --- 3. Split data and generate plots ---
    train_dfs = {k: v for k, v in all_task_dfs.items() if k <= TRAIN_TASK_END_ID}
    test_dfs = {k: v for k, v in all_task_dfs.items() if k > TRAIN_TASK_END_ID}

    benchmark_name_map = {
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
    output_dir = project_root / "data_collection/results/figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot Train Tasks
    train_title = f'{benchmark_name_map[benchmark]} (Train Tasks)'
    train_output_path = output_dir / f"{benchmark}_train_curves.png"
    _plot_single_figure(train_dfs, train_title, train_output_path, colors, y_lims)

    # Plot Test Tasks
    test_title = f'{benchmark_name_map[benchmark]} (Test Tasks)'
    test_output_path = output_dir / f"{benchmark}_test_curves.png"
    _plot_single_figure(test_dfs, test_title, test_output_path, colors, y_lims)


def main():
    parser = argparse.ArgumentParser(description="Generate individual train/test learning curve plots from TensorBoard logs.")
    parser.add_argument("--benchmark", type=str, required=True, choices=env_map.keys(), help="The benchmark to plot.")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent.parent
    generate_individual_plots(args.benchmark, project_root)

if __name__ == "__main__":
    main()