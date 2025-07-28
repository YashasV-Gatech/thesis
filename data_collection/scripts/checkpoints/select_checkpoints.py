import pandas as pd
from pathlib import Path
from tqdm import tqdm

from ...envs.mapping import env_map

# For 50 items (indexed 0-49), these ranks correspond to percentiles.
POLICY_RANKS = {
    "expert": 49,    # Top-ranked
    "high": 34,      # 70th percentile
    "medium": 19,    # 40th percentile
    "low": 4,        # 10th percentile
}

CHECKPOINT_TIMESTEP_INTERVAL = 10000
TOTAL_TASKS = 50

def _select_policies(task_eval_df: pd.DataFrame, benchmark: str, task_id: int) -> list:
    """Selects policy checkpoints by quality."""
    # 1. Sort the DataFrame by score in ascending order.
    # This ensures that iloc[0] is the worst policy and iloc[49] is the best.
    sorted_df = task_eval_df.sort_values(by="score", ascending=True).reset_index(drop=True)

    # 2. Select policies by rank indices.
    final_records = []
    for quality, rank_index in POLICY_RANKS.items():
        # Select the policy data at the specified rank
        policy_data = sorted_df.iloc[rank_index]

        # 3. Format the selected policy into a record.
        checkpoint_id = int(policy_data['checkpoint_id'])
        timestep = (checkpoint_id + 1) * CHECKPOINT_TIMESTEP_INTERVAL

        record = {
            "benchmark": benchmark,
            "task_id": task_id,
            "quality": quality,
            "checkpoint_id": checkpoint_id,
            "score": policy_data['score'],
            "timestep": timestep,
            "checkpoint_path": policy_data['file_path']
        }
        final_records.append(record)
        
    return final_records


def main():
    """
    Main function to iterate through all benchmarks and tasks, select policies,
    and save the results to a master CSV file.
    """
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    eval_results_dir = project_root / "data_collection/results/checkpoint_evals"
    output_dir = project_root / "data_collection/results/aggregated"
    output_dir.mkdir(exist_ok=True)
    master_csv_path = output_dir / "selected_checkpoints.csv"

    all_benchmarks = list(env_map.keys())
    all_selected_policies = []

    with tqdm(total=len(all_benchmarks) * TOTAL_TASKS, desc="Processing tasks") as pbar:
        for benchmark in all_benchmarks:
            for task_id in range(TOTAL_TASKS):
                pbar.set_postfix_str(f"{benchmark}, task {task_id}")
                eval_csv_path = eval_results_dir / benchmark / f"{benchmark}_{task_id}_checkpoint_evals.csv"
                
                task_eval_df = pd.read_csv(eval_csv_path)
                
                task_policies = _select_policies(task_eval_df, benchmark, task_id)
                all_selected_policies.extend(task_policies)
                
                pbar.update(1)

    master_df = pd.DataFrame(all_selected_policies)
    master_df.to_csv(master_csv_path, index=False)

if __name__ == "__main__":
    main()