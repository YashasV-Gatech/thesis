import argparse
import numpy as np
import pandas as pd
import torch
import os

from pathlib import Path
from stable_baselines3 import SAC

from ...envs.mapping import env_map
from .utils import get_task

N_EVAL_EPISODES = 10
EVAL_SEED = 0

def evaluate_policy(env, model):
    """Evaluates a policy and returns the average undiscounted return."""
    episode_returns = []
    for _ in range(N_EVAL_EPISODES):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        episode_returns.append(total_reward)
    return np.mean(episode_returns)

def evaluate_single_task(benchmark: str, task_id: int, project_root: Path, configs_path: Path):
    """Evaluates all checkpoints for a single specified task."""
    print(f"  Evaluating Task {task_id}...")
    checkpoints_base_dir = project_root / "data_collection/results/checkpoint_policies" / benchmark
    evals_output_dir = project_root / "data_collection/results/checkpoint_evals" / benchmark
    evals_output_dir.mkdir(parents=True, exist_ok=True)
    
    task_checkpoint_dir = checkpoints_base_dir / f"{benchmark}_{task_id}"
    if not task_checkpoint_dir.exists():
        print(f"  -> Checkpoint directory not found for task {task_id}. Skipping.")
        return

    checkpoint_files = sorted(list(task_checkpoint_dir.glob("*.zip")))
    if not checkpoint_files:
        print(f"  -> No checkpoints found for task {task_id}. Skipping.")
        return
        
    eval_results = []
    eval_env = get_task(benchmark, task_id, configs_path)
    eval_env.reset(seed=EVAL_SEED)
    torch.manual_seed(EVAL_SEED)

    for ckpt_path in checkpoint_files:
        model = SAC.load(ckpt_path, env=eval_env)
        avg_return = evaluate_policy(eval_env, model)
        ckpt_idx = int(ckpt_path.stem.split('_')[-1])
        eval_results.append({
            "checkpoint_id": ckpt_idx, "score": avg_return, "file_path": str(ckpt_path)
        })

    eval_env.close()

    if eval_results:
        results_df = pd.DataFrame(eval_results).sort_values(by="checkpoint_id")
        csv_path = evals_output_dir / f"{benchmark}_{task_id}_checkpoint_evals.csv"
        results_df.to_csv(csv_path, index=False)
        print(f"  -> Saved {len(eval_results)} evaluation results to {csv_path.name}")


def main(benchmark: str, task_id: int, gpu: int):
    """Evaluates checkpoints for a given benchmark. Can evaluate a single task or all tasks."""
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"--- Running on GPU: {gpu} ---")

    project_root = Path(__file__).parent.parent.parent.parent
    configs_path = project_root / "data_collection/configs"
    
    if task_id is not None:
        print(f"--- Starting Evaluation for Benchmark: {benchmark}, Task: {task_id} ---")
        evaluate_single_task(benchmark, task_id, project_root, configs_path)
        print(f"--- Finished Evaluation for Benchmark: {benchmark}, Task: {task_id} ---")
    else:
        print(f"--- Starting Sequential Evaluation for all tasks in Benchmark: {benchmark} ---")
        csv_filename = f"{benchmark}.csv"
        num_tasks = len(pd.read_csv(configs_path / csv_filename))
        for i in range(num_tasks):
            evaluate_single_task(benchmark, i, project_root, configs_path)
        print(f"--- Finished Sequential Evaluation for all tasks in Benchmark: {benchmark} ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SAC checkpoints for a benchmark.")
    parser.add_argument("--benchmark", type=str, required=True, choices=env_map.keys())
    parser.add_argument("--task_id", type=int, required=False, default=None, help="Specify a single task ID to evaluate.")
    parser.add_argument("--gpu", type=int, required=False, default=None, help="Specify a GPU to run on.")
    args = parser.parse_args()
    main(benchmark=args.benchmark, task_id=args.task_id, gpu=args.gpu)