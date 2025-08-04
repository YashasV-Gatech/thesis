# experiments/baselines/non_meta_rl/td3_bc/train.py

import argparse
import os
import uuid
import pandas as pd
import numpy as np
import torch
from pathlib import Path
import corl.algorithms as algorithms

# Assumes the 'thesis' directory is in the Python path via `python -m` execution
from data_collection.scripts.checkpoints.utils import get_task
from experiments.scripts.utils.dataset_loader import load_dataset

# --- Configuration (Updated) ---
EVAL_FREQ = 100        # Evaluate every 100 training steps for higher-res curves
N_EVAL_EPISODES = 20   # Number of episodes for a stable performance estimate
TRAINING_STEPS = 10_000 # As per your experimental protocol

def evaluate_policy(policy, env, n_episodes=N_EVAL_EPISODES):
    """Evaluates the policy and returns the average undiscounted return."""
    returns = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = policy.select_action(np.array(obs), evaluate=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        returns.append(total_reward)
    return np.mean(returns), np.std(returns)

def main(args):
    """Main training and evaluation loop for a single TD3+BC run."""
    run_id = str(uuid.uuid4())[:8]
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Starting TD3+BC Run on Device: {device} | Run ID: {run_id} ---")
    print(f"Args: {args}")

    project_root = Path(__file__).resolve().parent.parent.parent.parent.parent
    
    # --- 1. Setup Paths (Updated for Granularity) ---
    # A more organized results structure
    results_dir = project_root / f"experiments/results/non_meta_rl/td3_bc/{args.benchmark}/task_{args.task_id}"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    data_path = project_root / f"data_collection/results/data/{args.benchmark}/task_{args.task_id}/{args.benchmark}_{args.task_id}_{args.dataset_quality}.hdf5"

    if not data_path.exists():
        print(f"ERROR: Dataset not found at {data_path}. Skipping.")
        return

    # --- 2. Load Data and Env ---
    dataset = load_dataset(data_path)
    configs_path = project_root / "data_collection/configs"
    eval_env = get_task(args.benchmark, args.task_id, configs_path)
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    eval_env.reset(seed=args.seed)

    # --- 3. Initialize Agent ---
    state_dim = eval_env.observation_space.shape[0]
    action_dim = eval_env.action_space.shape[0]
    max_action = float(eval_env.action_space.high[0])

    policy = algorithms.TD3_BC(
        state_dim=state_dim, action_dim=action_dim, max_action=max_action,
        device=device, alpha=args.alpha,
    )

    # --- 4. Training and Evaluation Loop (Updated to log metrics) ---
    eval_results = []
    metric_results = []
    for t in range(int(TRAINING_STEPS)):
        # The train function returns a dict of internal losses
        metrics = policy.train(dataset, batch_size=256)
        metrics['training_step'] = t + 1
        metric_results.append(metrics)

        if (t + 1) % EVAL_FREQ == 0:
            avg_return, std_return = evaluate_policy(policy, eval_env)
            print(f"Step: {t+1}/{TRAINING_STEPS} | Eval Return: {avg_return:.2f} +/- {std_return:.2f}")
            
            eval_results.append({
                "training_step": t + 1, "eval_return_mean": avg_return, "eval_return_std": std_return
            })
    
    # --- 5. Save All Artifacts (Updated) ---
    run_prefix = f"quality_{args.dataset_quality}_alpha_{args.alpha}_seed_{args.seed}"
    
    # Save evaluation learning curve
    if eval_results:
        eval_df = pd.DataFrame(eval_results)
        eval_df.to_csv(results_dir / f"{run_prefix}_eval_curve.csv", index=False)
        print(f"Evaluation curve saved to {results_dir.name}/{run_prefix}_eval_curve.csv")

    # Save internal training metrics
    if metric_results:
        metric_df = pd.DataFrame(metric_results)
        metric_df.to_csv(results_dir / f"{run_prefix}_metrics.csv", index=False)
        print(f"Internal metrics saved to {results_dir.name}/{run_prefix}_metrics.csv")

    # Save the final trained model
    model_path = results_dir / f"{run_prefix}_model.pt"
    policy.save(model_path)
    print(f"Final model saved to {results_dir.name}/{run_prefix}_model.pt")
    
    eval_env.close()
    print(f"--- Finished TD3+BC Run | ID: {run_id} ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a single TD3+BC experiment.")
    parser.add_argument("--benchmark", type=str, required=True)
    parser.add_argument("--task_id", type=int, required=True)
    parser.add_argument("--dataset_quality", type=str, required=True, choices=['low', 'medium', 'high', 'expert', 'mixed'])
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()
    main(args)