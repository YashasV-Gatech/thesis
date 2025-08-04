# data_collection/scripts/data/collect_task_datasets.py

import argparse
import os
import pandas as pd
import numpy as np
import h5py
import random

from pathlib import Path
from tqdm import tqdm
from stable_baselines3 import SAC

from ...envs.mapping import env_map
from ..checkpoints.utils import get_task

# --- Configuration ---
EPISODE_LENGTH = 200
NUM_EPISODES = 100
MIXED_DATASET_COMPOSITION = {
    'expert': 10,
    'high': 30,
    'medium': 30,
    'low': 30
}

def collect_episodes(model, env, n_episodes: int, quality: str):
    """Collects n episodes using a given policy."""
    episodes = []
    
    for _ in tqdm(range(n_episodes), desc=f"  Collecting '{quality}' episodes"):
        obs, _ = env.reset()
        
        obs_list, act_list, rew_list = [obs], [], []
        next_obs_list, term_list, trunc_list = [], [], []

        for _ in range(EPISODE_LENGTH):
            action, _ = model.predict(obs, deterministic=True)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            
            act_list.append(action)
            rew_list.append(reward)
            next_obs_list.append(next_obs)
            term_list.append(terminated)
            trunc_list.append(truncated)
            
            obs = next_obs
            obs_list.append(obs)
        
        obs_list.pop()

        episode_data = {
            'observations': np.array(obs_list, dtype=np.float32),
            'actions': np.array(act_list, dtype=np.float32),
            'rewards': np.array(rew_list, dtype=np.float32),
            'next_observations': np.array(next_obs_list, dtype=np.float32),
            'terminals': np.array(term_list, dtype=np.bool_),
            'timeouts': np.array(trunc_list, dtype=np.bool_),
        }
        episodes.append(episode_data)
        
    return episodes

def save_episodes_to_hdf5(filepath: Path, episodes: list, metadata: dict):
    """Saves a list of episode dictionaries to a single HDF5 file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(filepath, 'w') as f:
        for key, value in metadata.items():
            f.attrs[key] = value
            
        for i, episode_data in enumerate(episodes):
            episode_group = f.create_group(f"episode_{i}")
            for key, data in episode_data.items():
                episode_group.create_dataset(key, data=data, compression='gzip')
    print(f"  -> Saved dataset to {filepath.relative_to(filepath.parent.parent)}")

def main(benchmark: str, task_id: int, gpu: int):
    """Generates all 5 dataset types for a single benchmark and task."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    print(f"--- Starting Dataset Generation for {benchmark}, Task {task_id} on GPU {gpu} ---")
    
    project_root = Path(__file__).parent.parent.parent.parent
    configs_path = project_root / "data_collection/configs"
    selected_checkpoints_csv = project_root / "data_collection/results/aggregated/selected_checkpoints.csv"
    output_base_dir = project_root / "data_collection/results/data" / benchmark / f"task_{task_id}"
    
    all_policies_df = pd.read_csv(selected_checkpoints_csv)
    
    task_policies_df = all_policies_df[
        (all_policies_df['benchmark'] == benchmark) & (all_policies_df['task_id'] == task_id)
    ]
    
    if len(task_policies_df) != 4:
        raise ValueError(f"Expected 4 policies for {benchmark} task {task_id}, found {len(task_policies_df)}.")
    
    policy_info = {row['quality']: {'path': row['checkpoint_path']} for _, row in task_policies_df.iterrows()}
    
    env = get_task(benchmark, task_id, configs_path)
    
    print("\n[Phase 1/2] Generating single-quality datasets...")
    for quality, info in policy_info.items():
        model = SAC.load(info['path'], env=env)
        
        episodes = collect_episodes(model, env, NUM_EPISODES, quality)
        
        output_path = output_base_dir / f"{benchmark}_{task_id}_{quality}.hdf5"
        metadata = {
            'benchmark': benchmark,
            'task_id': task_id,
            'quality': quality,
            'num_episodes': len(episodes),
            **env.unwrapped.task
        }
        
        save_episodes_to_hdf5(output_path, episodes, metadata)

    print("\n[Phase 2/2] Generating mixed-quality dataset...")
    mixed_episodes = []
    
    for quality, n_episodes in MIXED_DATASET_COMPOSITION.items():
        info = policy_info[quality]
        model = SAC.load(info['path'], env=env)
        
        eps = collect_episodes(model, env, n_episodes, f"mixed ({quality})")
        mixed_episodes.extend(eps)

    random.seed(0)
    random.shuffle(mixed_episodes)

    output_path = output_base_dir / f"{benchmark}_{task_id}_mixed.hdf5"
    metadata = {
        'benchmark': benchmark,
        'task_id': task_id,
        'quality': 'mixed',
        'num_episodes': len(mixed_episodes),
        **env.unwrapped.task
    }
    save_episodes_to_hdf5(output_path, mixed_episodes, metadata)
    
    env.close()
    print(f"\n--- Finished All Dataset Generation for {benchmark}, Task {task_id} ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate offline datasets for a specific task.")
    parser.add_argument("--benchmark", type=str, required=True, choices=env_map.keys())
    parser.add_argument("--task_id", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    main(benchmark=args.benchmark, task_id=args.task_id, gpu=args.gpu)