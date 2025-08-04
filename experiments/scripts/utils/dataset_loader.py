import h5py
import numpy as np
from pathlib import Path
from tqdm import tqdm

def load_dataset(dataset_path: Path) -> dict:
    """
    Loads an HDF5 dataset and concatenates all episodes into a single buffer.

    This function is designed to read the specific HDF5 format created by the
    data_collection pipeline. It iterates through each episode, stacks the
    transition data, and returns it as a dictionary of large NumPy arrays.
    """
    print(f"Loading dataset from: {dataset_path}")
    
    all_obs, all_actions, all_rewards = [], [], []
    all_next_obs, all_terminals, all_timeouts = [], [], []

    with h5py.File(dataset_path, 'r') as f:
        for episode_key in tqdm(f.keys(), desc="  Processing episodes"):
            episode = f[episode_key]
            all_obs.append(episode['observations'][:])
            all_actions.append(episode['actions'][:])
            all_rewards.append(episode['rewards'][:].reshape(-1, 1)) # Ensure shape is (N, 1)
            all_next_obs.append(episode['next_observations'][:])
            all_terminals.append(episode['terminals'][:].reshape(-1, 1)) # Ensure shape is (N, 1)
            all_timeouts.append(episode['timeouts'][:].reshape(-1, 1)) # Ensure shape is (N, 1)

    return {
        'observations': np.concatenate(all_obs, axis=0).astype(np.float32),
        'actions': np.concatenate(all_actions, axis=0).astype(np.float32),
        'rewards': np.concatenate(all_rewards, axis=0).astype(np.float32),
        'next_observations': np.concatenate(all_next_obs, axis=0).astype(np.float32),
        'terminals': np.concatenate(all_terminals, axis=0).astype(np.bool_),
        'timeouts': np.concatenate(all_timeouts, axis=0).astype(np.bool_),
    }