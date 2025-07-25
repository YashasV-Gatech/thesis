import pandas as pd
import gymnasium as gym
from pathlib import Path

from ...envs.mapping import env_map

MAX_EPISODE_STEPS = 200

def get_task(benchmark: str, task_id: int, configs_path: Path) -> gym.Env:
    """Creates a task environment given a benchmark and task ID."""
    if benchmark not in env_map:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    EnvWrapperClass, csv_filename, wrapper_kwargs = env_map[benchmark]
    csv_path = configs_path / csv_filename
    tasks_df = pd.read_csv(csv_path)
    task_row = tasks_df[tasks_df["task_id"] == task_id]
    if task_row.empty:
        raise ValueError(f"Task ID {task_id} not found in {csv_path}")
    task_config = task_row.to_dict("records")[0]
    env = EnvWrapperClass(**wrapper_kwargs, task=task_config)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)
    return env