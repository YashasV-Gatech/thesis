import argparse
import os
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from ...envs.mapping import env_map
from .utils import get_task

SAC_HYPERPARAMS = {
    "learning_rate": 3e-4,
    "tau": 0.005,
    "gamma": 0.99,
    "ent_coef": "auto_0.2",
    "batch_size": 256,
    "learning_starts": 10000,
}
TOTAL_TIMESTEPS = 500_000
CHECKPOINT_FREQ = 10_000

class CustomCheckpointCallback(BaseCallback):
    """Saves checkpoints with indexed filenames."""
    def __init__(self, save_freq: int, save_path: str, name_prefix: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = Path(save_path)
        self.name_prefix = name_prefix

    def _init_callback(self) -> None:
        self.save_path.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls > 0 and self.n_calls % self.save_freq == 0:
            checkpoint_idx = (self.n_calls // self.save_freq) - 1
            file_name = f"{self.name_prefix}_checkpoint_{checkpoint_idx}.zip"
            file_path = self.save_path / file_name
            self.model.save(file_path)
        return True

def main(benchmark: str, task_id: int, gpu: int):
    """Main training loop for generating checkpoints for a single task."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    
    project_root = Path(__file__).parent.parent.parent.parent
    configs_path = project_root / "data_collection/configs"
    log_dir = project_root / "data_collection/logs/policy_training" / benchmark / f"{benchmark}_{task_id}"
    checkpoint_dir = project_root / "data_collection/results/checkpoint_policies" / benchmark / f"{benchmark}_{task_id}"
    tensorboard_dir = log_dir / f"{benchmark}_{task_id}_tensorboard"

    log_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    print(f"--- Starting Checkpoint Generation for Task {task_id} on GPU {gpu} ---")
    
    train_env = get_task(benchmark, task_id, configs_path)
    
    checkpoint_callback = CustomCheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=str(checkpoint_dir), name_prefix=f"{benchmark}_{task_id}"
    )
    
    model = SAC(
        policy="MlpPolicy", 
        env=train_env,  
        verbose=1, 
        tensorboard_log=str(tensorboard_dir), 
        **SAC_HYPERPARAMS
    )
    
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS, 
        callback=checkpoint_callback
    )
    
    train_env.close()
    print(f"--- Finished Checkpoint Generation for Task {task_id} ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SAC checkpoints for a given task.")
    parser.add_argument("--benchmark", type=str, required=True, choices=env_map.keys())
    parser.add_argument("--task_id", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    main(benchmark=args.benchmark, task_id=args.task_id, gpu=args.gpu)