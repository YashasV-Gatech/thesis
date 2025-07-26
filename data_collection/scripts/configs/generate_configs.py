import pandas as pd
import numpy as np
from pathlib import Path

def generate_ant_dir_config(output_path: Path):
    """Generates config for Ant-Dir: target direction from U[0, 2*pi)."""
    print(f"Generating Ant-Dir config...")
    goal_directions_rad = np.random.uniform(0, 2 * np.pi, size=50)
    tasks_df = pd.DataFrame({
        'task_id': range(50),
        'direction': goal_directions_rad
    })
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Ant-Dir config saved")

def generate_ant_param_config(output_path: Path):
    """Generates config for Ant-Param: mass, damping, friction scaled from Log-Uniform(1.25^-2.5, 1.25^2.5)."""
    print(f"Generating Ant-Param config...")
    task_data = {'task_id': range(50)}
    param_names = ['mass', 'damping', 'friction']
    for param_name in param_names:
        exponents = np.random.uniform(-2.5, 2.5, size=50)
        task_data[f"{param_name}"] = 1.25**exponents
        
    tasks_df = pd.DataFrame(task_data)
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Ant-Param config saved")

def generate_cheetah_vel_config(output_path: Path):
    """Generates config for Cheetah-Vel: target velocity from Log-Uniform(2.0^-1.0, 2.0^1.0)."""
    print(f"Generating Cheetah-Vel config...")
    exponents = np.random.uniform(-1.0, 1.0, size=50)
    target_velocities = 2.0**exponents
    tasks_df = pd.DataFrame({
        'task_id': range(50),
        'velocity': target_velocities
    })
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Cheetah-Vel config saved")

def generate_cheetah_param_config(output_path: Path):
    """Generates config for Cheetah-Param: mass and damping scaled from Log-Uniform(1.25^-2.5, 1.25^2.5)."""
    print(f"Generating Cheetah-Param config...")
    task_data = {'task_id': range(50)}
    param_names = ['mass', 'damping']
    for param_name in param_names:
        exponents = np.random.uniform(-2.5, 2.5, size=50)
        task_data[f"{param_name}"] = 1.25**exponents
        
    tasks_df = pd.DataFrame(task_data)
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Cheetah-Param config saved")

def generate_hopper_vel_config(output_path: Path):
    """Generates config for Hopper-Vel: target velocity from Log-Uniform(2.0^-1.0, 2.0^1.0)."""
    print(f"Generating Hopper-Vel config...")
    exponents = np.random.uniform(-1.0, 1.0, size=50)
    target_velocities = 2.0**exponents
    tasks_df = pd.DataFrame({
        'task_id': range(50),
        'velocity': target_velocities
    })
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Hopper-Vel config saved")

def generate_hopper_param_config(output_path: Path):
    """Generates config for Hopper-Param: mass, damping, friction scaled from Log-Uniform(1.25^-2.5, 1.25^2.5)."""
    print(f"Generating Hopper-Param config...")
    task_data = {'task_id': range(50)}
    param_names = ['mass', 'damping', 'friction']
    for param_name in param_names:
        exponents = np.random.uniform(-2.5, 2.5, size=50)
        task_data[f"{param_name}"] = 1.25**exponents
        
    tasks_df = pd.DataFrame(task_data)
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Hopper-Param config saved")

def generate_humanoid_dir_config(output_path: Path):
    """Generates config for Humanoid-Dir: target direction from U[0, 2*pi)."""
    print(f"Generating Humanoid-Dir config...")
    goal_directions_rad = np.random.uniform(0, 2 * np.pi, size=50)
    tasks_df = pd.DataFrame({
        'task_id': range(50),
        'direction': goal_directions_rad
    })
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Humanoid-Dir config saved")

def generate_humanoid_param_config(output_path: Path):
    """Generates config for Humanoid-Param: mass, damping, friction scaled from Log-Uniform(1.25^-2.5, 1.25^2.5)."""
    print(f"Generating Humanoid-Param config...")
    task_data = {'task_id': range(50)}
    param_names = ['mass', 'damping', 'friction']
    for param_name in param_names:
        exponents = np.random.uniform(-2.5, 2.5, size=50)
        task_data[f"{param_name}"] = 1.25**exponents
        
    tasks_df = pd.DataFrame(task_data)
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Humanoid-Param config saved")

def generate_walker_vel_config(output_path: Path):
    """Generates config for Walker-Vel: target velocity from Log-Uniform(2.0^-1.0, 2.0^1.0)."""
    print(f"Generating Walker-Vel config...")
    exponents = np.random.uniform(-1.0, 1.0, size=50)
    target_velocities = 2.0**exponents
    tasks_df = pd.DataFrame({
        'task_id': range(50),
        'velocity': target_velocities
    })
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Walker-Vel config saved")

def generate_walker_param_config(output_path: Path):
    """Generates config for Walker-Param: mass, damping, friction scaled from Log-Uniform(1.25^-2.5, 1.25^2.5)."""
    print(f"Generating Walker-Param config...")
    task_data = {'task_id': range(50)}
    param_names = ['mass', 'damping', 'friction']
    for param_name in param_names:
        exponents = np.random.uniform(-2.5, 2.5, size=50)
        task_data[f"{param_name}"] = 1.25**exponents
        
    tasks_df = pd.DataFrame(task_data)
    tasks_df.to_csv(output_path, index=False)
    print(f"-> Walker-Param config saved")

def main():
    """
    Generates all task configuration files.
    """
    np.random.seed(0)
    
    configs_dir = Path(__file__).parent / "../../configs"
    configs_dir.mkdir(exist_ok=True)

    generate_ant_dir_config(configs_dir / "ant_dir.csv")
    generate_ant_param_config(configs_dir / "ant_param.csv")

    generate_cheetah_vel_config(configs_dir / "cheetah_vel.csv")
    generate_cheetah_param_config(configs_dir / "cheetah_param.csv")

    generate_hopper_vel_config(configs_dir / "hopper_vel.csv")
    generate_hopper_param_config(configs_dir / "hopper_param.csv")
    
    generate_humanoid_dir_config(configs_dir / "humanoid_dir.csv")
    generate_humanoid_param_config(configs_dir / "humanoid_param.csv")

    generate_walker_vel_config(configs_dir / "walker_vel.csv")
    generate_walker_param_config(configs_dir / "walker_param.csv")

    print("\nAll configuration files generated.")

if __name__ == "__main__":
    main()