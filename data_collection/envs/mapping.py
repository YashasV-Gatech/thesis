import numpy as np
from .wrappers import RewardsEnv, DynamicsEnv

def ant_dir_reward(env, obs, terminated, info, action, task):
    target_angle = task.get('direction')
    target_dir = np.array([np.cos(target_angle), np.sin(target_angle)])
    xy_vel = np.array([info['x_velocity'], info['y_velocity']])
    forward_reward = env.unwrapped._forward_reward_weight * np.dot(xy_vel, target_dir)
    
    return forward_reward + info['reward_ctrl'] + info['reward_contact'] + info['reward_survive']

def cheetah_vel_reward(env, obs, terminated, info, action, task):
    target_velocity = task.get('velocity')
    forward_vel = info['x_velocity']
    forward_reward = -1.0 * env.unwrapped._forward_reward_weight * abs(forward_vel - target_velocity)
    
    return forward_reward + info['reward_ctrl']

def hopper_vel_reward(env, obs, terminated, info, action, task):
    target_velocity = task.get('velocity')
    forward_vel = info['x_velocity']
    forward_reward = -1.0 * env.unwrapped._forward_reward_weight * abs(forward_vel - target_velocity)
    
    return forward_reward + info['reward_ctrl'] + info['reward_survive']

def humanoid_dir_reward(env, obs, terminated, info, action, task):
    target_angle = task.get('direction')
    target_dir = np.array([np.cos(target_angle), np.sin(target_angle)])
    xy_vel = np.array([info['x_velocity'], info['y_velocity']])
    forward_reward = env.unwrapped._forward_reward_weight * np.dot(xy_vel, target_dir)
    
    return forward_reward + info['reward_ctrl'] + info['reward_contact'] + info['reward_survive']

def walker_vel_reward(env, obs, terminated, info, action, task):
    target_velocity = task.get('velocity')
    forward_vel = info['x_velocity']
    forward_reward = -1.0 * env.unwrapped._forward_reward_weight * abs(forward_vel - target_velocity)
    
    return forward_reward + info['reward_ctrl'] + info['reward_survive']

env_map = {
    "ant_dir": (RewardsEnv, "ant_dir.csv", {'base_env': 'Ant-v5', 'reward_fn': ant_dir_reward}),
    "cheetah_vel": (RewardsEnv, "cheetah_vel.csv", {'base_env': 'HalfCheetah-v5', 'reward_fn': cheetah_vel_reward}),
    "hopper_vel": (RewardsEnv, "hopper_vel.csv", {'base_env': 'Hopper-v5', 'reward_fn': hopper_vel_reward}),
    "humanoid_dir": (RewardsEnv, "humanoid_dir.csv", {'base_env': 'Humanoid-v5', 'reward_fn': humanoid_dir_reward}),
    "walker_vel": (RewardsEnv, "walker_vel.csv", {'base_env': 'Walker2d-v5', 'reward_fn': walker_vel_reward}),
    
    "ant_param": (DynamicsEnv, "ant_param.csv", {'base_env': 'Ant-v5', 'params_to_vary': ['mass', 'damping', 'friction']}),
    "cheetah_param": (DynamicsEnv, "cheetah_param.csv", {'base_env': 'HalfCheetah-v5', 'params_to_vary': ['mass', 'damping']}),
    "hopper_param": (DynamicsEnv, "hopper_param.csv", {'base_env': 'Hopper-v5', 'params_to_vary': ['mass', 'damping', 'friction']}),
    "humanoid_param": (DynamicsEnv, "humanoid_param.csv", {'base_env': 'Humanoid-v5', 'params_to_vary': ['mass', 'damping', 'friction']}),
    "walker_param": (DynamicsEnv, "walker_param.csv", {'base_env': 'Walker2d-v5', 'params_to_vary': ['mass', 'damping', 'friction']}),
}