import gymnasium as gym
import numpy as np

class RewardsEnv(gym.Env):
    """A generic environment wrapper that uses a provided function to calculate rewards."""
    def __init__(self, base_env: str, reward_fn: callable, task: dict = {}):
        self._env = gym.make(base_env)
        self.reward_fn = reward_fn
        self.task = task
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space

    def step(self, action):
        obs, _, terminated, truncated, info = self._env.step(action)
        reward = self.reward_fn(self._env, obs, terminated, info, action, self.task)
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if 'task' in kwargs:
            self.task = kwargs.pop('task')
        return self._env.reset(**kwargs)
        
    def close(self):
        return self._env.close()

class DynamicsEnv(gym.Env):
    """A generic environment wrapper for modifying MuJoCo physics parameters."""
    def __init__(self, base_env: str, params_to_vary: list[str], task: dict = {}):
        self._env = gym.make(base_env)
        self.params_to_vary = params_to_vary
        
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space
        
        self._store_initial_parameters()
        self.set_task(task)

    def _store_initial_parameters(self):
        """Stores the original physics parameters of the underlying model."""
        model = self._env.unwrapped.model
        self.initial_params = {}
        param_attributes = {
            'mass': ['body_mass', 'body_inertia'],
            'damping': ['dof_damping'],
            'friction': ['geom_friction']
        }
        for param_name in self.params_to_vary:
            for attr in param_attributes.get(param_name, []):
                if hasattr(model, attr) and attr not in self.initial_params:
                    self.initial_params[attr] = getattr(model, attr).copy()

    def set_task(self, task: dict):
        """
        Sets the physics parameters of the environment based on the task.
        Resets to original parameters before applying new scaling factors.
        """
        self.task = task
        model = self._env.unwrapped.model

        # Reset all managed parameters to their initial values
        for attr, value in self.initial_params.items():
            setattr(model, attr, value.copy())

        # Apply scalars from the current task
        if 'mass' in self.task and 'mass' in self.params_to_vary:
            mass_scalar = self.task['mass']
            model.body_mass[:] *= mass_scalar
            model.body_inertia[:] *= mass_scalar

        if 'damping' in self.task and 'damping' in self.params_to_vary:
            damping_scalar = self.task['damping']
            model.dof_damping[:] *= damping_scalar

        if 'friction' in self.task and 'friction' in self.params_to_vary:
            friction_scalar = self.task['friction']
            model.geom_friction[:, 0] *= friction_scalar
            
    def step(self, action):
        return self._env.step(action)

    def reset(self, *, seed=None, options=None, task=None):
        if task is not None:
            self.set_task(task)
        return self._env.reset(seed=seed, options=options)
        
    def close(self):
        return self._env.close()