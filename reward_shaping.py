
import gymnasium as gym
import numpy as np


class RocketLandingEnv(gym.Wrapper):

    def __init__(self):
        env = gym.make("LunarLander-v3")
        super().__init__(env)

    def step(self, action):

        obs, reward, terminated, truncated, info = self.env.step(action)

        # Observation values
        x_position = obs[0]
        y_position = obs[1]
        x_velocity = obs[2]
        y_velocity = obs[3]
        angle = obs[4]
        angular_velocity = obs[5]

        # Reward for moving toward the landing pad
        distance_penalty = -2.0 * abs(x_position)

        # Reward for reducing horizontal and vertical speed
        velocity_penalty = -1.0 * (
            abs(x_velocity) + abs(y_velocity)
        )

        # Reward for keeping the lander upright
        angle_penalty = -1.0 * abs(angle)

        # Reward for stable rotation
        rotation_penalty = -0.5 * abs(angular_velocity)

        shaped_reward = (
            reward
            + distance_penalty
            + velocity_penalty
            + angle_penalty
            + rotation_penalty
        )

        return (
            obs,
            shaped_reward,
            terminated,
            truncated,
            info
        )
