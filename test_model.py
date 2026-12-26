
import gymnasium as gym
from stable_baselines3 import PPO

# Load trained AI model
model = PPO.load("rocket_landing_model")

# Create LunarLander environment
env = gym.make("LunarLander-v3", render_mode="human")

for episode in range(5):

    obs, info = env.reset()
    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        # AI predicts the action
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    print(f"Episode {episode + 1} Reward: {total_reward}")

env.close()
