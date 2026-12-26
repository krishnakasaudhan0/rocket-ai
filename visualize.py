
import gymnasium as gym
from stable_baselines3 import PPO

model = PPO.load("rocket_landing_model_v3")

env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)
for episode in range(5):

    obs, info = env.reset()
    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    print(
        f"Episode {episode + 1}: "
        f"Reward = {total_reward:.2f}"
    )

env.close()
