import gymnasium as gym
from stable_baselines3 import PPO

model = PPO.load("rocket_landing_model_v3")
env = gym.make("LunarLander-v3")

episodes = 20
success = 0
crashes = 0
total_reward = 0

for episode in range(episodes):

    obs, info = env.reset()
    terminated = False
    truncated = False
    episode_reward = 0

    while not (terminated or truncated):

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        episode_reward += reward

    total_reward += episode_reward

    # LunarLander gives positive reward for successful landing.
    # This is a preliminary classification, not a guaranteed
    # physical landing detector.
    if episode_reward >= 200:
        success += 1
    else:
        crashes += 1

    print(
        f"Episode {episode + 1}: "
        f"Reward = {episode_reward:.2f}"
    )

print("\n----- RESULTS -----")
print("Successful reward-threshold episodes:", success)
print("Other episodes:", crashes)
print("Average reward:", total_reward / episodes)

env.close()
