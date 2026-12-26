
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# Load our trained AI model
model = PPO.load("rocket_landing_model_v3")

# Use the original LunarLander environment
env = gym.make("LunarLander-v3")

# Evaluation settings
TOTAL_EPISODES = 100

successful_landings = 0
crashes = 0
total_rewards = []
landing_speeds = []

print("\nROCKET LANDING AI - MODEL EVALUATION")
print("------------------------------------")

for episode in range(TOTAL_EPISODES):

    obs, info = env.reset(seed=episode)

    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        # AI chooses an action
        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    # Extract final state
    x_position = obs[0]
    x_velocity = obs[2]
    y_velocity = obs[3]
    angle = obs[4]

    left_leg_contact = obs[6] > 0.5
    right_leg_contact = obs[7] > 0.5

    # Initial stable-landing criteria
    success = (
        left_leg_contact
        and right_leg_contact
        and abs(x_position) < 0.2
        and abs(x_velocity) < 0.1
        and abs(y_velocity) < 0.1
        and abs(angle) < 0.2
    )

    if success:
        successful_landings += 1
        landing_speed = np.sqrt(
            x_velocity**2 + y_velocity**2
        )
        landing_speeds.append(landing_speed)
        status = "SUCCESS"
    else:
        crashes += 1
        status = "FAILED"

    total_rewards.append(total_reward)

    print(
        f"Episode {episode + 1:3d} | "
        f"Reward: {total_reward:8.2f} | "
        f"Status: {status}"
    )

# Calculate final statistics
success_rate = (
    successful_landings / TOTAL_EPISODES
) * 100

average_reward = np.mean(total_rewards)

average_landing_speed = (
    np.mean(landing_speeds)
    if landing_speeds else 0
)

print("\n========== FINAL RESULTS ==========")
print(f"Total Episodes: {TOTAL_EPISODES}")
print(f"Successful Landings: {successful_landings}")
print(f"Failed Landings: {crashes}")
print(f"Success Rate: {success_rate:.2f}%")
print(f"Average Reward: {average_reward:.2f}")
print(f"Average Landing Speed: {average_landing_speed:.4f}")

env.close()
