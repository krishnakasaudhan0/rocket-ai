
import gymnasium as gym
from stable_baselines3 import PPO
import time

MODEL_PATH = "rocket_landing_model_v3"

print("Loading trained Rocket Landing AI...")

model = PPO.load(MODEL_PATH)

# Open the actual graphical simulation
env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)

obs, info = env.reset(seed=42)

total_reward = 0
done = False
step = 0

print("Mission Started!")
print("AI is controlling the rocket...")

try:
    while not done:

        # AI predicts the next action
        action, _ = model.predict(
            obs,
            deterministic=True
        )

        # Execute action in simulation
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        step += 1

        done = terminated or truncated

        if step % 25 == 0:
            print(
                f"Step: {step} | "
                f"Altitude: {obs[1]:.3f} | "
                f"Velocity: {obs[3]:.3f}"
            )

        time.sleep(0.01)

    print("\n========== MISSION REPORT ==========")
    print("Total Reward:", round(total_reward, 2))
    print("Total Steps:", step)
    print("Left Leg Contact:", int(obs[6]))
    print("Right Leg Contact:", int(obs[7]))

    if terminated and total_reward > 100 and obs[6] == 1 and obs[7] == 1:
        print("RESULT: SUCCESSFUL LANDING!")
    else:
        print("RESULT: LANDING NOT VERIFIED")

    print("====================================")

    # Keep the simulation window open
    input("\nPress ENTER to close the simulation...")

finally:
    env.close()
