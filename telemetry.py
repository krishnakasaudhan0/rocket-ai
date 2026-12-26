
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import csv
import os
import time

# Configuration
MODEL_PATH = "rocket_landing_model_v3"
OUTPUT_DIR = "results"
CSV_PATH = os.path.join(OUTPUT_DIR, "telemetry.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


class RocketTelemetry:

    def __init__(self, model_path=MODEL_PATH):
        print("Loading Rocket Landing AI...")

        self.model = PPO.load(model_path)
        self.env = gym.make("LunarLander-v3")

        self.observation = None
        self.done = True
        self.step_count = 0
        self.total_reward = 0

        self.history = []

        print("AI Model Loaded Successfully!")

    def start_mission(self, seed=None):

        self.observation, info = self.env.reset(seed=seed)

        self.done = False
        self.step_count = 0
        self.total_reward = 0

        self.history = []

        print("\nMission Started!")

    def get_telemetry(self):

        obs = self.observation

        x = float(obs[0])
        y = float(obs[1])
        vx = float(obs[2])
        vy = float(obs[3])
        angle = float(obs[4])
        angular_velocity = float(obs[5])

        left_leg = int(obs[6])
        right_leg = int(obs[7])

        altitude = max(0.0, y)

        speed = float(np.sqrt(vx**2 + vy**2))

        return {
            "step": self.step_count,
            "altitude": altitude,
            "horizontal_velocity": vx,
            "vertical_velocity": vy,
            "speed": speed,
            "angle": angle,
            "angular_velocity": angular_velocity,
            "left_leg": left_leg,
            "right_leg": right_leg,
            "x_position": x,
            "reward": self.total_reward
        }

    def step(self):

        if self.done:
            return None

        action, _ = self.model.predict(
            self.observation,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = self.env.step(action)

        self.observation = obs
        self.total_reward += float(reward)
        self.step_count += 1

        data = self.get_telemetry()

        data["action"] = int(action)
        data["reward_step"] = float(reward)

        # Store engine activity from action
        data["main_engine"] = int(action == 2)
        data["left_engine"] = int(action == 3)
        data["right_engine"] = int(action == 1)

        self.history.append(data)

        self.done = terminated or truncated

        return data

    def save_csv(self):

        if not self.history:
            print("No telemetry data available.")
            return

        with open(CSV_PATH, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.history[0].keys()
            )

            writer.writeheader()
            writer.writerows(self.history)

        print(f"\nTelemetry saved to: {CSV_PATH}")

    def close(self):
        self.env.close()


if __name__ == "__main__":

    rocket = RocketTelemetry()

    rocket.start_mission(seed=42)

    while not rocket.done:

        data = rocket.step()

        if data is None:
            break

        print(
            f"Step: {data['step']:4d} | "
            f"Altitude: {data['altitude']:.3f} | "
            f"Speed: {data['speed']:.3f} | "
            f"Angle: {data['angle']:.3f}"
        )

        time.sleep(0.01)

    rocket.save_csv()
    rocket.close()

    print("\nMission Completed!")
