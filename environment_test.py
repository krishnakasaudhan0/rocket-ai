
import gymnasium as gym

# Create Lunar Lander environment
env = gym.make("LunarLander-v3", render_mode="human")

observation, info = env.reset()

print("Starting observation:", observation)

for step in range(1000):

    # Random action for testing
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    print("Reward:", reward)

    if terminated or truncated:
        print("Episode finished!")
        observation, info = env.reset()

env.close()


