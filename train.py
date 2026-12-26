

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from reward_shaping import RocketLandingEnv

print("Creating custom rocket landing environment...")

env = RocketLandingEnv()
env = Monitor(env)

print("Environment created!")

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.01,
    verbose=1
)

print("Starting improved AI training...")

model.learn(total_timesteps=300000)

model.save("rocket_landing_model_v3")

print("Training completed!")
print("Model saved successfully!")

env.close()
