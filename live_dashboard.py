
import streamlit as st
import gymnasium as gym
import numpy as np
import plotly.graph_objects as go

from stable_baselines3 import PPO

import time

st.set_page_config(
    page_title="Live Rocket Mission Control",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 Live Autonomous Rocket Mission Control")
st.caption("Real-time PPO-powered Lunar Landing Simulation")

MODEL_PATH = "rocket_landing_model_v3"

@st.cache_resource
def load_model():
    return PPO.load(MODEL_PATH)

model = load_model()

# Initialize environment and mission state
if "env" not in st.session_state:
    st.session_state.env = gym.make("LunarLander-v3")
    st.session_state.obs = None
    st.session_state.running = False
    st.session_state.done = True
    st.session_state.history = []
    st.session_state.reward = 0.0

env = st.session_state.env

col1, col2, col3 = st.columns(3)

if col1.button("🚀 Start Mission"):
    st.session_state.obs, _ = env.reset()
    st.session_state.running = True
    st.session_state.done = False
    st.session_state.history = []
    st.session_state.reward = 0.0

if col2.button("⏸ Pause Mission"):
    st.session_state.running = False

if col3.button("🔄 Reset Mission"):
    st.session_state.obs, _ = env.reset()
    st.session_state.running = False
    st.session_state.done = True
    st.session_state.history = []
    st.session_state.reward = 0.0

# Dashboard placeholders
telemetry_area = st.empty()
trajectory_area = st.empty()
graph_area = st.empty()
status_area = st.empty()

if st.session_state.running and not st.session_state.done:

    for _ in range(10):

        action, _ = model.predict(
            st.session_state.obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        st.session_state.obs = obs
        st.session_state.reward += float(reward)

        x, y, vx, vy, angle, angular_velocity, left_leg, right_leg = obs

        st.session_state.history.append({
            "x": float(x),
            "y": float(y),
            "altitude": max(0.0, float(y)),
            "vx": float(vx),
            "vy": float(vy),
            "angle": float(angle),
            "angular_velocity": float(angular_velocity),
            "action": int(action),
            "reward": st.session_state.reward
        })

        st.session_state.done = terminated or truncated

        if st.session_state.done:
            st.session_state.running = False
            break

    latest = st.session_state.history[-1]

    with telemetry_area.container():
        st.subheader("Live Telemetry")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Altitude", f"{latest['altitude']:.3f}")
        c2.metric("Horizontal Velocity", f"{latest['vx']:.3f}")
        c3.metric("Vertical Velocity", f"{latest['vy']:.3f}")
        c4.metric("Angle", f"{latest['angle']:.3f}")

        st.metric("Total Reward", f"{latest['reward']:.2f}")

    history = st.session_state.history

    with trajectory_area.container():
        st.subheader("Live Rocket Trajectory")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=[p["x"] for p in history],
            y=[p["y"] for p in history],
            mode="lines+markers",
            name="Rocket Path"
        ))

        fig.add_trace(go.Scatter(
            x=[latest["x"]],
            y=[latest["y"]],
            mode="markers",
            marker=dict(size=16, symbol="triangle-up"),
            name="Current Rocket Position"
        ))

        fig.update_layout(
            template="plotly_dark",
            height=400,
            xaxis_title="Horizontal Position",
            yaxis_title="Altitude"
        )

        st.plotly_chart(fig, use_container_width=True)

    with graph_area.container():
        st.subheader("Velocity History")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            y=[p["vx"] for p in history],
            mode="lines",
            name="Horizontal Velocity"
        ))

        fig.add_trace(go.Scatter(
            y=[p["vy"] for p in history],
            mode="lines",
            name="Vertical Velocity"
        ))

        fig.update_layout(
            template="plotly_dark",
            height=300
        )

        st.plotly_chart(fig, use_container_width=True)

    if st.session_state.done:
        status_area.success("Mission completed!")

    else:
        status_area.info("Rocket is currently in flight.")

    if st.session_state.running:
        time.sleep(0.1)
        st.rerun()

elif st.session_state.done:
    st.info("Mission is not running. Press Start Mission.")

else:
    st.warning("Mission paused. Press Start Mission to continue.")

# Cleanup is handled separately; do not close the environment
# during normal Streamlit reruns.
