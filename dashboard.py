
from stable_baselines3 import PPO
from mission_storage import save_mission, load_mission_history
from landing_intelligence import analyze_mission
import streamlit as st
import gymnasium as gym
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import time
import math

from stable_baselines3 import PPO


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Rocket Landing AI",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 Autonomous Rocket Landing AI")
st.caption("Live AI Simulation | PPO Agent | Mission Telemetry")


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

@st.cache_resource
def load_model():
    return PPO.load("rocket_landing_model_v3")


try:
    model = load_model()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================================
# DASHBOARD LAYOUT
# ==========================================================

st.subheader("Live Rocket Simulation")

rocket_display = st.empty()

st.divider()

st.subheader("Mission Telemetry")

c1, c2, c3, c4 = st.columns(4)

altitude_box = c1.empty()
speed_box = c2.empty()
angle_box = c3.empty()
reward_box = c4.empty()

c5, c6, c7 = st.columns(3)

vertical_box = c5.empty()
horizontal_box = c6.empty()
angular_box = c7.empty()

st.divider()

st.subheader("Engine Monitoring")
engine_display = st.empty()

st.divider()

st.subheader("Rocket Trajectory")
trajectory_display = st.empty()

st.subheader("Velocity Monitoring")
velocity_display = st.empty()

st.subheader("Mission Status")
status_display = st.empty()

report_display = st.empty()
save_display = st.empty()


# ==========================================================
# CHART FUNCTIONS
# ==========================================================

def create_trajectory_chart(history):

    df = pd.DataFrame(history)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["x"],
        y=df["altitude"],
        mode="lines",
        name="Rocket trajectory"
    ))

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Horizontal Position",
        yaxis_title="Altitude",
        height=350
    )

    return fig


def create_velocity_chart(history):

    df = pd.DataFrame(history)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["step"],
        y=df["vertical_velocity"],
        name="Vertical Velocity"
    ))

    fig.add_trace(go.Scatter(
        x=df["step"],
        y=df["horizontal_velocity"],
        name="Horizontal Velocity"
    ))

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Simulation Step",
        yaxis_title="Velocity",
        height=350
    )

    return fig


# ==========================================================
# START MISSION
# ==========================================================

if st.button("🚀 Start Landing Mission", type="primary"):

    env = gym.make(
        "LunarLander-v3",
        render_mode="rgb_array"
    )

    history = []

    total_reward = 0.0
    step = 0

    try:

        obs, info = env.reset()

        status_display.info(
            "Mission in progress — AI is controlling the rocket."
        )

        terminated = False
        truncated = False

        # --------------------------------------------------
        # SIMULATION LOOP
        # --------------------------------------------------

        while not (terminated or truncated):

            # AI predicts action
            action, _ = model.predict(
                obs,
                deterministic=True
            )

            # Execute action
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)
            step += 1

            # Read rocket observations
            x = float(obs[0])
            altitude = float(obs[1])

            horizontal_velocity = float(obs[2])
            vertical_velocity = float(obs[3])

            angle = float(obs[4])
            angular_velocity = float(obs[5])

            left_leg = int(obs[6])
            right_leg = int(obs[7])

            speed = math.sqrt(
                horizontal_velocity ** 2 +
                vertical_velocity ** 2
            )

            # Store telemetry
            history.append({
                "step": step,
                "x": x,
                "altitude": altitude,
                "horizontal_velocity": horizontal_velocity,
                "vertical_velocity": vertical_velocity
            })

            # Render rocket
            frame = env.render()

            if frame is not None:

                rocket_display.image(
                    frame,
                    channels="RGB",
                    width="stretch"
                )

            # Update live metrics
            altitude_box.metric(
                "Altitude",
                f"{altitude:.3f}"
            )

            speed_box.metric(
                "Total Speed",
                f"{speed:.3f}"
            )

            angle_box.metric(
                "Rocket Angle",
                f"{angle:.3f} rad"
            )

            reward_box.metric(
                "Total Reward",
                f"{total_reward:.2f}"
            )

            vertical_box.metric(
                "Vertical Velocity",
                f"{vertical_velocity:.3f}"
            )

            horizontal_box.metric(
                "Horizontal Velocity",
                f"{horizontal_velocity:.3f}"
            )

            angular_box.metric(
                "Angular Velocity",
                f"{angular_velocity:.3f}"
            )

            # Engine monitoring
            main_engine = int(action) == 2
            left_engine = int(action) == 1
            right_engine = int(action) == 3

            engine_display.markdown(
                f"""
                **Main Engine:** {"🟢 ON" if main_engine else "⚪ OFF"}

                **Left Engine:** {"🟢 ON" if left_engine else "⚪ OFF"}

                **Right Engine:** {"🟢 ON" if right_engine else "⚪ OFF"}

                **Left Leg:** {"Contact" if left_leg else "No Contact"}

                **Right Leg:** {"Contact" if right_leg else "No Contact"}
                """
            )

            # Update charts every 5 steps
            if step % 5 == 0 or terminated or truncated:

                trajectory_display.plotly_chart(
                    create_trajectory_chart(history),
                    width="stretch"
                )

                velocity_display.plotly_chart(
                    create_velocity_chart(history),
                    width="stretch"
                )

            time.sleep(0.02)

        # --------------------------------------------------
        # FINAL MISSION REPORT
        # --------------------------------------------------

        final_speed = math.sqrt(
            float(obs[2]) ** 2 +
            float(obs[3]) ** 2
        )

        successful = (
            terminated
            and int(obs[6]) == 1
            and int(obs[7]) == 1
            and final_speed < 0.3
            and abs(float(obs[4])) < 0.2
        )

        # Display mission result
        if successful:

            status_display.success(
                "SUCCESSFUL LANDING! 🚀"
            )

        else:

            status_display.error(
                "LANDING NOT VERIFIED"
            )
       
        # --------------------------------------------------
        # LANDING INTELLIGENCE ANALYSIS
        # --------------------------------------------------

        diagnosis = analyze_mission(
            terminated=terminated,
            truncated=truncated,
            final_speed=final_speed,
            final_angle=float(obs[4]),
            angular_velocity=float(obs[5]),
            left_leg=int(obs[6]),
            right_leg=int(obs[7])
        )

        st.divider()
        st.subheader("🧠 AI Landing Intelligence")

        st.metric(
            "Landing Quality Score",
            f"{diagnosis['landing_score']}/100"
        )

        st.write("**Landing Quality:**", diagnosis["quality"])
        st.write("**Diagnosis:**", diagnosis["message"])

        if diagnosis["failures"]:
            st.warning("Detected Issues")
            for issue in diagnosis["failures"]:
                st.write(f"- {issue}")
        else:
            st.success("No landing issues detected!")

        st.write("**AI Recommendations**")

        for recommendation in diagnosis["recommendations"]:
            st.write(f"- {recommendation}")



        # --------------------------------------------------
        # SAVE MISSION TO CSV
        # --------------------------------------------------

        mission_id = save_mission(
            total_reward=total_reward,
            total_steps=step,
            final_speed=final_speed,
            final_angle=float(obs[4]),
            angular_velocity=float(obs[5]),
            left_leg=int(obs[6]),
            right_leg=int(obs[7]),
            successful=successful
        )

        save_display.success(
            f"Mission {mission_id} saved successfully!"
        )

        # Final report
        report_display.markdown(
            f"""
            ### Final Mission Report

            | Metric | Result |
            |---|---:|
            | Mission ID | {mission_id} |
            | Total Reward | {total_reward:.2f} |
            | Total Steps | {step} |
            | Final Speed | {final_speed:.3f} |
            | Final Angle | {float(obs[4]):.3f} rad |
            | Angular Velocity | {float(obs[5]):.3f} |
            | Left Leg Contact | {int(obs[6])} |
            | Right Leg Contact | {int(obs[7])} |
            | Episode End | {"Terminated" if terminated else "Truncated"} |
            | Mission Status | {"SUCCESS" if successful else "FAILED"} |
            """
        )

    except Exception as error:

        status_display.error(
            f"Simulation error: {error}"
        )

    finally:

        env.close()



# ---------------- MISSION HISTORY & ANALYTICS ----------------

st.divider()
st.header("📊 Mission Analytics & Performance Intelligence")

mission_history = load_mission_history()

if not mission_history.empty:

    # Prepare data
    mission_history = mission_history.copy()

    mission_history["successful"] = (
        mission_history["successful"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    for col in ["reward", "steps", "final_speed", "final_angle"]:
        mission_history[col] = pd.to_numeric(
            mission_history[col], errors="coerce"
        )

    mission_history["date"] = pd.to_datetime(
        mission_history["date"], errors="coerce"
    )

    mission_history = mission_history.sort_values("date")
    mission_history["mission_number"] = range(
        1, len(mission_history) + 1
    )

    # Calculate statistics
    total_missions = len(mission_history)

    successful_missions = int(
        mission_history["successful"].sum()
    )

    failed_missions = total_missions - successful_missions

    success_rate = (
        successful_missions / total_missions
    ) * 100

    average_reward = mission_history["reward"].mean()
    best_reward = mission_history["reward"].max()
    average_steps = mission_history["steps"].mean()

    # Main metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Missions", total_missions)
    col2.metric("Success Rate", f"{success_rate:.1f}%")
    col3.metric("Average Reward", f"{average_reward:.2f}")
    col4.metric("Best Reward", f"{best_reward:.2f}")

    st.divider()

    # Mission success breakdown
    st.subheader("🎯 Mission Success Analysis")

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure(data=[
            go.Pie(
                labels=["Successful", "Failed"],
                values=[successful_missions, failed_missions],
                hole=0.55
            )
        ])

        fig.update_layout(
            title="Landing Success Distribution",
            template="plotly_dark"
        )

        st.plotly_chart(fig, width="stretch")

    with col2:
        st.metric("Successful Landings", successful_missions)
        st.metric("Failed Landings", failed_missions)
        st.metric("Average Steps per Mission", f"{average_steps:.1f}")

    st.divider()

    # Reward performance
    st.subheader("📈 AI Reward Performance")

    reward_fig = go.Figure()

    reward_fig.add_trace(
        go.Scatter(
            x=mission_history["mission_number"],
            y=mission_history["reward"],
            mode="lines+markers",
            name="Mission Reward"
        )
    )

    reward_fig.update_layout(
        title="Reward Across Missions",
        xaxis_title="Mission Number",
        yaxis_title="Total Reward",
        template="plotly_dark"
    )

    st.plotly_chart(reward_fig, width="stretch")

    # Landing stability
    st.subheader("🛬 Landing Stability Analysis")

    col1, col2 = st.columns(2)

    with col1:
        speed_fig = go.Figure()

        speed_fig.add_trace(
            go.Scatter(
                x=mission_history["mission_number"],
                y=mission_history["final_speed"],
                mode="lines+markers",
                name="Final Speed"
            )
        )

        speed_fig.update_layout(
            title="Final Landing Speed",
            xaxis_title="Mission Number",
            yaxis_title="Speed",
            template="plotly_dark"
        )

        st.plotly_chart(speed_fig, width="stretch")

    with col2:
        angle_fig = go.Figure()

        angle_fig.add_trace(
            go.Scatter(
                x=mission_history["mission_number"],
                y=mission_history["final_angle"],
                mode="lines+markers",
                name="Final Angle"
            )
        )

        angle_fig.update_layout(
            title="Final Landing Angle",
            xaxis_title="Mission Number",
            yaxis_title="Angle (radians)",
            template="plotly_dark"
        )

        st.plotly_chart(angle_fig, width="stretch")

    st.divider()

    # Complete mission records
    st.subheader("📜 Complete Mission History")

    st.dataframe(
        mission_history,
        width="stretch",
        hide_index=True
    )

    csv_data = mission_history.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Mission History CSV",
        data=csv_data,
        file_name="rocket_mission_history.csv",
        mime="text/csv"
    )

else:
    st.info(
        "No mission history available. "
        "Run a landing mission to generate analytics."
    )
