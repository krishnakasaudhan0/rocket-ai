
import os
import uuid
import pandas as pd
from datetime import datetime


# ---------------- STORAGE CONFIGURATION ----------------

RESULTS_DIR = "results"
HISTORY_FILE = os.path.join(RESULTS_DIR, "mission_history.csv")


# ---------------- SAVE MISSION ----------------

def save_mission(
    total_reward,
    total_steps,
    final_speed,
    final_angle,
    angular_velocity,
    left_leg,
    right_leg,
    successful
):

    # Create results directory if it doesn't exist
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Generate unique mission ID
    mission_id = str(uuid.uuid4())[:8]

    # Prepare mission data
    mission_data = {
        "mission_id": mission_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reward": round(float(total_reward), 2),
        "steps": int(total_steps),
        "final_speed": round(float(final_speed), 4),
        "final_angle": round(float(final_angle), 4),
        "angular_velocity": round(float(angular_velocity), 4),
        "left_leg_contact": int(left_leg),
        "right_leg_contact": int(right_leg),
        "successful": bool(successful),
        "status": "SUCCESS" if successful else "FAILED"
    }

    # Convert mission data into DataFrame
    new_record = pd.DataFrame([mission_data])

    # Save or append mission history
    if os.path.exists(HISTORY_FILE):

        new_record.to_csv(
            HISTORY_FILE,
            mode="a",
            header=False,
            index=False
        )

    else:

        new_record.to_csv(
            HISTORY_FILE,
            index=False
        )

    print(f"Mission {mission_id} saved successfully!")

    return mission_id


# ---------------- LOAD MISSION HISTORY ----------------

def load_mission_history():

    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame()

    return pd.read_csv(HISTORY_FILE)


# ---------------- CLEAR MISSION HISTORY ----------------

def clear_mission_history():

    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
        print("Mission history cleared!")

    else:
        print("No mission history found.")

