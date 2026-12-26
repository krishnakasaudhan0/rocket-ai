
# ==========================================================
# ROCKET LANDING AI
# LANDING INTELLIGENCE MODULE
# ==========================================================

import math


# ----------------------------------------------------------
# 1. LANDING QUALITY SCORE
# ----------------------------------------------------------

def calculate_landing_score(
    final_speed,
    final_angle,
    angular_velocity,
    left_leg,
    right_leg
):
    """
    Calculate a rule-based landing quality score from 0 to 100.
    This is a diagnostic score, not a learned neural-network output.
    """

    score = 100.0

    # Penalize excessive landing speed
    score -= min(final_speed * 25, 35)

    # Penalize excessive rocket angle
    score -= min(abs(final_angle) * 40, 25)

    # Penalize angular instability
    score -= min(abs(angular_velocity) * 20, 20)

    # Penalize missing leg contact
    if not left_leg:
        score -= 10

    if not right_leg:
        score -= 10

    return round(max(0.0, min(100.0, score)), 2)


# ----------------------------------------------------------
# 2. FAILURE CLASSIFICATION
# ----------------------------------------------------------

def classify_landing(
    terminated,
    truncated,
    final_speed,
    final_angle,
    angular_velocity,
    left_leg,
    right_leg
):
    """
    Diagnose the final landing state using explicit rules.
    """

    failures = []

    # Episode ended because of a crash or another terminal event
    if terminated and not (left_leg and right_leg):
        failures.append("Unstable or incomplete landing")

    if truncated:
        failures.append("Simulation time limit reached")

    if final_speed >= 0.3:
        failures.append("Excessive landing speed")

    if abs(final_angle) >= 0.2:
        failures.append("Excessive rocket tilt")

    if abs(angular_velocity) >= 0.2:
        failures.append("High angular instability")

    if not left_leg:
        failures.append("Left landing leg did not make contact")

    if not right_leg:
        failures.append("Right landing leg did not make contact")

    # Successful landing follows the same verification criteria
    successful = (
        terminated
        and not truncated
        and left_leg == 1
        and right_leg == 1
        and final_speed < 0.3
        and abs(final_angle) < 0.2
    )

    if successful:
        return {
            "status": "SUCCESS",
            "failures": [],
            "message": "The rocket completed a verified landing."
        }

    if not failures:
        failures.append("Landing conditions were not fully satisfied")

    return {
        "status": "FAILED",
        "failures": failures,
        "message": "The landing did not satisfy all verification conditions."
    }


# ----------------------------------------------------------
# 3. GENERATE LANDING RECOMMENDATIONS
# ----------------------------------------------------------

def generate_recommendations(
    final_speed,
    final_angle,
    angular_velocity,
    left_leg,
    right_leg,
    truncated
):

    recommendations = []

    if final_speed >= 0.3:
        recommendations.append(
            "Improve vertical and horizontal velocity control "
            "before touchdown."
        )

    if abs(final_angle) >= 0.2:
        recommendations.append(
            "Improve attitude correction to keep the rocket "
            "closer to an upright position."
        )

    if abs(angular_velocity) >= 0.2:
        recommendations.append(
            "Improve rotational stabilization before landing."
        )

    if not left_leg or not right_leg:
        recommendations.append(
            "Improve landing alignment so both landing legs "
            "make contact with the surface."
        )

    if truncated:
        recommendations.append(
            "Review the landing approach and episode duration "
            "to determine why the simulation did not finish."
        )

    if not recommendations:
        recommendations.append(
            "Excellent landing! Maintain the current control "
            "performance and test across different random seeds."
        )

    return recommendations


# ----------------------------------------------------------
# 4. COMPLETE MISSION DIAGNOSIS
# ----------------------------------------------------------

def analyze_mission(
    terminated,
    truncated,
    final_speed,
    final_angle,
    angular_velocity,
    left_leg,
    right_leg
):

    landing_score = calculate_landing_score(
        final_speed,
        final_angle,
        angular_velocity,
        left_leg,
        right_leg
    )

    diagnosis = classify_landing(
        terminated,
        truncated,
        final_speed,
        final_angle,
        angular_velocity,
        left_leg,
        right_leg
    )

    recommendations = generate_recommendations(
        final_speed,
        final_angle,
        angular_velocity,
        left_leg,
        right_leg,
        truncated
    )

    if landing_score >= 85:
        quality = "Excellent"
    elif landing_score >= 70:
        quality = "Good"
    elif landing_score >= 50:
        quality = "Moderate"
    else:
        quality = "Poor"

    return {
        "status": diagnosis["status"],
        "message": diagnosis["message"],
        "failures": diagnosis["failures"],
        "landing_score": landing_score,
        "quality": quality,
        "recommendations": recommendations
    }
