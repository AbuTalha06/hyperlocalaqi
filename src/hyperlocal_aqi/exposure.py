from __future__ import annotations

from typing import Dict, Tuple


def risk_band(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def recommendation(aqi: float) -> str:
    if aqi <= 50:
        return "Air quality is good. Outdoor activity is safe."
    if aqi <= 100:
        return "Acceptable for most. Sensitive users should limit long exertion."
    if aqi <= 150:
        return "Sensitive groups should reduce outdoor activity and use masks if needed."
    if aqi <= 200:
        return "Limit outdoor time. Prefer indoor exercise and keep windows closed."
    if aqi <= 300:
        return "Avoid outdoor activity. Use N95 mask and purifier if available."
    return "Stay indoors. Avoid all prolonged outdoor exposure."


def exposure_score(aqi: float, minutes_outdoor: int) -> float:
    return round((aqi * max(minutes_outdoor, 0)) / 60.0, 2)


def exposure_band(score: float) -> str:
    if score < 50:
        return "Low"
    if score < 150:
        return "Medium"
    if score < 300:
        return "High"
    return "Very High"


def full_health_output(aqi: float, minutes_outdoor: int) -> Dict[str, str | float]:
    score = exposure_score(aqi, minutes_outdoor)
    return {
        "aqi": round(aqi, 1),
        "risk_level": risk_band(aqi),
        "exposure_score": score,
        "exposure_level": exposure_band(score),
        "recommendation": recommendation(aqi),
    }
