
"""
CropGuard AI - Weather Alert Intelligence
Analyses weather conditions and generates farming alerts.
"""


def generate_alerts(weather):
    alerts = []

    temperature = weather["temperature"]
    humidity = weather["humidity"]
    rain_probability = weather["rain_probability"]
    wind_speed = weather["wind_speed"]
    precipitation = weather["precipitation"]

    # High temperature alert
    if temperature >= 40:
        alerts.append({
            "level": "HIGH",
            "title": "Extreme Heat Warning",
            "message": "Very high temperature detected. Irrigate crops carefully and avoid spraying during peak heat."
        })
    elif temperature >= 35:
        alerts.append({
            "level": "MEDIUM",
            "title": "High Temperature",
            "message": "Temperature is high. Monitor soil moisture and provide sufficient irrigation."
        })

    # Heavy rainfall alert
    if rain_probability >= 80:
        alerts.append({
            "level": "HIGH",
            "title": "Heavy Rainfall Warning",
            "message": "High probability of rainfall. Ensure proper field drainage and postpone fertilizer spraying."
        })
    elif rain_probability >= 50:
        alerts.append({
            "level": "MEDIUM",
            "title": "Rain Expected",
            "message": "Rain may occur. Plan irrigation and agricultural activities accordingly."
        })

    # Low humidity alert
    if humidity <= 30:
        alerts.append({
            "level": "MEDIUM",
            "title": "Low Humidity Warning",
            "message": "Air is dry. Monitor crop moisture and irrigation requirements."
        })

    # Strong wind alert
    if wind_speed >= 40:
        alerts.append({
            "level": "HIGH",
            "title": "Strong Wind Warning",
            "message": "Strong winds detected. Avoid pesticide spraying and check crop support structures."
        })

    # Current precipitation information
    if precipitation >= 10:
        alerts.append({
            "level": "MEDIUM",
            "title": "Rainfall Detected",
            "message": "Significant precipitation is currently being recorded. Check field drainage."
        })

    if not alerts:
        alerts.append({
            "level": "LOW",
            "title": "Weather Conditions Normal",
            "message": "No major weather risks detected using the current alert thresholds. Continue regular crop monitoring."
        })

    return alerts
