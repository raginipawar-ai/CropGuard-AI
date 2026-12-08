
"""
CropGuard AI - Weather Service
Fetches live weather information using Open-Meteo API.
"""

import json
from urllib.request import urlopen
from urllib.parse import urlencode


def get_coordinates(city):
    """Find latitude and longitude of a city."""

    params = urlencode({
        "name": city,
        "count": 1,
        "language": "en",
        "format": "json"
    })

    url = f"https://geocoding-api.open-meteo.com/v1/search?{params}"

    try:
        with urlopen(url, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))

        results = data.get("results", [])

        if not results:
            raise ValueError("City not found. Please enter a valid city.")

        location = results[0]

        return {
            "city": location["name"],
            "country": location.get("country", "Unknown"),
            "latitude": location["latitude"],
            "longitude": location["longitude"]
        }

    except Exception as error:
        raise RuntimeError(f"Location error: {error}")


def get_weather(latitude, longitude):
    """Fetch current weather and today's forecast."""

    params = urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "precipitation,wind_speed_10m,weather_code"
        ),
        "daily": (
            "temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max"
        ),
        "timezone": "auto",
        "forecast_days": 1
    })

    url = f"https://api.open-meteo.com/v1/forecast?{params}"

    try:
        with urlopen(url, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))

        current = data["current"]
        daily = data["daily"]

        return {
            "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "precipitation": current["precipitation"],
            "wind_speed": current["wind_speed_10m"],
            "weather_code": current["weather_code"],
            "max_temperature": daily["temperature_2m_max"][0],
            "min_temperature": daily["temperature_2m_min"][0],
            "rain_probability": daily["precipitation_probability_max"][0]
        }

    except Exception as error:
        raise RuntimeError(f"Weather data error: {error}")


def get_weather_by_city(city):
    """Get location and weather information for a city."""

    location = get_coordinates(city)

    weather = get_weather(
        location["latitude"],
        location["longitude"]
    )

    return {
        "location": location,
        "weather": weather
    }
