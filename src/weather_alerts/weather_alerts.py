

"""
CropGuard AI - Weather Alerts Main Module
Fetches weather, generates alerts and saves report history.
"""

from src.weather_alerts.weather_service import get_weather_by_city
from src.weather_alerts.alerts import generate_alerts

from utils.history_manager import save_history


def run_weather_alerts(city):

    print("\n" + "=" * 45)
    print("       CROPGUARD AI - WEATHER ALERTS")
    print("=" * 45)

    try:
        result = get_weather_by_city(city)

        location = result["location"]
        weather = result["weather"]

        print(f"\nCity: {location['city']}, {location['country']}")

        print("\nCURRENT WEATHER")
        print("-" * 30)
        print(f"Temperature: {weather['temperature']} °C")
        print(f"Humidity: {weather['humidity']} %")
        print(f"Rainfall: {weather['precipitation']} mm")
        print(f"Wind Speed: {weather['wind_speed']} km/h")

        print("\nTODAY'S FORECAST")
        print("-" * 30)
        print(f"Maximum Temperature: {weather['max_temperature']} °C")
        print(f"Minimum Temperature: {weather['min_temperature']} °C")
        print(f"Rain Probability: {weather['rain_probability']} %")

        alerts = generate_alerts(weather)

        print("\nFARMING WEATHER ALERTS")
        print("-" * 30)

        for alert in alerts:
            print(f"\n[{alert['level']}] {alert['title']}")
            print(alert["message"])

        # Prepare weather report for history
        alert_summary = "; ".join(
            f"{alert['level']}: {alert['title']}"
            for alert in alerts
        )

        save_history(
            module="Weather Alerts",
            input_data={
                "city": location["city"],
                "country": location["country"],
                "weather": weather
            },
            result=alert_summary
        )

        print("\n" + "=" * 45)
        print("WEATHER REPORT COMPLETED")
        print("Weather report saved in history!")
        print("=" * 45)

    except Exception as error:
        print(f"\nUnable to generate weather report: {error}")


if __name__ == "__main__":

    city = input("Enter your city name: ").strip()

    if city:
        run_weather_alerts(city)
    else:
        print("Please enter a valid city name.")
