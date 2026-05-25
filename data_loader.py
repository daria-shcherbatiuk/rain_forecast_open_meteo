import pandas as pd
import requests


DAILY_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "apparent_temperature_mean",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration"
]


FORECAST_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "apparent_temperature_mean",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration"
]


def search_city(city_name, country_code=None, count=10, language="en"):
    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city_name,
        "count": count,
        "language": language,
        "format": "json"
    }

    if country_code:
        params["countryCode"] = country_code

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    if "results" not in data:
        raise ValueError("Місто не знайдено.")

    return pd.DataFrame(data["results"])


def load_historical_weather(latitude, longitude, start_date, end_date, timezone="auto"):
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "daily": ",".join(DAILY_FEATURES),
        "timezone": timezone
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    if "daily" not in data:
        raise ValueError("API не повернув daily-дані.")

    df = pd.DataFrame(data["daily"])
    df["time"] = pd.to_datetime(df["time"])

    return df


def load_forecast_weather(latitude, longitude, forecast_days=7, timezone="auto"):
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(FORECAST_FEATURES),
        "forecast_days": forecast_days,
        "timezone": timezone
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    if "daily" not in data:
        raise ValueError("API не повернув forecast-дані.")

    forecast = pd.DataFrame(data["daily"])
    forecast["time"] = pd.to_datetime(forecast["time"])

    return forecast