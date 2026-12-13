import requests
import pandas as pd
from datetime import date

HEADERS = {"User-Agent": "NepalTrekIntelligenceDemo/0.1 (educational hackathon project)"}
TIMEOUT = 25

def geocode_place(place: str) -> dict:
    """Find a place with Nominatim. Keep requests infrequent and identify this app."""
    url = "https://nominatim.openstreetmap.org/search"
    response = requests.get(
        url, params={"q": place, "format": "jsonv2", "limit": 1, "countrycodes": "np"},
        headers=HEADERS, timeout=TIMEOUT
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        raise ValueError(f"Could not find '{place}' in Nepal. Try a more specific place name.")
    item = results[0]
    return {
        "lat": float(item["lat"]), "lon": float(item["lon"]),
        "display_name": item.get("display_name", place)
    }


def get_weather(latitude: float, longitude: float, travel_date: date) -> dict:
    """Fetch daily forecast if the requested date is inside Open-Meteo's forecast window."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude, "longitude": longitude,
        "daily": "temperature_2m_max,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
        "timezone": "auto", "forecast_days": 16
    }
    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    daily = payload.get("daily", {})
    dates = daily.get("time", [])
    target = travel_date.isoformat()
    if target not in dates:
        return {
            "available": False,
            "message": "The selected date is outside the available 16-day forecast window. No forecast has been invented."
        }
    i = dates.index(target)
    def value(key):
        values = daily.get(key, [])
        return values[i] if i < len(values) else None
    return {
        "available": True, "date": target,
        "temperature_max": value("temperature_2m_max"),
        "precipitation_mm": value("precipitation_sum"),
        "precipitation_probability": value("precipitation_probability_max"),
        "wind_speed_max": value("wind_speed_10m_max"),
        "note": "Forecast for the destination coordinate. Mountain conditions can differ substantially by elevation and valley."
    }


def get_weather_forecast(
    latitude: float,
    longitude: float,
    travel_date: date,
    duration: int = 4
) -> dict:
    """
    Fetch recent weather data and a forecast for a trekking destination.

    Calculates:
    - Daily mean temperature (T2M)
    - Daily precipitation
    - 3-day rainfall sum
    - 7-day rainfall sum
    - 30-day rainfall sum
    - 7-day average temperature

    Rolling windows include the selected date.
    """

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": (
            "temperature_2m_mean,"
            "temperature_2m_max,"
            "precipitation_sum,"
            "precipitation_probability_max,"
            "wind_speed_10m_max"
        ),
        "past_days": 30,
        "forecast_days": 16,
        "timezone": "auto"
    }

    response = requests.get(
        url,
        params=params,
        headers=HEADERS,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    daily = response.json().get("daily", {})

    if not daily or not daily.get("time"):
        return {
            "available": False,
            "message": "Weather data was unavailable."
        }

    df = pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "T2M": daily.get("temperature_2m_mean", []),
        "temperature_max": daily.get("temperature_2m_max", []),
        "precipitation": daily.get("precipitation_sum", []),
        "precipitation_probability": daily.get(
            "precipitation_probability_max", []
        ),
        "wind_speed_max": daily.get("wind_speed_10m_max", [])
    })

    # Calculate rolling weather features.
    df["rainfall_3day_sum"] = (
        df["precipitation"].rolling(3, min_periods=3).sum()
    )

    df["rainfall_7day_sum"] = (
        df["precipitation"].rolling(7, min_periods=7).sum()
    )

    df["rainfall_30day_sum"] = (
        df["precipitation"].rolling(30, min_periods=30).sum()
    )

    df["temp_7day_avg"] = (
        df["T2M"].rolling(7, min_periods=7).mean()
    )

    target_date = pd.Timestamp(travel_date)

    target_rows = df[df["date"] == target_date]

    if target_rows.empty:
        return {
            "available": False,
            "message": (
                "The selected date is outside the available "
                "weather data range."
            )
        }

    target = target_rows.iloc[0]

    model_features = {
        "T2M": target["T2M"],
        "precipitation": target["precipitation"],
        "rainfall_3day_sum": target["rainfall_3day_sum"],
        "rainfall_7day_sum": target["rainfall_7day_sum"],
        "rainfall_30day_sum": target["rainfall_30day_sum"],
        "temp_7day_avg": target["temp_7day_avg"]
    }

    # Display only the selected date and following forecast days.
    forecast_df = df[
        (df["date"] >= target_date) &
        (df["date"] < target_date + pd.Timedelta(days=duration))
    ].copy()

    forecast_df["date"] = forecast_df["date"].dt.strftime("%Y-%m-%d")

    return {
        "available": True,
        "date": travel_date.isoformat(),
        "model_features": model_features,
        "forecast": forecast_df,
        "note": (
            "Weather data is supplied by Open-Meteo. "
            "Forecasts are not mountain observations. "
            "Rolling values combine the available recent weather "
            "data and forecast data."
        )
    }



def get_district_from_coordinates(latitude: float, longitude: float):
    """
    Use OpenStreetMap reverse geocoding to identify the district.
    """

    url = "https://nominatim.openstreetmap.org/reverse"

    response = requests.get(
        url,
        params={
            "lat": latitude,
            "lon": longitude,
            "format": "jsonv2",
            "addressdetails": 1,
            "zoom": 10
        },
        headers=HEADERS,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    address = response.json().get("address", {})

    district = (
        address.get("county")
        or address.get("state_district")
        or address.get("district")
    )

    if not district:
        return None

    return district.strip().lower()



def _records_from_payload(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "data", "features"):
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def get_bipad_records() -> pd.DataFrame:
    """
    Try public BIPAD incident/event endpoints.
    The portal schema and public access can change; failures return an empty table.
    """
    base = "https://bipadportal.gov.np/api/v1"
    candidates = [f"{base}/incident/", f"{base}/event/"]
    for url in candidates:
        try:
            response = requests.get(url, params={"limit": 100, "ordering": "-id"},
                                    headers=HEADERS, timeout=TIMEOUT)
            if response.status_code in (401, 403, 404):
                continue
            response.raise_for_status()
            records = _records_from_payload(response.json())
            if records:
                rows = []
                for rec in records:
                    if not isinstance(rec, dict):
                        continue
                    # Preserve common descriptive fields without assuming one fixed API schema.
                    rows.append({
                        "id": rec.get("id"),
                        "title": rec.get("title") or rec.get("name") or rec.get("event_name"),
                        "hazard": rec.get("hazard") or rec.get("hazard_type") or rec.get("event_type"),
                        "district": rec.get("district") or rec.get("district_name"),
                        "date": rec.get("incident_on") or rec.get("date") or rec.get("created_on"),
                        "source_endpoint": url.rsplit("/", 1)[-2]
                    })
                df = pd.DataFrame(rows)
                if not df.empty:
                    return df
        except (requests.RequestException, ValueError, TypeError):
            pass
    return pd.DataFrame(columns=["id", "title", "hazard", "district", "date", "source_endpoint"])
