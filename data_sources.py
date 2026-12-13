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
