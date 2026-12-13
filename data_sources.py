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



def _extract_incident_coordinates(rec):
    """Extract latitude/longitude from common BIPAD response formats."""

    candidates = [rec]

    for key in ("location", "point", "coordinates_data"):
        value = rec.get(key)
        if isinstance(value, dict):
            candidates.append(value)

    for item in candidates:
        lat = item.get("latitude", item.get("lat"))
        lon = item.get("longitude", item.get("lon", item.get("lng")))

        try:
            if lat is not None and lon is not None:
                return float(lat), float(lon)
        except (TypeError, ValueError):
            pass

    # GeoJSON coordinates are [longitude, latitude].
    geometry = rec.get("geometry")

    if isinstance(geometry, dict):
        coords = geometry.get("coordinates")

        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            try:
                return float(coords[1]), float(coords[0])
            except (TypeError, ValueError):
                pass

    return None, None


def get_bipad_records() -> pd.DataFrame:
    """Retrieve recent BIPAD records, preserving coordinates when available."""

    base = "https://bipadportal.gov.np/api/v1"
    candidates = [f"{base}/incident/", f"{base}/event/"]

    for url in candidates:
        try:
            response = requests.get(
                url,
                params={"limit": 100, "ordering": "-id"},
                headers=HEADERS,
                timeout=TIMEOUT
            )

            if response.status_code in (401, 403, 404):
                continue

            response.raise_for_status()
            records = _records_from_payload(response.json())

            if not records:
                continue

            rows = []

            for rec in records:
                if not isinstance(rec, dict):
                    continue

                lat, lon = _extract_incident_coordinates(rec)

                rows.append({
                    "id": rec.get("id"),
                    "title": (
                        rec.get("title")
                        or rec.get("name")
                        or rec.get("event_name")
                    ),
                    "hazard": (
                        rec.get("hazard")
                        or rec.get("hazard_type")
                        or rec.get("event_type")
                    ),
                    "district": (
                        rec.get("district")
                        or rec.get("district_name")
                    ),
                    "date": (
                        rec.get("incident_on")
                        or rec.get("date")
                        or rec.get("created_on")
                    ),
                    "latitude": lat,
                    "longitude": lon,
                    "source_endpoint": url.rsplit("/", 1)[-2]
                })

            df = pd.DataFrame(rows)

            if not df.empty:
                return df

        except (requests.RequestException, ValueError, TypeError):
            continue

    return pd.DataFrame(columns=[
        "id", "title", "hazard", "district", "date",
        "latitude", "longitude", "source_endpoint"
    ])


import math


def _sample_route_coordinates(route, max_points=15):
    """Select evenly spaced coordinates from a route."""

    coords = route.get("coordinates", [])

    if not coords:
        return []

    if len(coords) <= max_points:
        return coords

    indices = [
        round(i * (len(coords) - 1) / (max_points - 1))
        for i in range(max_points)
    ]

    return [coords[i] for i in indices]


def _distance_km(a, b):
    """Haversine distance between two (lat, lon) coordinates."""

    lat1, lon1 = a
    lat2, lon2 = b

    radius = 6371.0

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    h = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )

    return 2 * radius * math.asin(math.sqrt(h))


def get_route_terrain(route):
    """Retrieve sampled elevation and calculate approximate elevation gain."""

    points = _sample_route_coordinates(route, max_points=15)

    if len(points) < 2:
        return {"available": False, "message": "Route coordinates unavailable."}

    try:
        url = "https://api.open-meteo.com/v1/elevation"

        params = {
            "latitude": ",".join(str(p[0]) for p in points),
            "longitude": ",".join(str(p[1]) for p in points)
        }

        response = requests.get(url, params=params, timeout=TIMEOUT)
        response.raise_for_status()

        elevations = response.json().get("elevation", [])

        if len(elevations) != len(points):
            raise ValueError("Incomplete elevation response.")

        valid = [
            (point, float(elevation))
            for point, elevation in zip(points, elevations)
            if elevation is not None
        ]

        if len(valid) < 2:
            raise ValueError("Not enough elevation samples.")

        values = [item[1] for item in valid]

        gain = sum(
            max(0, values[i] - values[i - 1])
            for i in range(1, len(values))
        )

        loss = sum(
            max(0, values[i - 1] - values[i])
            for i in range(1, len(values))
        )

        return {
            "available": True,
            "elevation_gain_m": round(gain),
            "elevation_loss_m": round(loss),
            "minimum_elevation_m": round(min(values)),
            "maximum_elevation_m": round(max(values)),
            "profile": pd.DataFrame({
                "Sample": range(1, len(values) + 1),
                "Elevation (m)": values
            }),
            "note": "Elevation is sampled along the route and is approximate."
        }

    except (requests.RequestException, ValueError, TypeError, KeyError) as e:
        return {
            "available": False,
            "message": f"Elevation data unavailable: {e}"
        }


def get_route_weather(route, travel_date, duration=4):
    """Estimate forecast conditions at several points along a route."""

    points = _sample_route_coordinates(route, max_points=3)

    if not points:
        return {"available": False, "message": "Route coordinates unavailable."}

    target = pd.Timestamp(travel_date)
    end_date = target + pd.Timedelta(days=duration)

    samples = []

    for lat, lon in points:
        try:
            response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": (
                        "temperature_2m_max,"
                        "precipitation_sum,"
                        "precipitation_probability_max,"
                        "wind_speed_10m_max"
                    ),
                    "timezone": "auto",
                    "forecast_days": 16
                },
                headers=HEADERS,
                timeout=TIMEOUT
            )

            response.raise_for_status()
            daily = response.json().get("daily", {})

            if not daily.get("time"):
                continue

            df = pd.DataFrame({
                "date": pd.to_datetime(daily["time"]),
                "temperature_max": daily.get("temperature_2m_max", []),
                "precipitation": daily.get("precipitation_sum", []),
                "rain_probability": daily.get(
                    "precipitation_probability_max", []
                ),
                "wind_speed_max": daily.get("wind_speed_10m_max", [])
            })

            df = df[
                (df["date"] >= target)
                & (df["date"] < end_date)
            ]

            if not df.empty:
                samples.append(df)

        except (requests.RequestException, ValueError, TypeError):
            continue

    if not samples:
        return {
            "available": False,
            "message": (
                "No forecast data available for the selected dates. "
                "The date may be outside the forecast window."
            )
        }

    combined = pd.concat(samples, ignore_index=True)

    return {
        "available": True,
        "average_max_temperature_c": round(
            combined["temperature_max"].mean(), 1
        ),
        "average_daily_rainfall_mm": round(
            combined["precipitation"].mean(), 1
        ),
        "average_total_rainfall_mm": round(
            combined.groupby("date")["precipitation"].mean().sum(), 1
        ),
        "maximum_rain_probability_percent": round(
            combined["rain_probability"].max(), 1
        ),
        "maximum_wind_kmh": round(
            combined["wind_speed_max"].max(), 1
        ),
        "forecast_days_available": int(
            combined["date"].nunique()
        ),
        "note": (
            "Forecast sampled at up to three route locations. "
            "Values are estimates, not observations at every point."
        )
    }


def get_route_incidents(route, disasters, radius_km=5):
    """Find georeferenced historical incidents near sampled route points."""

    points = _sample_route_coordinates(route, max_points=15)

    if disasters is None or disasters.empty:
        return {
            "available": False,
            "message": "Historical disaster records are unavailable."
        }

    if not {"latitude", "longitude"}.issubset(disasters.columns):
        return {
            "available": False,
            "message": "Incident coordinates are not available in the records."
        }

    valid = disasters.dropna(subset=["latitude", "longitude"]).copy()

    if valid.empty:
        return {
            "available": False,
            "message": "No records with usable coordinates were returned."
        }

    nearby = []

    for _, incident in valid.iterrows():
        try:
            incident_point = (
                float(incident["latitude"]),
                float(incident["longitude"])
            )

            nearest_distance = min(
                _distance_km(point, incident_point)
                for point in points
            )

            if nearest_distance <= radius_km:
                row = incident.to_dict()
                row["distance_from_route_km"] = round(nearest_distance, 2)
                nearby.append(row)

        except (TypeError, ValueError):
            continue

    result_df = pd.DataFrame(nearby)

    return {
        "available": True,
        "nearby_count": len(result_df),
        "records_with_coordinates": len(valid),
        "records_without_coordinates": len(disasters) - len(valid),
        "incidents": result_df.sort_values(
            "distance_from_route_km"
        ) if not result_df.empty else result_df,
        "radius_km": radius_km,
        "note": (
            "These are historical records within the selected distance "
            "of sampled route points. They do not indicate current danger."
        )
    }


def get_route_details(route, travel_date, duration, disasters):
    """Collect terrain, weather and historical incident information."""

    return {
        "terrain": get_route_terrain(route),
        "weather": get_route_weather(route, travel_date, duration),
        "incidents": get_route_incidents(route, disasters)
    }
