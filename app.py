import streamlit as st
import pandas as pd
import folium
import requests
import time

from streamlit_folium import st_folium
from data_sources import (
    get_weather_forecast,
    get_district_from_coordinates,
    get_bipad_records,
    get_route_details
)
from route_engine import get_trekking_routes
from risk_model import predict_risks, load_risk_models
from llm_helper import make_itinerary

st.set_page_config(page_title="Nepal Trek Intelligence System", page_icon="🏔️", layout="wide")

@st.cache_resource
def get_trained_models():
    return load_risk_models()


try:
    risk_models = get_trained_models()
except FileNotFoundError:
    risk_models = None

st.title("🏔️ Trek Mate")
st.caption("A hackathon MVP combining OpenStreetMap, weather, disaster records and experimental ML.")

LOCATIONS = {
    "Kathmandu": (27.7172, 85.3240),
    "Pokhara": (28.2096, 83.9856),
    "Lukla": (27.6878, 86.7314),
    "Namche Bazaar": (27.8053, 86.7106),
    "Everest Base Camp": (28.0026, 86.8528),
    "Jiri": (27.6300, 86.2300),
    "Syabrubesi": (28.1667, 85.3500),
    "Dhunche": (28.1050, 85.3000),
    "Nayapul": (28.3667, 83.7500),
    "Ghandruk": (28.3760, 83.8060),
    "Ghorepani": (28.4000, 83.6900),
    "Poon Hill": (28.4010, 83.6910),
    "Australian Camp": (28.3510, 83.8150),
    "Annapurna Base Camp": (28.5300, 83.8780),
    "Chame": (28.5500, 84.2400),
    "Manang": (28.6667, 84.0167),
    "Muktinath": (28.8167, 83.8710),
    "Jomsom": (28.7800, 83.7230)
}


# ==========================================
# MAP-BASED LOCATION SELECTION
# ==========================================

# Default starting locations
DEFAULT_START = (28.2096, 83.9856)       # Pokhara
DEFAULT_DESTINATION = (28.3510, 83.8150) # Australian Camp


# ==========================================
# REVERSE GEOCODING
# ==========================================

@st.cache_data(ttl=86400, show_spinner=False)
def reverse_geocode(lat, lon):
    """
    Find the nearest available place name using OpenStreetMap.
    """

    url = "https://nominatim.openstreetmap.org/reverse"

    params = {
        "lat": lat,
        "lon": lon,
        "format": "jsonv2",
        "zoom": 14,
        "addressdetails": 1
    }

    headers = {
        "User-Agent": "TrekMateHackathonDemo/1.0"
    }

    try:
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=10
        )

        response.raise_for_status()
        result = response.json()

        address = result.get("address", {})

        # Prefer a nearby settlement or named geographical feature
        place_name = (
            result.get("name")
            or address.get("village")
            or address.get("town")
            or address.get("city")
            or address.get("hamlet")
            or address.get("suburb")
            or address.get("municipality")
            or address.get("county")
            or address.get("state")
        )

        return place_name or result.get("display_name")

    except requests.RequestException:
        return None


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "start_coords": DEFAULT_START,
    "destination_coords": DEFAULT_DESTINATION,
    "start_name": "Pokhara",
    "destination_name": "Australian Camp",
    "selection_mode": "Starting Location",
    "map_version": 0,
    "analysis": None,
    "last_geocode_time": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Trek Details")
    

    st.subheader("Location Selection")

    st.radio(
        "Choose which location to set:",
        ["Starting Location", "Destination"],
        key="selection_mode"
    )

    st.info(
        "Choose a location type above, then click "
        "the map to select its coordinates."
    )

    st.divider()

    travel_date = st.date_input("Travel Date")

    duration = st.number_input(
        "Duration (days)",
        min_value=1,
        max_value=60,
        value=4
    )

    submitted = st.button(
        "Analyse Trek",
        type="primary"
    )


# ==========================================
# INTERACTIVE MAP
# ==========================================

st.subheader("Select Your Trekking Locations")

st.write(
    "Click anywhere on the map to set your starting "
    "location or destination."
)

trek_map = folium.Map(
    location=[28.2, 84.0],
    zoom_start=7,
    tiles="OpenStreetMap"
)

# Starting marker
folium.Marker(
    st.session_state.start_coords,
    tooltip="Starting Location",
    popup=st.session_state.start_name,
    icon=folium.Icon(color="green")
).add_to(trek_map)

# Destination marker
folium.Marker(
    st.session_state.destination_coords,
    tooltip="Destination",
    popup=st.session_state.destination_name,
    icon=folium.Icon(color="red")
).add_to(trek_map)


# Display map
map_data = st_folium(
    trek_map,
    height=500,
    width=None,
    key=f"trek_map_{st.session_state.map_version}",
    returned_objects=["last_clicked"]
)


# ==========================================
# PROCESS MAP CLICK + FIND PLACE NAME
# ==========================================

if map_data and map_data.get("last_clicked"):

    clicked = map_data["last_clicked"]

    coordinates = (
        round(clicked["lat"], 6),
        round(clicked["lng"], 6)
    )

    # Respect the public Nominatim usage rate limit
    elapsed = time.time() - st.session_state.last_geocode_time

    if elapsed < 1.1:
        time.sleep(1.1 - elapsed)

    with st.spinner("Finding nearest place name..."):

        place_name = reverse_geocode(
            coordinates[0],
            coordinates[1]
        )

    st.session_state.last_geocode_time = time.time()

    if not place_name:
        place_name = (
            f"Unnamed location "
            f"({coordinates[0]:.4f}, {coordinates[1]:.4f})"
        )

    # Update selected location
    if st.session_state.selection_mode == "Starting Location":

        st.session_state.start_coords = coordinates
        st.session_state.start_name = place_name

    else:

        st.session_state.destination_coords = coordinates
        st.session_state.destination_name = place_name

    # Clear old analysis after changing locations
    st.session_state.analysis = None

    # Rebuild map with updated markers
    st.session_state.map_version += 1
    st.rerun()


# ==========================================
# DISPLAY SELECTED LOCATIONS
# ==========================================

col1, col2 = st.columns(2)

with col1:

    st.markdown("### 🟢 Starting Location")
    st.write(st.session_state.start_name)

    st.caption(
        f"Coordinates: {st.session_state.start_coords}"
    )

with col2:

    st.markdown("### 🔴 Destination")
    st.write(st.session_state.destination_name)

    st.caption(
        f"Coordinates: {st.session_state.destination_coords}"
    )


# ==========================================
# RESET LOCATIONS
# ==========================================

if st.button("Reset Locations"):

    st.session_state.start_coords = DEFAULT_START
    st.session_state.destination_coords = DEFAULT_DESTINATION

    st.session_state.start_name = "Pokhara"
    st.session_state.destination_name = "Australian Camp"

    st.session_state.analysis = None

    st.session_state.map_version += 1

    st.rerun()


# ==========================================
# TREK ANALYSIS
# ==========================================

if submitted:

    start = {
        "lat": st.session_state.start_coords[0],
        "lon": st.session_state.start_coords[1],
        "display_name": st.session_state.start_name
    }

    destination = {
        "lat": st.session_state.destination_coords[0],
        "lon": st.session_state.destination_coords[1],
        "display_name": st.session_state.destination_name
    }

    if start["lat"] == destination["lat"] and start["lon"] == destination["lon"]:

        st.error("Starting location and destination cannot be the same.")

    else:

        with st.spinner(
            "Collecting map, weather and historical hazard data..."
        ):

            try:

                # 1. Generate trekking routes
                routes = get_trekking_routes(start, destination)

                # 2. Retrieve weather forecast
                weather = get_weather_forecast(
                    destination["lat"],
                    destination["lon"],
                    travel_date,
                    int(duration)
                )

                # 3. Retrieve historical disaster records
                disasters = get_bipad_records()
                # 3b. Collect terrain, weather and incident details for each route
                route_details = []

                for route in routes:
                    details = get_route_details(
                        route=route,
                        travel_date=travel_date,
                        duration=int(duration),
                        disasters=disasters
                    )

                    route_details.append(details)

                # 4. Identify destination district
                district = get_district_from_coordinates(
                    destination["lat"],
                    destination["lon"]
                )

                # 5. Generate landslide and flood predictions
                risk = None

                if risk_models is not None and weather.get("available") and district:
                    risk = predict_risks(
                        features=weather["model_features"],
                        district=district,
                        prediction_date=travel_date,
                        model_bundle=risk_models
                    )

                # 6. Store all results
                st.session_state.analysis = {
                    "start": start,
                    "destination": destination,
                    "routes": routes,
                    "route_details": route_details,
                    "weather": weather,
                    "disasters": disasters,
                    "risk": risk,
                    "district": district,
                    "travel_date": travel_date,
                    "duration": int(duration),
                    "start_name": start["display_name"],
                    "destination_name": destination["display_name"]
                }

            except Exception as e:
                st.error(f"Trek analysis failed: {e}")




data = st.session_state.analysis

if data:
    st.subheader(f'{data["start_name"]} → {data["destination_name"]}')
    c1, c2, c3 = st.columns(3)
    c1.metric("Travel date", data["travel_date"].strftime("%d %b %Y"))
    c2.metric("Planned duration", f'{data["duration"]} days')
    c3.metric("Route options", len(data["routes"]))

    tab_map, tab_weather, tab_risk = st.tabs(
        ["🗺️ Routes & map", "🌦️ Weather", "⚠️ Risk assessment"]
    )

    with tab_map:

        st.markdown("### 🗺️ Trekking Route Comparison")

        routes = data["routes"]

        if routes:

            # Identify shortest and fastest routes
            shortest_index = min(
                range(len(routes)),
                key=lambda i: routes[i]["distance_km"]
            )

            fastest_index = min(
                range(len(routes)),
                key=lambda i: routes[i]["duration_hours"]
            )

            # --------------------------------
            # ROUTE HIGHLIGHTS
            # --------------------------------

            st.markdown("#### Route highlights")

            col1, col2 = st.columns(2)

            with col1:
                st.success(
                    f"🏆 Shortest Route: Option {shortest_index + 1}\n\n"
                    f'{routes[shortest_index]["distance_km"]:.2f} km'
                )

            with col2:
                st.info(
                    f"⏱️ Fastest Route: Option {fastest_index + 1}\n\n"
                    f'{routes[fastest_index]["duration_hours"]:.2f} hours'
                )

            st.divider()

            # --------------------------------
            # COMPARISON TABLE
            # --------------------------------

            st.markdown("#### Compare available routes")

            
            route_rows = []

            details_list = data.get("route_details", [])

            for i, route in enumerate(routes):

                details = (
                    details_list[i]
                    if i < len(details_list)
                    else {}
                )

                terrain = details.get("terrain", {})
                weather_details = details.get("weather", {})
                incidents = details.get("incidents", {})

                route_rows.append({
                    "Route": f"Option {i + 1}",
                    "Distance (km)": round(route["distance_km"], 2),
                    "Walking time (hrs)": round(route["duration_hours"], 2),

                    "Elevation gain (m)": (
                        terrain.get("elevation_gain_m", "Unavailable")
                        if terrain.get("available") else "Unavailable"
                    ),

                    "Average temperature (°C)": (
                        weather_details.get("average_max_temperature_c", "Unavailable")
                        if weather_details.get("available") else "Unavailable"
                    ),

                    "Total forecast rainfall (mm)": (
                        weather_details.get("average_total_rainfall_mm", "Unavailable")
                        if weather_details.get("available") else "Unavailable"
                    )
                })

            comparison_df = pd.DataFrame(route_rows)

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )


            st.caption(
                "Walking time is estimated using an average speed of "
                "3 km/h. Actual trekking times depend on terrain, "
                "altitude, weather and individual fitness."
            )

            st.divider()

            # --------------------------------
            # SELECT A ROUTE
            # --------------------------------

            st.markdown("#### Select a route")

            route_options = [
                f"Option {i + 1} - {route['distance_km']:.2f} km"
                for i, route in enumerate(routes)
            ]

            selected_route_label = st.radio(
                "Choose a route to inspect:",
                route_options,
                horizontal=True,
                key=f"route_choice_{st.session_state.map_version}"
            )

            selected_index = route_options.index(selected_route_label)
            selected_route = routes[selected_index]
           
           # Selected route details
            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Selected distance",
                f'{selected_route["distance_km"]:.2f} km'
            )

            c2.metric(
                "Estimated walking time",
                f'{selected_route["duration_hours"]:.2f} hrs'
            )

            c3.metric(
                "Route position",
                f'{selected_index + 1} of {len(routes)}'
            )


            # =================================
            # SELECTED ROUTE DETAILS
            # =================================

            details_list = data.get("route_details", [])

            if selected_index < len(details_list):

                details = details_list[selected_index]

                terrain = details.get("terrain", {})
                route_weather = details.get("weather", {})
                incidents = details.get("incidents", {})

            else:

                st.warning(
                    "Terrain, weather and historical incident details "
                    "could not be generated for this route."
                )

                terrain = {}
                route_weather = {}
                incidents = {}

            st.divider()
            st.markdown("### 🏔️ Terrain Information")

            if terrain["available"]:

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Elevation gain",
                    f'{terrain["elevation_gain_m"]} m'
                )

                c2.metric(
                    "Elevation loss",
                    f'{terrain["elevation_loss_m"]} m'
                )

                c3.metric(
                    "Lowest point",
                    f'{terrain["minimum_elevation_m"]} m'
                )

                c4.metric(
                    "Highest point",
                    f'{terrain["maximum_elevation_m"]} m'
                )

                st.markdown("#### Elevation profile")

                profile = terrain["profile"].set_index("Sample")

                st.area_chart(profile)

                st.caption(terrain["note"])

            else:
                st.warning(terrain["message"])


            # =================================
            # ROUTE WEATHER
            # =================================

            st.divider()
            st.markdown("### 🌦️ Weather Along the Route")

            if route_weather["available"]:

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Average maximum temperature",
                    f'{route_weather["average_max_temperature_c"]} °C'
                )

                c2.metric(
                    "Total forecast rainfall",
                    f'{route_weather["average_total_rainfall_mm"]} mm'
                )

                c3.metric(
                    "Maximum rain probability",
                    f'{route_weather["maximum_rain_probability_percent"]}%'
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Maximum forecast wind",
                    f'{route_weather["maximum_wind_kmh"]} km/h'
                )

                c2.metric(
                    "Forecast days available",
                    route_weather["forecast_days_available"]
                )

                st.caption(route_weather["note"])

            else:
                st.warning(route_weather["message"])


            # =================================
            # HISTORICAL DISASTER INFORMATION
            # =================================

            st.divider()
            st.markdown("### ⚠️ Historical Disaster Incidents")

            if incidents["available"]:

                st.metric(
                    "Recorded incidents within 5 km of sampled route points",
                    incidents["nearby_count"]
                )

                st.caption(
                    f'{incidents["records_with_coordinates"]} records had coordinates; '
                    f'{incidents["records_without_coordinates"]} did not.'
                )

                if not incidents["incidents"].empty:

                    st.dataframe(
                        incidents["incidents"][
                            [
                                "title",
                                "hazard",
                                "district",
                                "date",
                                "distance_from_route_km"
                            ]
                        ].rename(columns={
                            "title": "Incident",
                            "hazard": "Hazard type",
                            "district": "District",
                            "date": "Date",
                            "distance_from_route_km": "Distance from route (km)"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info(
                        "No georeferenced incidents were found within the selected "
                        "5 km search radius. This does not mean the route is hazard-free."
                    )

                st.caption(incidents["note"])

            else:
                st.warning(incidents["message"])


            c2.metric(
                "Estimated walking time",
                f'{selected_route["duration_hours"]:.2f} hrs'
            )

            c3.metric(
                "Route position",
                f'{selected_index + 1} of {len(routes)}'
            )

            # --------------------------------
            # ROUTE MAP
            # --------------------------------

            st.markdown("#### Visual route comparison")

            m = folium.Map(
                location=[
                    data["start"]["lat"],
                    data["start"]["lon"]
                ],
                zoom_start=10,
                tiles="OpenStreetMap"
            )

            # Start marker
            folium.Marker(
                [data["start"]["lat"], data["start"]["lon"]],
                tooltip="Starting location",
                popup=data["start_name"],
                icon=folium.Icon(color="green")
            ).add_to(m)

            # Destination marker
            folium.Marker(
                [
                    data["destination"]["lat"],
                    data["destination"]["lon"]
                ],
                tooltip="Destination",
                popup=data["destination_name"],
                icon=folium.Icon(color="red")
            ).add_to(m)

            colors = ["blue", "purple", "orange"]

            for i, route in enumerate(routes):

                is_selected = i == selected_index

                folium.PolyLine(
                    route["coordinates"],
                    color=colors[i % len(colors)],
                    weight=8 if is_selected else 4,
                    opacity=1.0 if is_selected else 0.55,
                    tooltip=(
                        f'Option {i + 1}: '
                        f'{route["distance_km"]:.2f} km'
                    )
                ).add_to(m)

            st_folium(
                m,
                use_container_width=True,
                height=550,
                key=f"comparison_map_{st.session_state.map_version}_{selected_index}"
            )

            st.caption(
                "Map data © OpenStreetMap contributors. "
                "Route geometry supplied by BRouter."
            )

        else:

            st.warning(
                "No alternative routes were returned. "
                "Try selecting different locations."
            )


    with tab_weather:

        st.markdown("### Destination weather forecast")

        weather = data["weather"]

        if weather.get("available"):

            features = weather["model_features"]

            st.markdown("#### Weather on your selected travel date")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Average temperature",
                f'{features["T2M"]:.1f} °C'
                if pd.notna(features["T2M"]) else "Unavailable"
            )

            c2.metric(
                "Daily rainfall",
                f'{features["precipitation"]:.1f} mm'
                if pd.notna(features["precipitation"]) else "Unavailable"
            )

            c3.metric(
                "Rainfall probability",
                f'{weather["forecast"].iloc[0]["precipitation_probability"]:.0f}%'
                if pd.notna(weather["forecast"].iloc[0]["precipitation_probability"])
                else "Unavailable"
            )

            st.markdown("#### Multi-day forecast")

            forecast_df = weather["forecast"]

            display_columns = [
                "date",
                "temperature_max",
                "precipitation",
                "precipitation_probability",
                "wind_speed_max"
            ]

            st.dataframe(
                forecast_df[display_columns].rename(columns={
                    "date": "Date",
                    "temperature_max": "Max temperature (°C)",
                    "precipitation": "Rainfall (mm)",
                    "precipitation_probability": "Rain probability (%)",
                    "wind_speed_max": "Max wind (km/h)"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("#### Temperature forecast")

            temperature_chart = forecast_df.set_index("date")[
                ["T2M", "temperature_max"]
            ]

            st.line_chart(temperature_chart)

            st.markdown("#### Daily rainfall forecast")

            rainfall_chart = forecast_df.set_index("date")[
                ["precipitation"]
            ]

            st.bar_chart(rainfall_chart)

            st.caption(weather["note"])

        else:

            st.warning(
                weather.get(
                    "message",
                    "Weather forecast unavailable."
                )
            )

        st.caption(
            "Weather forecasts are estimates and may differ from "
            "conditions at higher elevations."
        )

    
    
    with tab_risk:

        st.markdown("### Trekking hazard assessment")

        risk = data["risk"]

        if risk is None:

            st.warning("Risk assessment unavailable.")

            if risk_models is None:
                st.info("Train the models using: python risk_model.py")

            elif not data["weather"].get("available"):
                st.info("Weather data is unavailable.")

            elif not data["district"]:
                st.info("Destination district could not be identified.")

        else:

            st.write(
                f'**Destination district:** {data["district"].title()}'
            )

            def get_risk_style(label):
                label = str(label).lower()

                if "high" in label:
                    return "🔴", "#FEE2E2", "#991B1B"

                elif "moderate" in label or "medium" in label:
                    return "🟡", "#FEF3C7", "#92400E"

                elif "low" in label:
                    return "🟢", "#DCFCE7", "#166534"

                return "⚪", "#E5E7EB", "#374151"

            def display_risk_card(title, result):
                label = result["model_label"]
                emoji, background, foreground = get_risk_style(label)

                st.markdown(
                    f"""
                    <div style="
                        background-color: {background};
                        padding: 22px;
                        border-radius: 12px;
                        margin-bottom: 12px;
                    ">
                        <h3 style="color: {foreground}; margin: 0;">
                            {emoji} {title}
                        </h3>
                        <h2 style="color: {foreground}; margin: 12px 0;">
                            {label}
                        </h2>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            col1, col2 = st.columns(2)

            with col1:
                display_risk_card(
                    "Landslide screening",
                    risk["landslide_occured"]
                )

            with col2:
                display_risk_card(
                    "Flood screening",
                    risk["flood_occured"]
                )

            st.markdown("### Assessment information")

            st.info(risk["warning"])

            with st.expander("View model details"):
                st.write("Model input features:")
                st.json(data["weather"]["model_features"])

                st.write("Model scores (not calibrated probabilities):")

                st.write(
                    "Landslide:",
                    risk["landslide_occured"]["score"]
                )

                st.write(
                    "Flood:",
                    risk["flood_occured"]["score"]
                )

                if risk["missing_features"]:
                    st.warning(
                        "Missing features: "
                        + ", ".join(risk["missing_features"])
                    )

else:
    st.info(
    "Select your starting location and destination on the map, "
    "then click Analyse Trek."
)

st.divider()
st.caption(
    "Prototype only • OpenStreetMap attribution applies • Confirm route access, permits, weather and hazards with official/local sources."
)
