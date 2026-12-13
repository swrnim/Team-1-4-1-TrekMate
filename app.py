import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from datetime import date, timedelta

from data_sources import geocode_place, get_weather, get_bipad_records
from route_engine import get_trekking_routes
from risk_model import estimate_risks
from llm_helper import make_itinerary

st.set_page_config(page_title="Nepal Trek Intelligence System", page_icon="🏔️", layout="wide")

st.title("🏔️ Nepal Trek Intelligence System")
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

with st.sidebar:
    st.header("Trek Planner")

    st.markdown("### Select your route")

    start_name = st.selectbox(
        "Starting Location",
        options=list(LOCATIONS.keys()),
        index=list(LOCATIONS.keys()).index("Pokhara"),
        key="start_location"
    )

    destination_name = st.selectbox(
        "Trekking Destination",
        options=list(LOCATIONS.keys()),
        index=list(LOCATIONS.keys()).index("Australian Camp"),
        key="destination_location"
    )

    st.markdown("---")
        
    travel_date = st.date_input("Travel Date")
    duration = st.number_input(
        "Duration (days)",
        min_value=1,
        max_value=60,
        value=4
    )

    submitted = st.button("Analyse Trek", type="primary")

start = {
    "lat": LOCATIONS[start_name][0],
    "lon": LOCATIONS[start_name][1],
    "display_name": start_name
}

destination = {
    "lat": LOCATIONS[destination_name][0],
    "lon": LOCATIONS[destination_name][1],
    "display_name": destination_name
}

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if submitted:
    if start_name == destination_name:
        st.error("Starting location and destination cannot be the same.")
    else:
        with st.spinner("Collecting map, weather and historical hazard data..."):
            try:
                start = {
                    "lat": LOCATIONS[start_name][0],
                    "lon": LOCATIONS[start_name][1],
                    "display_name": start_name
                }

                destination = {
                    "lat": LOCATIONS[destination_name][0],
                    "lon": LOCATIONS[destination_name][1],
                    "display_name": destination_name
                }
                routes = get_trekking_routes(start, destination)
                weather = get_weather(destination["lat"], destination["lon"], travel_date)
                disasters = get_bipad_records()
                risk = estimate_risks(weather, disasters, destination_name)
                st.session_state.analysis = {
                    "start": start, "destination": destination, "routes": routes,
                    "weather": weather, "disasters": disasters, "risk": risk,
                    "travel_date": travel_date, "duration": int(duration),
                    "start_name": start_name, "destination_name": destination_name
                }
            except Exception as exc:
                st.error(f"Could not complete the analysis: {exc}")
                st.info("Check your internet connection and try again. Some public data services may be temporarily unavailable.")

data = st.session_state.analysis

if data:
    st.subheader(f'{data["start_name"]} → {data["destination_name"]}')
    c1, c2, c3 = st.columns(3)
    c1.metric("Travel date", data["travel_date"].strftime("%d %b %Y"))
    c2.metric("Planned duration", f'{data["duration"]} days')
    c3.metric("Route options", len(data["routes"]))

    tab_map, tab_weather, tab_risk, tab_itinerary = st.tabs(
        ["🗺️ Routes & map", "🌦️ Weather", "⚠️ Risk assessment", "🧭 AI itinerary"]
    )

    with tab_map:
        st.markdown("### Trekking route comparison")
        if data["routes"]:
            route_rows = []
            for i, route in enumerate(data["routes"], start=1):
                route_rows.append({
                    "Route": f"Option {i}",
                    "Distance (km)": round(route["distance_km"], 1),
                    "Estimated walking time (hrs)": round(route["duration_hours"], 1),
                    "Source": route["source"]
                })
            st.dataframe(pd.DataFrame(route_rows), use_container_width=True, hide_index=True)

            m = folium.Map(
                location=[data["start"]["lat"], data["start"]["lon"]],
                zoom_start=10, tiles="OpenStreetMap"
            )
            folium.Marker(
                [data["start"]["lat"], data["start"]["lon"]],
                tooltip="Start: " + data["start_name"], icon=folium.Icon(color="green")
            ).add_to(m)
            folium.Marker(
                [data["destination"]["lat"], data["destination"]["lon"]],
                tooltip="Destination: " + data["destination_name"], icon=folium.Icon(color="red")
            ).add_to(m)
            colors = ["blue", "purple", "orange"]
            for i, route in enumerate(data["routes"]):
                folium.PolyLine(
                    route["coordinates"], color=colors[i % len(colors)], weight=5,
                    opacity=0.8, tooltip=f'Option {i+1}: {route["distance_km"]:.1f} km'
                ).add_to(m)
            st_folium(m, use_container_width=True, height=500)
            st.caption("Map data © OpenStreetMap contributors. Route geometry is supplied by BRouter using OSM data.")
        else:
            st.info("No route geometry was returned. Confirm the place names or try a nearby trekking waypoint.")

    with tab_weather:
        st.markdown("### Forecast at destination")
        weather = data["weather"]
        if weather.get("available"):
            a, b, c = st.columns(3)
            a.metric("Maximum temperature", f'{weather["temperature_max"]} °C')
            b.metric("Precipitation", f'{weather["precipitation_mm"]} mm')
            c.metric("Max precipitation probability", f'{weather["precipitation_probability"]}%')
            st.write(f'Forecast date: **{weather["date"]}**')
            st.caption(weather.get("note", "Open-Meteo forecast. Conditions can change."))
        else:
            st.info(weather.get("message", "Weather forecast unavailable for this date."))
        st.caption("Weather information is a forecast, not a local mountain observation or official warning.")

    with tab_risk:
        st.markdown("### Experimental hazard screening")
        st.write("These model outputs are demonstrations, not calibrated probabilities of an actual landslide or flood.")
        r1, r2 = st.columns(2)
        r1.metric("Landslide screening", data["risk"]["landslide_label"])
        r2.metric("Flood screening", data["risk"]["flood_label"])
        st.write(f'**Historical BIPAD records retrieved:** {data["risk"]["record_count"]}')
        st.write(f'**Model note:** {data["risk"]["explanation"]}')
        if not data["risk"]["historical_data_used"]:
            st.info("Historical incident records could not be reliably matched to this route. The demo therefore uses limited placeholder context.")
        st.error(
            "Do not interpret Low / Medium / High as a safety clearance. This prototype has no validated local training set, "
            "terrain model, river gauge integration or live official alert feed."
        )
        if not data["disasters"].empty:
            st.markdown("#### Sample historical records returned by BIPAD")
            st.dataframe(data["disasters"].head(10), use_container_width=True, hide_index=True)

    with tab_itinerary:
        st.markdown("### Suggested itinerary")
        if st.button("Generate itinerary and hazard notes"):
            with st.spinner("Preparing itinerary..."):
                result = make_itinerary(
                    data["start_name"], data["destination_name"], data["travel_date"],
                    data["duration"], data["routes"], data["weather"], data["risk"]
                )
                st.session_state["itinerary_result"] = result
        if st.session_state.get("itinerary_result"):
            st.markdown(st.session_state["itinerary_result"])
        else:
            st.info("Generate a draft itinerary. The LLM will be used if OPENAI_API_KEY is configured; otherwise a local template is shown.")
else:
    st.info("Enter your trek details in the sidebar and select **Analyse trek** to begin.")

st.divider()
st.caption(
    "Prototype only • OpenStreetMap attribution applies • Confirm route access, permits, weather and hazards with official/local sources."
)
