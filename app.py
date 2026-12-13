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

st.warning(
    "SAFETY NOTICE: This is an experimental planning demo, not a navigation system or an official warning service. "
    "Its ML scores are trained on synthetic demonstration data and must not be used to decide whether a trek is safe. "
    "Always check current notices from Nepal's Department of Hydrology and Meteorology, local authorities, park offices "
    "and experienced guides before travelling."
)

with st.sidebar:
    st.header("Trek details")
    start_text = st.text_input("Starting location", "Pokhara, Nepal")
    destination_text = st.text_input("Trekking destination", "Australian Camp, Nepal")
    travel_date = st.date_input("Travel date", value=date.today() + timedelta(days=3), min_value=date.today())
    duration = st.number_input("Duration (days)", min_value=1, max_value=60, value=4, step=1)
    submitted = st.button("Analyse trek", type="primary", use_container_width=True)
    st.divider()
    st.caption("Data sources: OpenStreetMap / BRouter, Open-Meteo and BIPAD Portal. Network access is required.")

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if submitted:
    if not start_text.strip() or not destination_text.strip():
        st.error("Enter both a starting location and a destination.")
    else:
        with st.spinner("Collecting map, weather and historical hazard data..."):
            try:
                start = geocode_place(start_text)
                destination = geocode_place(destination_text)
                routes = get_trekking_routes(start, destination)
                weather = get_weather(destination["lat"], destination["lon"], travel_date)
                disasters = get_bipad_records()
                risk = estimate_risks(weather, disasters, destination_text)
                st.session_state.analysis = {
                    "start": start, "destination": destination, "routes": routes,
                    "weather": weather, "disasters": disasters, "risk": risk,
                    "travel_date": travel_date, "duration": int(duration),
                    "start_text": start_text, "destination_text": destination_text
                }
            except Exception as exc:
                st.error(f"Could not complete the analysis: {exc}")
                st.info("Check your internet connection and try again. Some public data services may be temporarily unavailable.")

data = st.session_state.analysis

if data:
    st.subheader(f'{data["start_text"]} → {data["destination_text"]}')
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
                tooltip="Start: " + data["start_text"], icon=folium.Icon(color="green")
            ).add_to(m)
            folium.Marker(
                [data["destination"]["lat"], data["destination"]["lon"]],
                tooltip="Destination: " + data["destination_text"], icon=folium.Icon(color="red")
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
                    data["start_text"], data["destination_text"], data["travel_date"],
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
