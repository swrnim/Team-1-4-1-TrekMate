import os

def make_itinerary(start, destination, travel_date, duration, routes, weather, risk):
    """Use an OpenAI-compatible API when configured; otherwise return a safe template."""
    route_summary = "No verified route geometry was returned."
    if routes:
        route_summary = "\n".join(
            f"- Option {i+1}: {r['distance_km']:.1f} km, estimated {r['duration_hours']:.1f} walking hours"
            for i, r in enumerate(routes)
        )
    weather_summary = (
        f"Forecast: max temperature {weather.get('temperature_max')}°C; "
        f"precipitation {weather.get('precipitation_mm')} mm."
        if weather.get("available") else weather.get("message", "No forecast available for the selected date.")
    )
    prompt = f"""
Create a cautious draft trekking itinerary for a hackathon demo.
Start: {start}
Destination: {destination}
Date: {travel_date}
Duration: {duration} days
Route options:
{route_summary}
Weather:
{weather_summary}
Experimental risk screen:
{risk['explanation']}

Requirements:
- Clearly label this as a draft, not verified navigation or safety advice.
- Do not invent trail stages, accommodation, permits, opening status, rescue contacts or current warnings.
- Suggest checking local authorities, park offices, licensed guides and official weather/disaster bulletins.
- Include a flexible daily outline, preparation checklist, hazard questions to verify locally, and conditions that should prompt postponing or changing plans.
- If exact route stage information is missing, say so and ask the user to confirm stages with a qualified local guide.
"""
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": "You are a cautious trekking planning assistant. Never present experimental scores as official warnings."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4
            )
            return response.choices[0].message.content
        except Exception as exc:
            api_error = f"LLM API unavailable ({type(exc).__name__}); showing local template instead."
    else:
        api_error = "OPENAI_API_KEY is not configured; showing local template."

    return f"""
**Draft itinerary — {start} to {destination}**

_{api_error}_

**Route information**
{route_summary}

**Weather**
{weather_summary}

**Suggested planning structure**
- **Day 1:** Confirm the approach journey, permits and trail conditions with a local guide. Keep the schedule flexible.
- **Middle days:** Follow only the locally verified stage plan. Reassess weather and trail conditions each morning.
- **Final day:** Allow time for a safe return and transport contingency.

**Hazards to verify**
- Recent rainfall, slope instability, river levels and any trail or bridge closures.
- Local forecasts at the elevations along the route, not only at the destination coordinate.
- Official notices from relevant local authorities, park offices and Nepal's Department of Hydrology and Meteorology.

**Before departure**
- Share the itinerary with a trusted contact and travel with an appropriately qualified guide.
- Confirm permits, accommodation, communications coverage, insurance and emergency arrangements.
- Do not rely on this prototype's ML labels as a go/no-go decision.

**Important:** This is an automatically generated planning draft. It does not verify trail access, current hazards or rescue availability.
"""
