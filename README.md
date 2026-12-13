# TrekMate

### Explore Nepal. Understand the Risks. Trek Smarter.

**TrekMate** is an AI-assisted trekking-planning platform for Nepal. It brings route discovery, route comparison, weather forecasts and environmental hazard-risk information together, helping both local and international trekkers make more informed decisions before heading into the mountains.

> **Our belief:** No trekker should miss out on discovering Nepal because they did not know which routes to explore or which environmental hazards to consider.

**Team:** 1-4-1
**Hackathon theme:** AI for Climate Change

---

## Team

- **Kaustuv Pradhan**
- **Swornim Krishna Gautam**
- **Ritesh Shah**
- **Kunjang Tamang**

---

## The Problem

Nepal's mountains offer extraordinary trekking experiences, but planning a trek involves more than choosing a destination. Weather can change, and routes may pass through areas exposed to landslides, floods and other environmental hazards.

Information about routes, forecasts and past disaster events can be spread across different sources. This makes it harder for trekkers—whether they are visiting Nepal for the first time or exploring their own country—to understand the conditions and potential hazards relevant to a planned journey.

TrekMate addresses this challenge by bringing route planning, weather information and hazard-risk screening into one place. The project focuses on **climate adaptation and risk awareness**: helping trekkers consider changing environmental conditions when planning their journeys.

---

## What TrekMate Does

TrekMate combines trekking route planning with weather and hazard information in a single application.

### Key features

- **Route planning:** Select starting and destination locations and generate alternative route options.
- **Route comparison:** Compare available routes by distance, estimated walking time, elevation gain, average forecast temperature and forecast rainfall. The interface also highlights the shortest and fastest options.
- **Hazard information on the route:** View landslide and flood screening results as part of the trekking-planning experience. Risk levels are shown visually with colour-coded cards, with a dropdown available for the model-generated percentage.
- **Weather along the route:** Review forecast information sampled at route locations, including temperature, rainfall, rain probability and wind.
- **Weather charts:** View temperature and daily rainfall forecasts to understand expected conditions over the available forecast period.
- **AI-assisted itinerary planning:** Generate a draft itinerary to help organise a trekking journey.

*Route times and weather summaries are estimates. Weather sampling is performed at selected route locations, not continuously at every point along the trail.*

---

## How the AI and Risk Assessment Work

TrekMate includes custom machine-learning models intended to estimate potential **landslide and flood risk** for the area being assessed.

### 1. Historical examples

The team reports using Nepal-related historical data spanning **1982–2019**. The training data includes both:

- **Disaster observations:** historical periods associated with recorded landslides or floods.
- **Non-disaster observations:** periods without a recorded landslide or flood in the dataset.

Including both types of observations is important: the model needs examples of conditions associated with recorded events as well as conditions where no event was recorded.

### 2. Learning weather–disaster patterns

The custom models learn patterns from the available historical weather and disaster examples. These patterns are used to assess how current or forecast weather conditions compare with conditions represented in the historical data.

### 3. Assessing current and forecast conditions

When a trek is analysed, TrekMate obtains weather information for relevant locations and uses the model outputs to screen for potential landslide and flood hazards in the area being assessed.

### 4. Showing the results to the trekker

The application displays separate landslide and flood screening results. Colour-coded cards provide a quick visual indication of the model-score category, while the dropdown exposes the corresponding model-generated percentage.

**Important:** These percentages are model outputs, not guarantees that a disaster will or will not occur. They should not be interpreted as scientifically calibrated probabilities unless calibration and independent validation have been demonstrated. TrekMate is a planning and awareness aid, not an official warning service or a substitute for local authorities' advice.

---

## Weather Information

TrekMate uses weather information to help trekkers understand conditions expected around their selected journey. Depending on forecast availability, the interface can show:

- Temperature forecasts.
- Daily rainfall forecasts and total forecast rainfall.
- Rain probability.
- Forecast wind speed.
- Weather summaries sampled at selected points along a route.

The number of forecast days available depends on the date and the weather service's forecast horizon.

---

## Route Planning and Mapping

TrekMate uses geographic data and routing services to support location selection and alternative route generation. Route comparisons can include:

- Distance (km).
- Estimated walking time (hours).
- Elevation gain (m).
- Average forecast temperature (°C).
- Total forecast rainfall (mm).

Walking time is an estimate. The current route-comparison interface notes an average walking-speed assumption of **3 km/h**; actual trekking time depends on terrain, elevation, weather, trail conditions, breaks and individual fitness.

---

## Technologies and Tools

The project brings together a Python application, mapping and routing services, weather data and machine-learning components.

| Technology / service | Role in TrekMate |
|---|---|
| Python | Main application and data-processing language |
| Streamlit | Web application interface |
| Folium | Interactive map visualisation |
| Scikit-learn | Machine-learning models for hazard-risk screening |
| NetworkX | Route-geometry and distance-related graph operations |
| OpenAI API | AI-assisted itinerary generation (where configured) |
| Open-Meteo | Current and forecast weather information |
| BIPAD Portal | Nepal disaster information and incident data |
| OpenStreetMap | Geographic map data |
| Nominatim | Location search and geocoding |
| BRouter | Route calculation and alternative route generation |

---

## Data Sources and Acknowledgements

The following are the source portals and services identified for TrekMate. Please check the exact dataset and endpoint used by each component before changing or extending the data pipeline.

| Source | How it relates to the project | Link |
|---|---|---|
| Nepal BIPAD Portal | Nepal disaster information and incident records | [BIPAD Portal](https://bipadportal.gov.np/) |
| BIPAD API documentation | Public API documentation and available data models | [BIPAD API](https://bipadportal.gov.np/api/) |
| Open-Meteo | Weather forecasts and weather information | [Weather Forecast API documentation](https://open-meteo.com/en/docs) |
| Open-Meteo Historical Weather | Historical weather API documentation; cite as a training-data source only if this is the historical weather source actually used by the team | [Historical Weather API documentation](https://open-meteo.com/en/docs/historical-weather-api) |
| OpenStreetMap | Open geographic data used for map-related functionality | [OpenStreetMap](https://www.openstreetmap.org/) · [Copyright and attribution](https://www.openstreetmap.org/copyright) |
| Nominatim | OpenStreetMap-based geocoding and reverse geocoding | [Nominatim](https://nominatim.org/) |
| BRouter | Routing service used for route calculation and alternatives | [BRouter](https://brouter.de/brouter/) |
| Kaggle Natural Disasters News Dataset | Dataset link supplied by the team; see the provenance note below | [Natural Disasters News Dataset](https://www.kaggle.com/datasets/fliarbi/natural-disasters-news-dataset) |

### Historical training-data provenance

The team reports that its Nepal-related model dataset covers **1982–2019** and includes disaster and non-disaster examples. The Kaggle link above is a separate natural-disaster **news** dataset: its accessible dataset card describes records dated 2019–2026 and fields such as date, country, state, city, themes and keywords. That link alone does **not** verify the source of the Nepal-specific 1982–2019 weather and disaster training data.

Before final submission, the team should add the exact original download/API/source links for the historical weather records and disaster labels used to build the 1982–2019 training dataset. Do not attribute that full historical training dataset to the Kaggle news dataset unless the actual data-preparation pipeline confirms it.

### Attribution

- OpenStreetMap data is provided under the [Open Database License (ODbL)](https://www.openstreetmap.org/copyright). Follow the attribution requirements when using or displaying OSM data.
- Open-Meteo states that its API data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); provide the required attribution when using its data.
- Check the licence and terms of each dataset and service before redistributing the data or using it commercially.

---

## How to Run TrekMate

### Prerequisites

- Python installed.
- Git installed.
- An internet connection for the external mapping, routing and weather services.

### 1. Clone the repository

```bash
git clone https://github.com/swrnim/TrinityPreHackathon-Trekking.git
cd TrinityPreHackathon-Trekking
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser to use TrekMate.

### Optional: AI itinerary configuration

If your local setup uses the OpenAI-powered itinerary option, set your API key as an environment variable before launching the app. Keep the key private and do not commit it to GitHub.

**Windows PowerShell:**

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
streamlit run app.py
```

**macOS / Linux:**

```bash
export OPENAI_API_KEY="your_api_key_here"
streamlit run app.py
```

If the API key is not configured, the application may use its local fallback itinerary behaviour, as implemented in the project.

---

## AI Tools Used During Development

The team used the following AI assistants as development aids during the project:

- DeepSeek
- ChatGPT
- Claude
- Gemini

These tools are acknowledged as development assistance. They are not all presented as models integrated into the TrekMate application. The in-app AI functionality and the custom machine-learning hazard models are described separately above.

---

## Limitations and Responsible Use

TrekMate is an experimental trekking-planning and environmental-risk-awareness project. Please keep the following limitations in mind:

- Model outputs depend on the coverage, quality and representativeness of the historical data and the inputs available for the selected area.
- A district-level screening result should not be treated as a precise prediction for every point on a trail.
- A model-generated percentage is not automatically a calibrated real-world probability. Independent evaluation and probability calibration are needed before interpreting it as one.
- Weather summaries are sampled at selected points along the route and may not represent conditions at every location or elevation.
- Forecasts can change. Check updated forecasts, local notices, trail conditions and official guidance before and during a trek.
- TrekMate is not an emergency-warning system and should not be used as the sole basis for deciding whether a route is safe.

---

## Our Vision

We want TrekMate to become a trusted trekking companion for people exploring Nepal—helping local and international trekkers discover routes, understand changing weather and become more aware of environmental hazards.

Our long-term ambition is to make trekking information easier to access and support more informed decisions in a region where climate-related hazards matter.

**Explore Nepal. Understand the Risks. Trek Smarter.**

---

## Project Repository

[GitHub – TrinityPreHackathon-Trekking](https://github.com/swrnim/TrinityPreHackathon-Trekking)

*Built by Team 1-4-1 for the AI for Climate Change hackathon.*
