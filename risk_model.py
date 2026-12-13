import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

FEATURES = ["rainfall_mm", "historical_event_count", "terrain_proxy", "river_proximity_proxy"]

def _train_demo_models():
    """
    Train on synthetic data solely to demonstrate an ML pipeline.
    These models are NOT trained or validated on Nepal's real hazard inventory.
    """
    rng = np.random.default_rng(21)
    n = 1200
    x = pd.DataFrame({
        "rainfall_mm": rng.gamma(2.0, 18.0, n),
        "historical_event_count": rng.poisson(2.0, n),
        "terrain_proxy": rng.uniform(0, 1, n),
        "river_proximity_proxy": rng.uniform(0, 1, n)
    })
    landslide_score = (
        0.035*x.rainfall_mm + 0.24*x.historical_event_count +
        1.25*x.terrain_proxy + rng.normal(0, 0.7, n)
    )
    flood_score = (
        0.045*x.rainfall_mm + 0.30*x.historical_event_count +
        1.10*x.river_proximity_proxy + rng.normal(0, 0.7, n)
    )
    y_land = (landslide_score > 2.4).astype(int)
    y_flood = (flood_score > 2.6).astype(int)
    land_model = RandomForestClassifier(n_estimators=80, random_state=21)
    flood_model = RandomForestClassifier(n_estimators=80, random_state=22)
    land_model.fit(x, y_land)
    flood_model.fit(x, y_flood)
    return land_model, flood_model

LANDSLIDE_MODEL, FLOOD_MODEL = _train_demo_models()


def estimate_risks(weather: dict, disasters: pd.DataFrame, destination_name: str):
    rain = 0.0
    if weather.get("available") and weather.get("precipitation_mm") is not None:
        rain = float(weather["precipitation_mm"])

    # Count only records whose text mentions landslide/flood. This is a crude demo count,
    # not a spatially validated count for the route corridor.
    text_cols = [c for c in ("title", "hazard") if c in disasters.columns]
    historical_count = 0
    if not disasters.empty and text_cols:
        combined = disasters[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        historical_count = int(combined.str.contains("landslide|flood|inundation", regex=True).sum())

    # These proxies are intentionally neutral placeholders because this MVP does not yet
    # retrieve route elevation, slope rasters or river-distance layers.
    terrain_proxy = 0.5
    river_proximity_proxy = 0.5
    sample = pd.DataFrame([{
        "rainfall_mm": rain,
        "historical_event_count": historical_count,
        "terrain_proxy": terrain_proxy,
        "river_proximity_proxy": river_proximity_proxy
    }], columns=FEATURES)

    p_land = float(LANDSLIDE_MODEL.predict_proba(sample)[0][1])
    p_flood = float(FLOOD_MODEL.predict_proba(sample)[0][1])

    def label(p):
        if p < 0.35:
            return "Lower demo score"
        if p < 0.65:
            return "Moderate demo score"
        return "Higher demo score"

    return {
        "landslide_label": label(p_land),
        "flood_label": label(p_flood),
        "record_count": historical_count,
        "historical_data_used": not disasters.empty,
        "explanation": (
            f"Demo classifier outputs: landslide {p_land:.0%}, flood {p_flood:.0%}. "
            "Inputs include forecast rainfall and a broad BIPAD text count; terrain and river proximity "
            "are neutral placeholders. Scores are not calibrated real-world probabilities."
        )
    }
