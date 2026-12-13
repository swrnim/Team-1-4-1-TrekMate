
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path(
    os.getenv("TREK_DATA_PATH", "data/landslide_records.csv")
)

MODEL_PATH = Path("models/trek_risk_models.joblib")

NUMERIC_FEATURES = [
    "T2M",
    "precipitation",
    "rainfall_3day_sum",
    "rainfall_7day_sum",
    "rainfall_30day_sum",
    "temp_7day_avg",
    "month_sin",
    "month_cos"
]

CATEGORICAL_FEATURES = ["district"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGETS = [
    "landslide_occured",
    "flood_occured"
]


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------


def load_dataset(file_path=DATA_PATH):
    """
    Load historical landslide records from CSV or Excel.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)

    elif file_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)

    else:
        raise ValueError(
            "Unsupported file format. Use CSV or Excel."
        )

    # Standardize column names
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    # Rename dataset columns to match model requirements
    aliases = {
        "t2m": "T2M",
        "landslide_occurred": "landslide_occured",
        "flood_occurred": "flood_occured"
    }

    df = df.rename(columns=aliases)

    # Only check columns that actually exist in the raw dataset.
    # month_sin and month_cos are generated later.
    required_columns = [
        "T2M",
        "precipitation",
        "date",
        "district",
        "landslide_occured",
        "flood_occured",
        "rainfall_3day_sum",
        "rainfall_7day_sum",
        "rainfall_30day_sum",
        "temp_7day_avg"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    return df


# --------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------

def convert_target_to_binary(series):
    """
    Convert target values into 0 and 1.
    """

    numeric = pd.to_numeric(series, errors="coerce")

    # Handle numeric 0/1 values
    result = numeric.copy()

    # Handle text values
    text_values = series.astype(str).str.strip().str.lower()

    mapping = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "occurred": 1,
        "not occurred": 0,
        "not_occurred": 0,
        "landslide": 1,
        "flood": 1,
        "none": 0
    }

    mapped = text_values.map(mapping)

    result = result.fillna(mapped)

    # Keep only valid binary labels
    result = result.where(result.isin([0, 1]))

    return result


def prepare_features(df):
    """
    Prepare weather, date and district features.
    """

    df = df.copy()

    # Convert date into datetime
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    # Extract seasonal information
    month = df["date"].dt.month

    # Cyclical encoding preserves the relationship
    # between December and January.
    df["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    # Convert numeric columns
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Standardize district names
    df["district"] = (
        df["district"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace("", pd.NA)
    )

    return df


# --------------------------------------------------
# 4. CREATE RANDOM FOREST MODEL
# --------------------------------------------------

def create_model():
    """
    Create a preprocessing and Random Forest pipeline.
    """

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    return model


# --------------------------------------------------
# 5. TRAIN AND EVALUATE A MODEL
# --------------------------------------------------

def train_single_model(df, target):
    """
    Train one model using a chronological train/test split.

    Earlier records are used for training.
    Later records are reserved for testing.
    """

    data = df.dropna(
        subset=["date", target]
    ).copy()

    data[target] = convert_target_to_binary(
        data[target]
    )

    data = data.dropna(
        subset=[target]
    )

    data[target] = data[target].astype(int)

    if data[target].nunique() < 2:
        raise ValueError(
            f"{target} must contain both 0 and 1 labels."
        )

    data = data.sort_values("date")

    unique_dates = np.sort(
        data["date"].dropna().unique()
    )

    if len(unique_dates) < 2:
        raise ValueError(
            "At least two different dates are required "
            "for a chronological train/test split."
        )

    # Use the first 80% of dates for training
    split_index = int(len(unique_dates) * 0.8)
    split_index = max(1, min(split_index, len(unique_dates) - 1))

    split_date = unique_dates[split_index]

    train_data = data[
        data["date"] < split_date
    ]

    test_data = data[
        data["date"] >= split_date
    ]

    if train_data[target].nunique() < 2:
        raise ValueError(
            f"The training data for {target} contains only "
            "one class. More historical data is needed."
        )

    if test_data.empty:
        raise ValueError(
            f"No test records available for {target}."
        )

    X_train = train_data[FEATURES]
    y_train = train_data[target]

    X_test = test_data[FEATURES]
    y_test = test_data[target]

    model = create_model()

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    positive_index = list(
        model.named_steps["classifier"].classes_
    ).index(1)

    positive_probabilities = probabilities[:, positive_index]

    # Evaluate
    metrics = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),

        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),

        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),

        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),

        "roc_auc": (
            roc_auc_score(y_test, positive_probabilities)
            if y_test.nunique() == 2
            else None
        ),

        "training_records": len(train_data),

        "testing_records": len(test_data),

        "positive_training_records": int(
            y_train.sum()
        ),

        "positive_testing_records": int(
            y_test.sum()
        ),

        "split_date": str(
            pd.Timestamp(split_date).date()
        ),

        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    }

    return model, metrics


# --------------------------------------------------
# 6. TRAIN BOTH RISK MODELS
# --------------------------------------------------

def train_risk_models(file_path=DATA_PATH):
    """
    Train separate landslide and flood classifiers.
    """

    print("Loading historical dataset...")

    df = load_dataset(file_path)

    print("Preparing dataset...")

    df = prepare_features(df)

    models = {}
    metrics = {}

    for target in TARGETS:

        print(f"\nTraining {target} model...")

        model, evaluation = train_single_model(
            df,
            target
        )

        models[target] = model
        metrics[target] = evaluation

        print(f"\nResults for {target}:")
        print(
            f"Accuracy: {evaluation['accuracy']:.3f}"
        )
        print(
            f"Precision: {evaluation['precision']:.3f}"
        )
        print(
            f"Recall: {evaluation['recall']:.3f}"
        )
        print(
            f"F1 Score: {evaluation['f1_score']:.3f}"
        )

        print(evaluation["classification_report"])

    # Save trained models
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "models": models,
            "metrics": metrics,
            "features": FEATURES
        },
        MODEL_PATH
    )

    print("\nBoth models saved successfully.")

    return {
        "models": models,
        "metrics": metrics
    }


# --------------------------------------------------
# 7. LOAD SAVED MODELS
# --------------------------------------------------

def load_risk_models():
    """
    Load previously trained models.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained models not found. "
            "Run train_risk_models() first."
        )

    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# 8. PREPARE NEW PREDICTION DATA
# --------------------------------------------------

def prepare_prediction_data(features, district, prediction_date):
    """
    Convert current weather information into model inputs.

    Missing weather features are imputed by the training
    pipeline, so check the returned missing-feature list.
    """

    prediction_date = pd.to_datetime(
        prediction_date,
        errors="coerce"
    )

    if pd.isna(prediction_date):
        raise ValueError("Invalid prediction date.")

    month = prediction_date.month

    row = {
        "T2M": features.get("T2M"),
        "precipitation": features.get("precipitation"),
        "rainfall_3day_sum": features.get("rainfall_3day_sum"),
        "rainfall_7day_sum": features.get("rainfall_7day_sum"),
        "rainfall_30day_sum": features.get("rainfall_30day_sum"),
        "temp_7day_avg": features.get("temp_7day_avg"),

        "month_sin": np.sin(
            2 * np.pi * month / 12
        ),

        "month_cos": np.cos(
            2 * np.pi * month / 12
        ),

        "district": str(district).strip().lower()
    }

    missing_features = [
        key for key in FEATURES
        if row.get(key) is None or pd.isna(row.get(key))
    ]

    return pd.DataFrame([row]), missing_features


# --------------------------------------------------
# 9. PREDICT LANDSLIDE AND FLOOD SCORES
# --------------------------------------------------

def predict_risks(
    features,
    district,
    prediction_date,
    model_bundle=None
):
    """
    Predict landslide and flood model scores.

    These scores are classifier outputs, not calibrated
    real-world probabilities.
    """

    if model_bundle is None:
        model_bundle = load_risk_models()

    models = model_bundle["models"]

    X, missing_features = prepare_prediction_data(
        features,
        district,
        prediction_date
    )

    results = {}

    for target in TARGETS:

        model = models[target]

        probabilities = model.predict_proba(X)[0]

        positive_index = list(
            model.named_steps["classifier"].classes_
        ).index(1)

        score = float(
            probabilities[positive_index]
        )

        results[target] = {
            "score": round(score * 100, 2),
            "model_label": get_risk_label(score)
        }

    results["missing_features"] = missing_features

    results["district"] = district

    results["prediction_date"] = str(
        pd.to_datetime(prediction_date).date()
    )

    results["warning"] = (
        "These are experimental model scores, not verified "
        "hazard probabilities or real-time safety assessments."
    )

    if missing_features:
        results["data_note"] = (
            "Some prediction inputs were missing and were "
            "filled using training-data median or most-frequent "
            "values. Scores may be less reliable."
        )

    return results


# --------------------------------------------------
# 10. CONVERT SCORES INTO LABELS
# --------------------------------------------------

def get_risk_label(score):
    """
    Convert a model score into a simple display category.

    These thresholds are demonstration thresholds,
    not official hazard warning levels.
    """

    if score < 0.35:
        return "Lower model score"

    elif score < 0.65:
        return "Moderate model score"

    else:
        return "Higher model score"


# --------------------------------------------------
# 11. OPTIONAL: DISPLAY MODEL PERFORMANCE
# --------------------------------------------------

def print_model_metrics(model_bundle=None):
    """
    Print evaluation metrics for both models.
    """

    if model_bundle is None:
        model_bundle = load_risk_models()

    metrics = model_bundle["metrics"]

    for target, result in metrics.items():

        print("\n------------------------------")
        print(target.upper())
        print("------------------------------")

        for key, value in result.items():

            if key == "classification_report":
                continue

            print(f"{key}: {value}")

        print("\nClassification report:")
        print(result["classification_report"])


# --------------------------------------------------
# 12. RUN THIS FILE DIRECTLY TO TRAIN THE MODELS
# --------------------------------------------------

if __name__ == "__main__":

    trained_models = train_risk_models()

    print_model_metrics(trained_models)
