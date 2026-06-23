from __future__ import annotations

import random
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from app.train import (
    API_TO_CSV_COLUMNS,
    FEATURE_COLUMNS,
    DATA_PATH,
    evaluate_model,
    load_dataset,
    load_model,
    make_features_and_target,
    save_model,
    update_model_with_batch,
)

model_lock = threading.Lock()
model_bundle: dict = {}

# Prometheus metrics. Grafana will query these names.
MODEL_ACCURACY = Gauge("model_accuracy_score", "Current validation accuracy of the wine model")
MODEL_F1 = Gauge("model_f1_score", "Current validation F1 score of the wine model")
TRAIN_ROWS_SEEN = Gauge("model_train_rows_seen_total", "Rows used by the model including incremental retraining")
PREDICTION_REQUESTS = Counter("model_prediction_requests_total", "Total number of prediction requests")
PREDICTION_ERRORS = Counter("model_prediction_errors_total", "Total number of failed prediction requests")
PREDICTION_LATENCY = Histogram("model_prediction_latency_seconds", "Prediction latency in seconds")
RETRAIN_REQUESTS = Counter("model_retrain_requests_total", "Total number of retrain requests")
RETRAIN_BATCH_SIZE = Gauge("model_last_retrain_batch_size", "Number of rows in the last retraining batch")


class WineFeatures(BaseModel):
    fixed_acidity: float = Field(..., example=7.4)
    volatile_acidity: float = Field(..., example=0.70)
    citric_acid: float = Field(..., example=0.00)
    residual_sugar: float = Field(..., example=1.9)
    chlorides: float = Field(..., example=0.076)
    free_sulfur_dioxide: float = Field(..., example=11.0)
    total_sulfur_dioxide: float = Field(..., example=34.0)
    density: float = Field(..., example=0.9978)
    pH: float = Field(..., example=3.51)
    sulphates: float = Field(..., example=0.56)
    alcohol: float = Field(..., example=9.4)


class WineTrainingRecord(WineFeatures):
    quality: int = Field(..., ge=3, le=8, example=5)


class RetrainRequest(BaseModel):
    records: Optional[list[WineTrainingRecord]] = None
    sample_size: int = Field(default=120, ge=1, le=1000)


def update_prometheus_model_metrics(bundle: dict) -> None:
    metrics = evaluate_model(bundle)
    bundle["validation_score"] = metrics["accuracy"]
    bundle["validation_f1"] = metrics["f1"]

    MODEL_ACCURACY.set(metrics["accuracy"])
    MODEL_F1.set(metrics["f1"])
    TRAIN_ROWS_SEEN.set(bundle.get("train_rows_seen", 0))


def wine_features_to_dataframe(record: WineFeatures) -> pd.DataFrame:
    data = record.model_dump()
    row = {csv_col: data[api_col] for api_col, csv_col in API_TO_CSV_COLUMNS.items()}
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def training_records_to_xy(records: list[WineTrainingRecord]) -> tuple[pd.DataFrame, list[int]]:
    rows = []
    y = []
    for record in records:
        data = record.model_dump()
        rows.append({csv_col: data[api_col] for api_col, csv_col in API_TO_CSV_COLUMNS.items()})
        y.append(1 if data["quality"] >= 6 else 0)
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS), y


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_bundle
    with model_lock:
        model_bundle = load_model()
        update_prometheus_model_metrics(model_bundle)
    yield


app = FastAPI(
    title="Wine Quality Model Monitoring",
    description="FastAPI service with model predictions, Prometheus metrics and incremental retraining.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/metrics", make_asgi_app())


@app.get("/")
def root() -> dict:
    return {
        "service": "wine-quality-model",
        "docs": "/docs",
        "metrics": "/metrics",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict:
    with model_lock:
        return {
            "status": "ok",
            "validation_accuracy": model_bundle.get("validation_score"),
            "validation_f1": model_bundle.get("validation_f1"),
            "train_rows_seen": model_bundle.get("train_rows_seen"),
            "model_updated_at": model_bundle.get("updated_at"),
        }


@app.post("/predict")
def predict(record: WineFeatures) -> dict:
    start_time = time.perf_counter()
    PREDICTION_REQUESTS.inc()

    try:
        X = wine_features_to_dataframe(record)
        with model_lock:
            X_scaled = model_bundle["scaler"].transform(X)
            prediction = int(model_bundle["classifier"].predict(X_scaled)[0])
            probability = float(model_bundle["classifier"].predict_proba(X_scaled)[0][prediction])

        return {
            "prediction": prediction,
            "label": "good_wine" if prediction == 1 else "bad_or_average_wine",
            "probability_of_predicted_class": probability,
        }
    except Exception:
        PREDICTION_ERRORS.inc()
        raise
    finally:
        PREDICTION_LATENCY.observe(time.perf_counter() - start_time)


@app.post("/retrain")
def retrain(request: RetrainRequest) -> dict:
    """
    Incrementally update the model.

    If records are not passed, the endpoint takes a random batch from the original dataset.
    This makes it easy to demonstrate retraining during project review.
    """
    RETRAIN_REQUESTS.inc()

    if request.records:
        X_batch, y_batch = training_records_to_xy(request.records)
    else:
        df = load_dataset(DATA_PATH)
        batch_size = min(request.sample_size, len(df))
        random_state = random.randint(0, 10_000)
        batch = df.sample(n=batch_size, random_state=random_state)
        X_batch, y_batch = make_features_and_target(batch)

    with model_lock:
        update_model_with_batch(model_bundle, X_batch, y_batch)
        update_prometheus_model_metrics(model_bundle)
        save_model(model_bundle)

        accuracy = model_bundle["validation_score"]
        f1 = model_bundle["validation_f1"]
        rows_seen = model_bundle["train_rows_seen"]

    RETRAIN_BATCH_SIZE.set(len(X_batch))

    return {
        "status": "model_updated",
        "batch_size": len(X_batch),
        "validation_accuracy": accuracy,
        "validation_f1": f1,
        "train_rows_seen": rows_seen,
    }


@app.get("/model-info")
def model_info() -> dict:
    with model_lock:
        return {
            "model_type": type(model_bundle["classifier"]).__name__,
            "can_be_incrementally_retrained": hasattr(model_bundle["classifier"], "partial_fit"),
            "features": FEATURE_COLUMNS,
            "target": "quality >= 6",
            "validation_accuracy": model_bundle.get("validation_score"),
            "validation_f1": model_bundle.get("validation_f1"),
            "train_rows_seen": model_bundle.get("train_rows_seen"),
            "created_at": model_bundle.get("created_at"),
            "updated_at": model_bundle.get("updated_at"),
        }
