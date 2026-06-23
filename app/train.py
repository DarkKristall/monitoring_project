from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(os.getenv("DATA_PATH", "data/winequality-red.csv"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
RANDOM_STATE = 42
TARGET_THRESHOLD = 6

FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

API_TO_CSV_COLUMNS = {
    "fixed_acidity": "fixed acidity",
    "volatile_acidity": "volatile acidity",
    "citric_acid": "citric acid",
    "residual_sugar": "residual sugar",
    "chlorides": "chlorides",
    "free_sulfur_dioxide": "free sulfur dioxide",
    "total_sulfur_dioxide": "total sulfur dioxide",
    "density": "density",
    "pH": "pH",
    "sulphates": "sulphates",
    "alcohol": "alcohol",
}


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the red wine dataset. The original CSV uses ';' as a separator."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, sep=";")
    missing = set(FEATURE_COLUMNS + ["quality"]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset does not contain expected columns: {sorted(missing)}")
    return df


def make_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Prepare features X and binary target y: 1 = good wine, 0 = bad/average wine."""
    X = df[FEATURE_COLUMNS].astype(float)
    y = (df["quality"] >= TARGET_THRESHOLD).astype(int).to_numpy()
    return X, y


def validation_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    X, y = make_features_and_target(df)
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def train_initial_model(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> dict:
    """Train a model that supports incremental updates through partial_fit."""
    df = load_dataset(data_path)
    X_train, X_val, y_train, y_val = validation_split(df)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    classifier = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        max_iter=1,
        learning_rate="optimal",
        random_state=RANDOM_STATE,
        warm_start=True,
    )

    classes = np.array([0, 1])
    # Several epochs make SGDClassifier more stable than a single partial_fit call.
    for _ in range(25):
        classifier.partial_fit(X_train_scaled, y_train, classes=classes)

    y_pred = classifier.predict(X_val_scaled)
    score = float(accuracy_score(y_val, y_pred))
    f1 = float(f1_score(y_val, y_pred))

    bundle = {
        "classifier": classifier,
        "scaler": scaler,
        "feature_columns": FEATURE_COLUMNS,
        "api_to_csv_columns": API_TO_CSV_COLUMNS,
        "target_threshold": TARGET_THRESHOLD,
        "train_rows_seen": int(len(X_train)),
        "validation_score": score,
        "validation_f1": f1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def load_model(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        return train_initial_model(DATA_PATH, model_path)
    return joblib.load(model_path)


def evaluate_model(bundle: dict, df: pd.DataFrame | None = None) -> dict[str, float]:
    if df is None:
        df = load_dataset(DATA_PATH)

    _, X_val, _, y_val = validation_split(df)
    X_val_scaled = bundle["scaler"].transform(X_val)
    y_pred = bundle["classifier"].predict(X_val_scaled)

    return {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "f1": float(f1_score(y_val, y_pred)),
    }


def update_model_with_batch(bundle: dict, X_batch: pd.DataFrame, y_batch: np.ndarray) -> dict:
    """Incrementally update the classifier. This is the project 'дообучение' part."""
    X_batch = X_batch[FEATURE_COLUMNS].astype(float)
    y_batch = np.asarray(y_batch).astype(int)

    X_batch_scaled = bundle["scaler"].transform(X_batch)
    bundle["classifier"].partial_fit(X_batch_scaled, y_batch, classes=np.array([0, 1]))

    bundle["train_rows_seen"] = int(bundle.get("train_rows_seen", 0) + len(X_batch))
    bundle["updated_at"] = datetime.now(timezone.utc).isoformat()
    return bundle


def save_model(bundle: dict, model_path: Path = MODEL_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)


if __name__ == "__main__":
    trained_bundle = train_initial_model()
    print(
        "Model trained. "
        f"accuracy={trained_bundle['validation_score']:.4f}, "
        f"f1={trained_bundle['validation_f1']:.4f}, "
        f"saved_to={MODEL_PATH}"
    )
