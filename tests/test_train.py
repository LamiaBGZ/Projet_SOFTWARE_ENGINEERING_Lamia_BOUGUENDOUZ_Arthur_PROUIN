from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.train import train_model


def _sample_dataset() -> pd.DataFrame:
    """Crée un petit jeu de données synthétique compatible avec clean_data."""
    return pd.DataFrame(
        {
            "customerID": [f"C{i:03d}" for i in range(1, 21)],
            "gender": ["Female", "Male"] * 10,
            "SeniorCitizen": [0, 1] * 10,
            "Partner": ["Yes", "No"] * 10,
            "Dependents": ["No", "Yes"] * 10,
            "tenure": list(range(1, 21)),
            "PhoneService": ["Yes"] * 20,
            "MultipleLines": ["No", "Yes"] * 10,
            "InternetService": ["DSL", "Fiber optic", "No", "DSL"] * 5,
            "OnlineSecurity": ["No", "Yes", "No internet service", "No"] * 5,
            "OnlineBackup": ["Yes", "No", "No internet service", "Yes"] * 5,
            "DeviceProtection": ["No", "Yes", "No internet service", "No"] * 5,
            "TechSupport": ["No", "Yes", "No internet service", "No"] * 5,
            "StreamingTV": ["No", "Yes", "No internet service", "No"] * 5,
            "StreamingMovies": ["No", "Yes", "No internet service", "No"] * 5,
            "Contract": [
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
            ]
            * 5,
            "PaperlessBilling": ["Yes", "No"] * 10,
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            * 5,
            "MonthlyCharges": [29.85 + i * 3.5 for i in range(20)],
            "TotalCharges": [f"{(29.85 + i * 3.5) * max(i, 1):.2f}" for i in range(20)],
            "Churn": ["Yes", "No"] * 10,
        }
    )


def test_train_model_calls_dump() -> None:
    """Vérifie que train_model entraîne et appelle joblib.dump."""
    df = _sample_dataset()

    with (
        patch("src.train.load_data", return_value=df),
        patch("src.train.joblib.dump") as mock_dump,
    ):
        train_model()
        mock_dump.assert_called_once()


def test_saved_model_can_be_reloaded_and_predict(tmp_path: Path) -> None:
    """Vérifie qu'un pipeline sauvegardé sur disque est rechargeable et prédictif."""
    X = pd.DataFrame(
        {
            "tenure": [2, 24, 6, 36, 1, 18],
            "MonthlyCharges": [85.0, 45.0, 75.0, 35.0, 90.0, 50.0],
            "Contract": [
                "Month-to-month",
                "Two year",
                "Month-to-month",
                "Two year",
                "Month-to-month",
                "One year",
            ],
        }
    )
    y = np.array([1, 0, 1, 0, 1, 0])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["tenure", "MonthlyCharges"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Contract"]),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=500)),
        ]
    )
    pipeline.fit(X, y)

    saved_path = tmp_path / "persisted_pipeline.joblib"
    joblib.dump(pipeline, saved_path)

    reloaded_model = joblib.load(saved_path)
    sample = X.iloc[[0]]
    preds = reloaded_model.predict(sample)
    probs = reloaded_model.predict_proba(sample)

    assert len(preds) == 1
    assert preds[0] in (0, 1)
    assert probs.shape == (1, 2)
    assert np.isclose(probs.sum(), 1.0)
