from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import src.api as api_module
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def _valid_payload() -> dict[str, Any]:
    """Retourne un exemple valide de caractéristiques client."""
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.85,
        "TotalCharges": 958.20,
    }


def test_health_check() -> None:
    """Vérifie que l'endpoint /health retourne 200 et status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que /predict rejette une requête sans X-API-Key."""
    monkeypatch.setenv("API_KEY", "test-secret-key")
    response = client.post("/predict", json=_valid_payload())
    assert response.status_code == 401
    assert response.json() == {"detail": "Clé API absente ou invalide."}


def test_predict_with_invalid_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que /predict rejette une clé API invalide."""
    monkeypatch.setenv("API_KEY", "test-secret-key")
    response = client.post(
        "/predict",
        json=_valid_payload(),
        headers={"X-API-Key": "wrong-key"},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "Clé API absente ou invalide."}


def test_predict_when_server_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vérifie que /predict retourne 503 si API_KEY n'est pas configurée."""
    monkeypatch.delenv("API_KEY", raising=False)
    response = client.post(
        "/predict",
        json=_valid_payload(),
        headers={"X-API-Key": "any-key"},
    )
    assert response.status_code == 503


def test_predict_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vérifie qu'une valeur non autorisée (ex: 'string') retourne 422."""
    monkeypatch.setenv("API_KEY", "test-secret-key")
    invalid_payload = _valid_payload()
    invalid_payload["Contract"] = "string"

    response = client.post(
        "/predict",
        json=invalid_payload,
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 422


def test_predict_when_model_file_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Vérifie que /predict retourne 503 si le fichier modèle est absent."""
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setattr(api_module, "MODEL_PATH", tmp_path / "missing.joblib")

    response = client.post(
        "/predict",
        json=_valid_payload(),
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Le modèle entraîné est introuvable."}


def test_predict_with_valid_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Vérifie une prédiction nominale avec une clé API valide."""
    monkeypatch.setenv("API_KEY", "test-secret-key")
    model_file = tmp_path / "churn_model.joblib"
    model_file.write_bytes(b"dummy-model")
    monkeypatch.setattr(api_module, "MODEL_PATH", model_file)

    class DummyModel:
        def predict(self, df: pd.DataFrame) -> np.ndarray:
            assert len(df) == 1
            return np.array([1])

        def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
            assert len(df) == 1
            return np.array([[0.18, 0.82]])

    with patch("src.api.joblib.load", return_value=DummyModel()):
        response = client.post(
            "/predict",
            json=_valid_payload(),
            headers={"X-API-Key": "test-secret-key"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["churn_prediction"] == 1
    assert body["churn_probability"] == pytest.approx(0.82, abs=1e-4)
    assert "message" in body
