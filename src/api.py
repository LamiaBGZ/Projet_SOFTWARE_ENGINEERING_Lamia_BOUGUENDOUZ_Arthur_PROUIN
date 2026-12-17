import logging
import os
import secrets
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

# Chemins du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
ENV_PATH = PROJECT_ROOT / ".env"

# Charger les variables d'environnement
load_dotenv(ENV_PATH)

# Créer l'application FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API de prédiction du départ des clients télécoms",
    version="1.0.0",
)

# Configurer l'authentification par clé API
api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


def verify_api_key(
    api_key: str | None = Security(api_key_header),
) -> str:
    """Vérifie la clé API envoyée dans la requête."""
    expected_key = os.getenv("API_KEY")

    if not expected_key:
        logger.error("Configuration manquante : API_KEY serveur absente")
        raise HTTPException(
            status_code=503,
            detail="La clé API du serveur n'est pas configurée.",
        )

    if api_key is None or not secrets.compare_digest(api_key, expected_key):
        logger.warning("Requête rejetée : clé API absente ou invalide")
        raise HTTPException(
            status_code=401,
            detail="Clé API absente ou invalide.",
        )

    return api_key


class CustomerData(BaseModel):
    """Données d'un client nécessaires à la prédiction."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"] = Field(..., description="Genre du client")
    SeniorCitizen: Literal[0, 1] = Field(
        ..., description="Client senior (0 = non, 1 = oui)"
    )
    Partner: Literal["Yes", "No"] = Field(..., description="Client en couple")
    Dependents: Literal["Yes", "No"] = Field(..., description="Personnes à charge")
    tenure: int = Field(..., ge=0, description="Ancienneté du client en mois")
    PhoneService: Literal["Yes", "No"] = Field(
        ..., description="Service téléphonique actif"
    )
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(
        ..., description="Lignes téléphoniques multiples"
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Type d'accès Internet"
    )
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Option sécurité en ligne"
    )
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Option sauvegarde en ligne"
    )
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Option protection des équipements"
    )
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Option support technique"
    )
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Option streaming TV"
    )
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Option streaming films"
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="Type de contrat"
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(
        ..., description="Facturation électronique"
    )
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="Moyen de paiement")
    MonthlyCharges: float = Field(..., ge=0.0, description="Montant mensuel facturé")
    TotalCharges: float = Field(..., ge=0.0, description="Montant total facturé")


@app.get("/health")
def health_check() -> dict[str, str]:
    """Vérifie que l'API est disponible."""
    logger.info("Vérification de santé /health")
    return {"status": "ok"}


@app.post("/predict")
def predict_churn(
    customer: CustomerData,
    api_key: str = Security(verify_api_key),
) -> dict[str, Any]:
    """Prédit le départ d'un client avec le modèle entraîné."""
    del api_key

    # Vérifier que le modèle existe
    if not MODEL_PATH.is_file():
        logger.error("Modèle introuvable à l'emplacement %s", MODEL_PATH)
        raise HTTPException(
            status_code=503,
            detail="Le modèle entraîné est introuvable.",
        )

    try:
        # Charger le modèle et effectuer la prédiction
        model = joblib.load(MODEL_PATH)
        customer_df = pd.DataFrame([customer.model_dump()])
        prediction = int(model.predict(customer_df)[0])
        probability = float(model.predict_proba(customer_df)[0][1])
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Erreur lors de l'exécution de la prédiction")
        raise HTTPException(
            status_code=503,
            detail="Erreur lors de l'exécution de la prédiction.",
        ) from exc

    rounded_prob = round(probability, 4)
    logger.info(
        "Prédiction /predict réussie : churn_prediction=%d, churn_probability=%.4f",
        prediction,
        rounded_prob,
    )

    return {
        "churn_prediction": prediction,
        "churn_probability": rounded_prob,
        "message": (
            "Le client risque de partir."
            if prediction == 1
            else "Le client devrait rester."
        ),
    }
