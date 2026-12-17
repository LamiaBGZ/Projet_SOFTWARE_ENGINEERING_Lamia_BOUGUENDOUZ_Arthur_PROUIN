import logging
from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import load_data
from src.preprocessing import clean_data

logger = logging.getLogger(__name__)


def predict_churn(customer: pd.DataFrame) -> int:
    """Prédit si un client risque de quitter l'opérateur."""
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "churn_model.joblib"

    logger.info("Chargement du modèle depuis %s", model_path)
    try:
        model = joblib.load(model_path)
        prediction = model.predict(customer)
        result = int(prediction[0])
    except Exception:
        logger.exception("Erreur lors de la prédiction de churn")
        raise

    logger.info("Prédiction locale effectuée : classe %d", result)
    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    # Utiliser un client du dataset pour tester la prédiction
    data = clean_data(load_data())

    customer = data.drop(columns=["Churn"]).iloc[[0]]

    result = predict_churn(customer)

    if result == 1:
        print("Prédiction : le client risque de partir.")
    else:
        print("Prédiction : le client devrait rester.")
