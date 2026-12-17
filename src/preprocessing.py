import logging

import pandas as pd

from src.data_loader import load_data

logger = logging.getLogger(__name__)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les données des clients télécoms."""
    initial_rows = len(df)
    logger.info("Début du nettoyage des données (%d lignes)", initial_rows)

    try:
        cleaned = df.copy()

        # Convertir TotalCharges en nombres
        cleaned["TotalCharges"] = pd.to_numeric(
            cleaned["TotalCharges"], errors="coerce"
        )

        # Supprimer les lignes avec TotalCharges manquant
        cleaned = cleaned.dropna(subset=["TotalCharges"])

        # Supprimer l'identifiant du client
        cleaned = cleaned.drop(columns=["customerID"])

        # Convertir la cible Churn en 0 et 1
        cleaned["Churn"] = cleaned["Churn"].map({"No": 0, "Yes": 1})
    except Exception:
        logger.exception("Erreur lors du nettoyage des données")
        raise

    removed_rows = initial_rows - len(cleaned)
    logger.info(
        "Nettoyage terminé : %d lignes conservées, %d supprimées",
        len(cleaned),
        removed_rows,
    )
    return cleaned


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    data = load_data()
    cleaned_data = clean_data(data)

    print("Avant nettoyage :", data.shape)
    print("Après nettoyage :", cleaned_data.shape)
    print("\nValeurs manquantes :", cleaned_data.isnull().sum().sum())
    print("\nRépartition de Churn :")
    print(cleaned_data["Churn"].value_counts())
