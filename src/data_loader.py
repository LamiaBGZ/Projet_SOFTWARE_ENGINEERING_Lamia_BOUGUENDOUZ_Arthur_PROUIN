import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_data() -> pd.DataFrame:
    """Charge le dataset des clients télécoms."""
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "Telco-Customer-Churn.csv"

    logger.info("Chargement du dataset depuis %s", csv_path)
    try:
        data = pd.read_csv(csv_path)
    except Exception:
        logger.exception("Échec du chargement du dataset depuis %s", csv_path)
        raise

    logger.info(
        "Dataset chargé avec succès : %d lignes et %d colonnes",
        data.shape[0],
        data.shape[1],
    )
    return data


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    df = load_data()

    print("Dimensions du dataset :", df.shape)
    print("\nLes 5 premières lignes :")
    print(df.head())
