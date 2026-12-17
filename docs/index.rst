Customer Churn Prediction Documentation
=======================================

Documentation technique du projet de prédiction du départ des clients télécoms (*Telco Customer Churn*).

.. toctree::
   :maxdepth: 2
   :caption: Sommaire:

   modules

Architecture du projet
----------------------

* **Chargement des données** (`src.data_loader`) : lecture du dataset brut.
* **Prétraitement** (`src.preprocessing`) : nettoyage des types, traitement des valeurs manquantes et encodage de la cible.
* **Entraînement** (`src.train`) : construction du pipeline scikit-learn, entraînement, évaluation et sauvegarde du modèle.
* **Prédiction & API** (`src.predict`, `src.api`) : inférence locale et exposition via FastAPI avec validation Pydantic et authentification par clé API.