# Customer Churn Prediction — Software Engineering for Data

## 1. Présentation du projet

Ce projet est réalisé dans le cadre du module **Software Engineering for Data (M2)**.

L'objectif est de développer une application Python de Machine Learning permettant de prédire le risque de départ (*churn*) des clients d'un opérateur télécom, tout en appliquant les bonnes pratiques du génie logiciel : architecture modulaire, API REST sécurisée, logging structuré, tests automatisés, qualité de code, packaging, documentation technique et intégration continue.

**État actuel :** projet fonctionnel, testé, documenté, packagé avec **Poetry** et validé automatiquement par **GitHub Actions (CI)**.

---

## 2. Dataset

Le projet utilise le dataset **Telco Customer Churn**, diffusé par IBM.

Il contient initialement :
- **7 043 clients**
- **21 colonnes**
- Une variable cible : `Churn` (`Yes` ou `No`)

Les données comprennent notamment l'ancienneté du client (`tenure`), son type de contrat, les services souscrits et les montants facturés.

Après nettoyage, **7 032 observations** sont conservées.

---

## 3. Méthodologie Machine Learning

Les étapes implémentées sont :

1. Chargement des données CSV avec Pandas (`src/data_loader.py`).
2. Conversion de `TotalCharges` en valeurs numériques (`src/preprocessing.py`).
3. Suppression des observations présentant des valeurs manquantes dans `TotalCharges`.
4. Suppression de l'identifiant `customerID`.
5. Encodage de la variable cible : `No = 0`, `Yes = 1`.
6. Préparation des variables numériques et catégorielles avec `StandardScaler` et `OneHotEncoder`.
7. Séparation des données en 80 % pour l'entraînement et 20 % pour le test (`stratify=y`).
8. Entraînement d'un modèle de régression logistique (`src/train.py`).
9. Évaluation et sauvegarde du pipeline entraîné avec Joblib (`models/churn_model.joblib`).

### Résultats préliminaires

| Indicateur | Résultat |
|---|---|
| Observations après nettoyage | 7 032 |
| Observations d'entraînement | 5 625 |
| Observations de test | 1 407 |
| Modèle | Régression logistique |
| Accuracy sur le jeu de test | **80,38 %** |

---

## 4. API REST avec FastAPI

Une API REST a été développée avec **FastAPI** (`src/api.py`).

| Méthode | Endpoint | Fonction |
|---|---|---|
| `GET` | `/health` | Vérifier que l'API est disponible |
| `POST` | `/predict` | Prédire le risque de départ d'un client |

L'endpoint `/predict` reçoit les caractéristiques d'un client au format JSON et renvoie :
- `churn_prediction` (`0` ou `1`) ;
- `churn_probability` (probabilité estimée arrondie à 4 décimales) ;
- `message` (interprétation métier).

### Sécurité et validation

- **Validation stricte avec Pydantic** (`CustomerData`) : types `Literal`, bornes numériques (`ge=0`) et `extra="forbid"`.
- **Authentification par clé API** via l'en-tête HTTP `X-API-Key` (comparaison en temps constant avec `secrets.compare_digest`).
- **Configuration sécurisée** via `.env` (exclu de Git).
- **Gestion propre des erreurs** : `401 Unauthorized`, `422 Unprocessable Entity`, `503 Service Unavailable`.
- **Logging structuré** : traçage des appels et des erreurs sans jamais journaliser de clés API ni de secrets.

### Lancer l'API en local

```powershell
# Définir une clé API de test (ou utiliser celle du fichier .env)
$env:API_KEY = "ma-cle-test-locale"

# Démarrer le serveur FastAPI
python -m uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

La documentation interactive Swagger UI est disponible sur : `http://127.0.0.1:8000/docs`.

---

## 5. Logging structuré

Le module standard **`logging`** est intégré dans l'ensemble des 5 modules de `src/` (`api.py`, `data_loader.py`, `preprocessing.py`, `predict.py`, `train.py`) :

- `INFO` : chargement du dataset, étapes de nettoyage, entraînement, sauvegarde du modèle, requêtes `/health` et prédictions `/predict`.
- `WARNING` : tentatives d'accès avec clé API absente ou invalide.
- `ERROR` : clé API serveur manquante, modèle introuvable ou exceptions d'exécution (avec stacktrace).

---

## 6. Installation et packaging avec Poetry

Les dépendances et la configuration qualité sont centralisées dans **`pyproject.toml`** (format PEP 621 / Poetry 2.x) et verrouillées dans **`poetry.lock`**.

```powershell
# Vérifier le fichier pyproject.toml et le lockfile
poetry check

# Installer les dépendances (production + développement)
poetry install --with dev --no-interaction
```

---

## 7. Qualité de code (Ruff & Black)

Le dépôt utilise **Ruff** (linting + formatage) et **Black** (configuration dans `pyproject.toml`) :

```powershell
# Vérifier le lint et le formatage
poetry run ruff check src tests
poetry run ruff format --check src tests

# Appliquer automatiquement les corrections / le formatage
poetry run ruff check --fix src tests
poetry run ruff format src tests
```

---

## 8. Tests automatisés et couverture

Les tests automatisés sont développés avec **Pytest** et la couverture est mesurée avec **pytest-cov**.

### Fonctionnalités testées

- **API (`test_api.py`) :** `/health`, rejet `401` sans clé, validation Pydantic `422` et prédiction `200` avec clé valide.
- **Chargement (`test_data_loader.py`) :** type de retour, colonnes attendues et dimensions du dataset.
- **Prétraitement (`test_preprocessing.py`) :** suppression de `customerID`, conversion numérique, encodage de `Churn` et gestion des valeurs manquantes.
- **Entraînement (`test_train.py`) :** exécution du pipeline et sauvegarde du modèle (avec mock).
- **Prédiction (`test_predict.py`) :** type de retour et prédiction binaire.

### Exécution des tests

```powershell
poetry run pytest tests/ --cov=src --cov-report=term-missing
```

### Couverture mesurée

| Module | Couverture |
|---|---:|
| `api.py` | 96 % |
| `data_loader.py` | 67 % |
| `predict.py` | 67 % |
| `preprocessing.py` | 59 % |
| `train.py` | 97 % |
| **Couverture globale** | **85 %** |

**Objectif du projet : couverture ≥ 75 % — atteint (85 %).**

---

## 9. Documentation technique (Sphinx)

La documentation du projet est configurée avec **Sphinx** dans le dossier `docs/` (`conf.py`, `index.rst`, `modules.rst`), avec inspection automatique des docstrings de `src/` via `autodoc` et `napoleon`.

### Générer la documentation HTML

```powershell
poetry run sphinx-build -W -b html docs docs/_build/html
```

Les pages générées se trouvent dans `docs/_build/html/` (dossier ignoré par Git).

---

## 10. Intégration Continue (GitHub Actions)

Un pipeline CI est configuré dans **`.github/workflows/ci.yml`** et s'exécute automatiquement à chaque `push` et `pull_request` sur `main` (`ubuntu-latest`) :

1. Checkout du dépôt et installation de Python `3.12`.
2. Installation de **Poetry** (`2.5.2`) et des dépendances (`poetry install --with dev`).
3. Vérification du code avec **Ruff** (`check` et `format --check`).
4. Exécution complète de la suite **Pytest**.
5. Compilation de la documentation **Sphinx** (`-W` pour bloquer tout avertissement).

---

## 11. Structure du projet

```text
Projet_SOFTWARE_ENGINEERING_Lamia_BOUGUENDOUZ_Arthur_PROUIN/
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   └── Telco-Customer-Churn.csv
├── docs/
│   ├── conf.py
│   ├── index.rst
│   └── modules.rst
├── models/
│   └── churn_model.joblib
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── data_loader.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
├── tests/
│   ├── test_api.py
│   ├── test_data_loader.py
│   ├── test_predict.py
│   ├── test_preprocessing.py
│   └── test_train.py
├── .env                  # Non versionné (.gitignore)
├── .gitignore
├── poetry.lock
├── pyproject.toml
└── README.md
```

---

## 12. État d'avancement

| Fonctionnalité | Statut |
|---|---|
| Sélection et chargement du dataset | Terminé |
| Nettoyage des données | Terminé |
| Entraînement et évaluation initiale du modèle | Terminé |
| Sauvegarde du modèle et prédiction locale | Terminé |
| API FastAPI `/health` et `/predict` | Terminé |
| Validation Pydantic & authentification `X-API-Key` | Terminé |
| Logging structuré dans `src/` | Terminé |
| Tests automatisés (Pytest) | Terminé |
| Couverture de code ≥ 75 % | **Atteint : 85 %** |
| Qualité du code (Ruff & Black) | Terminé |
| Packaging avec Poetry (`pyproject.toml` & `poetry.lock`) | Terminé |
| Documentation technique (Sphinx) | Terminé |
| CI GitHub Actions (lint, tests, doc) | Terminé |

---

## 13. Auteurs

- **Arthur Prouin**
- **Lamia Bouguendouz**

**M2 — Software Engineering for Data**