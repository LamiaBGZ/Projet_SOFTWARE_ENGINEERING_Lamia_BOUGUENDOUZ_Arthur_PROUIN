import sys
from pathlib import Path

# Ajouter la racine du projet pour que Sphinx puisse importer le package `src`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

project = "Customer Churn Prediction"
copyright = "2026, Arthur Prouin, Lamia Bouguendouz"
author = "Arthur Prouin, Lamia Bouguendouz"
release = "1.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

try:
    import sphinx_rtd_theme  # noqa: F401

    html_theme = "sphinx_rtd_theme"
except ImportError:
    html_theme = "alabaster"

# Éviter d'échouer si certains modules lourds ne sont pas importables au build doc
autodoc_mock_imports = ["joblib", "pandas", "numpy", "sklearn", "fastapi", "dotenv"]