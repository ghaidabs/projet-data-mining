"""Constantes partagées par toute l'équipe (chemins, graine aléatoire, cible).

Importer depuis un notebook :
    import sys; sys.path.append("..")
    from src.config import *
"""
from pathlib import Path

# --- Reproductibilité ---
RANDOM_STATE = 42
TEST_SIZE = 0.20  # découpage exploratoire du livrable 1 uniquement
CV_FOLDS = 5      # cinq mois successifs en validation (livrable 2)
VALIDATION_START = "2026-01-01"
TEST_START = "2026-06-01"

# --- Variable cible ---
TARGET = "class"            # 1 = retard à l'arrivée >= 15 min, 0 sinon
DELAY_THRESHOLD_MIN = 15    # règle officielle BTS/FAA : en retard si retard >= 15 min

# --- Chemins ---
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"            # fichiers Kaggle bruts (non versionnés)
PROCESSED_DIR = DATA_DIR / "processed"  # fichiers intermédiaires (non versionnés)
SAMPLE_DIR = DATA_DIR / "sample"      # échantillon partagé avec l'équipe
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
