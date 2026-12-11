"""Constantes partagées par toute l'équipe (chemins, graine aléatoire, cible).

Importer depuis un notebook :
    import sys; sys.path.append("..")
    from src.config import *
"""
from pathlib import Path

# --- Reproductibilité ---
RANDOM_STATE = 42
TEST_SIZE = 0.20  # découpage stratifié 80/20 (protocole commun, livrable 2)
CV_FOLDS = 5      # validation croisée stratifiée à 5 plis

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
