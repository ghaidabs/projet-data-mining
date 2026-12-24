"""Entrée unique du livrable 2 et préparation réutilisable à chaque pli."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import REPORTS_DIR, TARGET
from src.features import WEATHER_COLUMNS, build_preprocessing_pipeline, load_model_dataset

SELECTION_FILE = REPORTS_DIR / "tables" / "modeles" / "selection_2025.csv"


def load_l2_dataset() -> pd.DataFrame:
    """Lit toujours l'échantillon versionné, même après exécution du notebook 04."""
    df = load_model_dataset(prefer_cleaned=False)
    if df.isna().any().any() or not df[TARGET].isin([0, 1]).all():
        raise ValueError("L'échantillon doit être complet et la cible binaire.")
    return df


class OutlierClipper(TransformerMixin, BaseEstimator):
    """Apprend les bornes de M4 sur les seuls vols transmis à fit."""

    def fit(self, X, y=None):
        self.bounds_ = {}
        for name in ("distance_mi", "sched_elapsed_min"):
            q1, q3 = X[name].quantile([0.25, 0.75])
            margin = 1.5 * (q3 - q1)
            self.bounds_[name] = (q1 - margin, q3 + margin)
        for name in WEATHER_COLUMNS:
            self.bounds_[name] = tuple(X[name].quantile([0.01, 0.99]))
        return self

    def transform(self, X):
        check_is_fitted(self, "bounds_")
        out = X.copy()
        for name, (low, high) in self.bounds_.items():
            # Les bornes peuvent être décimales même pour une distance entière.
            out[name] = X[name].astype(float).clip(low, high)
        return out


def selected_groups() -> dict[str, list[str]]:
    """La table versionnée fige la sélection de 2025, commune à tous les plis."""
    scores = pd.read_csv(SELECTION_FILE)
    kept = scores.loc[scores["decision"] == "retenue"]
    return {
        family: kept.loc[kept["famille"] == family, "variable"].tolist()
        for family in ("binary", "numeric", "onehot", "frequency")
    }


def build_l2_pipeline(classifier) -> Pipeline:
    """Construit un pipeline neuf à ajuster sur les entrées brutes d'un pli."""
    return Pipeline([
        ("clip", OutlierClipper()),
        ("prep", build_preprocessing_pipeline(**selected_groups())),
        ("clf", classifier),
    ])
