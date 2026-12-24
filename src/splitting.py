"""Découpage commun du livrable 2 par journées entières, sans tirage aléatoire."""
import numpy as np
import pandas as pd

from src.config import CV_FOLDS, TARGET, TEST_START, VALIDATION_START


def _dates(X: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(X["flight_date"], errors="raise").dt.normalize()
    if dates.isna().any():
        raise ValueError("Date de vol manquante.")
    return dates


def chronological_split(df: pd.DataFrame):
    """Renvoie X_dev, X_test, y_dev, y_test en préservant les index des vols."""
    dev = _dates(df) < pd.Timestamp(TEST_START)
    if not dev.any() or dev.all():
        raise ValueError(f"Il faut des vols avant et à partir du {TEST_START}.")
    X, y = df.drop(columns=TARGET), df[TARGET].astype(int)
    return X.loc[dev], X.loc[~dev], y.loc[dev], y.loc[~dev]


def temporal_cv(X_dev: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Plis croissants pour cv=... ou .iloc, même si les vols sont désordonnés.

    Les positions renvoyées désignent les lignes de X_dev dans son ordre actuel.
    Chaque pli apprend sur tout le passé et valide sur le mois suivant.
    """
    dates = _dates(X_dev)
    if (dates >= pd.Timestamp(TEST_START)).any():
        raise ValueError("Le jeu de développement contient des vols du test final.")
    bounds = pd.date_range(VALIDATION_START, TEST_START, freq="MS")
    if len(bounds) != CV_FOLDS + 1:
        raise ValueError("Le calendrier de validation et CV_FOLDS sont incompatibles.")
    folds = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        train = np.flatnonzero(dates < start)
        valid = np.flatnonzero((dates >= start) & (dates < end))
        if not len(train) or not len(valid):
            raise ValueError(f"Pli {start:%Y-%m} incomplet, historique ou validation vide.")
        folds.append((train, valid))
    return folds
