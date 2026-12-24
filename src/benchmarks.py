"""Référence horaire et comparaison des classements à nombre d'alertes égal."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from src.features import hour_from_hhmm


class DepartureHourBaseline(ClassifierMixin, BaseEstimator):
    """Risque empirique par heure locale de départ prévue, appris sur le passé."""

    def fit(self, X, y):
        check_consistent_length(X, y)
        target = np.asarray(y)
        if not np.array_equal(np.unique(target), [0, 1]):
            raise ValueError("L'historique doit contenir les classes 0 et 1.")
        self.classes_ = np.array([0, 1])
        hours = hour_from_hhmm(X["sched_dep_hhmm"]).to_numpy()
        self.rates_ = pd.Series(target).groupby(hours).mean()
        self.fallback_ = target.mean()
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "rates_")
        hours = hour_from_hhmm(X["sched_dep_hhmm"])
        risk = hours.map(self.rates_).fillna(self.fallback_).to_numpy()
        return np.column_stack((1 - risk, risk))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def expected_hits(y_true, scores, n_alerts: int) -> float:
    """Retards détectés en moyenne si les ex æquo au seuil sont tirés au sort."""
    y, scores = np.asarray(y_true), np.asarray(scores)
    check_consistent_length(y, scores)
    if not 0 <= n_alerts <= len(y):
        raise ValueError("Nombre d'alertes hors limites.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores manquants ou infinis.")
    if n_alerts == 0:
        return 0.0

    cutoff = np.partition(scores, -n_alerts)[-n_alerts]
    above = scores > cutoff
    remaining = n_alerts - above.sum()
    return float(y[above].sum() + remaining * y[scores == cutoff].mean())
