"""Le classement horaire dépend uniquement de l'historique et de l'heure prévue."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.benchmarks import DepartureHourBaseline, expected_hits


def test_hour_rates_use_local_planned_hour_and_training_only():
    train = pd.DataFrame({"sched_dep_hhmm": [25, 45, 715, 1830]}, index=[9, 7, 3, 1])
    valid = pd.DataFrame({"sched_dep_hhmm": [5, 755, 1800, 1340], "dep_delay_min": [99] * 4})
    model = clone(DepartureHourBaseline())
    with pytest.raises(NotFittedError):
        model.predict_proba(valid)
    model.fit(train, [0, 1, 1, 0])
    # Deux départs avant 1 h, un par heure connue et un à une heure inédite.
    proba = model.predict_proba(valid)
    np.testing.assert_allclose(proba[:, 1], [0.5, 1, 0, 0.5])
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert model.predict(valid).tolist() == [1, 1, 0, 1]
    assert model.rates_.index.tolist() == [0, 7, 18]


def test_equal_alerts_averages_only_boundary_ties():
    y = np.array([1, 0, 1, 0, 1])
    scores = np.array([0.9, 0.4, 0.4, 0.4, 0.1])
    # Après la première alerte, deux places pour trois vols dont un en retard.
    for order in [np.arange(5), np.array([1, 4, 0, 3, 2])]:
        assert expected_hits(y[order], scores[order], 3) == pytest.approx(1 + 2 / 3)
    assert expected_hits(y, scores, 0) == 0
    assert expected_hits(y, scores, 1) == 1
    assert expected_hits(y, scores, 5) == 3
    assert expected_hits(y, np.zeros(5), 2) == pytest.approx(1.2)
    with pytest.raises(ValueError):
        expected_hits(y, scores, 6)
