"""Vérifications du calendrier, des entrées et du pipeline commun du livrable 2."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError

from src import features
from src.config import TARGET
from src.feature_selection import initial_history, score_candidates, select_features
from src.preprocessing import (
    OutlierClipper, build_l2_pipeline, load_l2_dataset, selected_groups,
)
from src.splitting import chronological_split, temporal_cv


@pytest.fixture(scope="module")
def data():
    return load_l2_dataset()


def test_loader_ignores_local_cleaned_file(monkeypatch, tmp_path, data):
    # Un fichier invalide déclencherait une erreur si le chargeur tentait de le lire.
    (tmp_path / "flights_cleaned_m4.parquet").write_bytes(b"invalid")
    monkeypatch.setattr(features, "PROCESSED_DIR", tmp_path)
    df = load_l2_dataset()
    assert df.columns.tolist() == features.RAW_INPUT_COLUMNS + [TARGET]
    assert df.equals(data)


def test_periods_on_shared_sample(data):
    dev, test, y, y_test = chronological_split(data)
    assert (len(dev), len(test)) == (337_277, 62_723)
    assert dev.index.equals(y.index) and test.index.equals(y_test.index)
    assert dev.index.intersection(test.index).empty
    assert dev.flight_date.max() < pd.Timestamp("2026-06-01") == test.flight_date.min()
    assert TARGET not in dev and TARGET not in test
    folds = temporal_cv(dev)
    assert [len(v) for _, v in folds] == [18_009, 17_492, 20_621, 20_585, 21_042]
    seen = np.concatenate([v for _, v in folds])
    assert np.array_equal(np.sort(seen), np.flatnonzero(dev.flight_date.dt.year == 2026))
    for month, (train, valid) in enumerate(folds, start=1):
        assert dev.flight_date.iloc[train].max() < dev.flight_date.iloc[valid].min()
        assert dev.flight_date.iloc[valid].dt.month.eq(month).all()
        if month > 1:
            previous = np.concatenate(folds[month - 2])
            assert np.array_equal(np.sort(previous), train)


def test_folds_use_positions_and_whole_days():
    X = pd.DataFrame({"flight_date": ["2026-05-01", "2026-01-01", "2025-12-31",
                                      "2026-02-10", "2026-04-01", "2026-03-01", "2026-01-01"]},
                     index=[90, 2, 17, 44, 55, 30, 1])
    train, valid = temporal_cv(X)[0]
    assert train.tolist() == [2] and valid.tolist() == [1, 6]
    with pytest.raises(ValueError, match="incomplet"):
        temporal_cv(X.drop(index=30))
    with pytest.raises(ValueError, match="manquante"):
        temporal_cv(X.assign(flight_date=pd.NaT))


def test_holdout_rejected_and_selection_limited_to_2025(data):
    with pytest.raises(ValueError, match="test final"):
        temporal_cv(data)
    history = initial_history(data)
    assert len(history) == 239_528 and history.flight_date.dt.year.eq(2025).all()
    with pytest.raises(ValueError, match="vols avant"):
        chronological_split(history)


def test_shared_scoring_uses_the_supplied_training_rows(data):
    train = initial_history(data).sample(600, random_state=42)
    variables = features.FeatureCreator().transform(train.drop(columns=TARGET))
    scores, noise, correlations = score_candidates(variables, train[TARGET], sample_size=500)
    assert len(scores) == 38
    assert scores.index.equals(correlations.index)
    assert noise["importance_arbres"] >= 0
    with pytest.raises(ValueError, match="index"):
        score_candidates(variables, train[TARGET].iloc[::-1], sample_size=500)


def test_shared_selection_thresholds_and_redundancy():
    # La durée précède la distance dans la table, mais son rang est moins bon.
    names = ["duration", "distance", "wind", "weak"]
    scores = pd.DataFrame({
        "rang_moyen": [3, 1, 2, 4],
        "info_mutuelle": [0.01, 0.02, 0.0, 0.001],
        "importance_arbres": [0.1, 0.0, 0.03, 0.02],
    }, index=names)
    corr = pd.DataFrame(np.eye(4), index=names, columns=names)
    corr.loc["duration", "distance"] = corr.loc["distance", "duration"] = -0.98
    corr.loc["wind", "distance"] = corr.loc["distance", "wind"] = 0.90

    result = select_features(scores, corr, noise_importance=0.02)
    assert result["decision"].to_dict() == {
        "distance": "retenue", "wind": "retenue",
        "duration": "redondante avec distance", "weak": "signal faible",
    }
    detailed = select_features(scores, corr, noise_importance=0.02, detailed=True)
    assert detailed.loc["weak", "decision"].endswith("MI <= 0,001")
    assert detailed.loc["duration", "decision"] == "redondante avec distance (|r| = 0.98)"
    assert detailed["decision"].eq("retenue").equals(result["decision"].eq("retenue"))


def test_clipping_uses_only_fit_and_preserves_input(data):
    X = data[features.RAW_INPUT_COLUMNS].iloc[:100].copy()
    X["distance_mi"] = np.arange(100)
    X["dep_precipitation_sum"] = np.arange(100, dtype=float)
    new = X.iloc[:2].copy()
    new["distance_mi"] = [-1000, 1000]
    new["dep_precipitation_sum"] = [-1000, 1000]
    before = new.copy()
    clip = OutlierClipper()
    with pytest.raises(NotFittedError):
        clip.transform(new)
    clip.fit(X)
    bounds = clip.bounds_.copy()
    output = clip.transform(new)
    assert len(bounds) == 18 and bounds == clip.bounds_
    np.testing.assert_allclose(output.distance_mi, [-49.5, 148.5])
    np.testing.assert_allclose(output.dep_precipitation_sum, [0.99, 98.01])
    pd.testing.assert_frame_equal(new, before)


def test_pipeline_clones_unknown_categories_and_weather(data):
    groups = selected_groups()
    selected = sum(groups.values(), [])
    assert len(set(selected)) == len(selected) == 24
    assert {"dep_precipitation_sum", "arr_precipitation_sum", "any_bad_weather"} <= set(selected)
    assert not {TARGET, "arr_delay_min", "dep_delay_min", "origin_cluster"} & set(selected)
    X = data[features.RAW_INPUT_COLUMNS].iloc[:500].copy()
    new = X.iloc[:2].assign(origin="ZZZ", airline="XX", dest="YYY")
    original = build_l2_pipeline(DummyClassifier(strategy="constant", constant=0))
    model = clone(original).fit(X, data[TARGET].iloc[:500])
    assert not hasattr(original["clip"], "bounds_")
    assert np.isfinite(model[:-1].transform(new)).all()
    assert model.predict(new).tolist() == [0, 0]
