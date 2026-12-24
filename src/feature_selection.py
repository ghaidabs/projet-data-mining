"""Sélection commune aux deux livrables.

Le notebook 05 fournit ses données d'apprentissage à score_candidates.
La commande python -m src.feature_selection recalcule la sélection sur 2025.
Pour entraîner un modèle, utiliser build_l2_pipeline dans src.preprocessing.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src.config import RANDOM_STATE, TARGET, VALIDATION_START
from src.features import FeatureCreator
from src.preprocessing import SELECTION_FILE, OutlierClipper, load_l2_dataset

MI_THRESHOLD = 0.001
CORRELATION_THRESHOLD = 0.90

CANDIDATES = {
    "binary": [
        "is_weekend", "is_holiday", "is_day_before_holiday", "is_day_after_holiday",
        "is_holiday_period", "is_peak_hour", "dep_is_rain", "arr_is_rain",
        "dep_is_snow", "arr_is_snow", "dep_is_strong_wind", "arr_is_strong_wind",
        "dep_is_extreme_temp", "arr_is_extreme_temp", "any_bad_weather",
    ],
    "numeric": [
        "month", "sched_dep_hour", "sched_arr_hour", "sched_elapsed_min", "distance_mi",
        "dep_temperature_2m_mean", "dep_precipitation_sum", "dep_snowfall_sum",
        "dep_wind_speed_10m_max", "dep_pressure_msl_mean", "arr_temperature_2m_mean",
        "arr_precipitation_sum", "arr_snowfall_sum", "arr_wind_speed_10m_max",
        "arr_pressure_msl_mean",
    ],
    "onehot": ["airline", "season", "day_of_week", "distance_cat", "dep_time_of_day"],
    "frequency": ["origin", "dest", "route"],
}
FAMILIES = {name: family for family, names in CANDIDATES.items() for name in names}


def score_candidates(features: pd.DataFrame, y: pd.Series, *, sample_size=100_000):
    """Évaluer les variables créées sur le seul ensemble d'apprentissage fourni.

    Renvoie les scores, les mesures de la sonde et les corrélations signées
    de l'échantillon pour la sélection et les graphiques du notebook 05.
    """
    if not features.index.equals(y.index) or not features.index.is_unique:
        raise ValueError("Les variables et la cible doivent avoir les mêmes index uniques.")
    matrix = features[list(FAMILIES)].copy()

    for name in CANDIDATES["frequency"]:
        values = matrix[name].astype(str)
        matrix[name] = values.map(values.value_counts(normalize=True))
    # Ces codes servent uniquement à la sélection. Le modèle utilise le One-Hot.
    for name in CANDIDATES["onehot"]:
        matrix[name] = matrix[name].astype("category").cat.codes
    matrix = matrix.astype(float)
    matrix["_bruit"] = np.random.default_rng(RANDOM_STATE).random(len(matrix))
    sample = matrix.sample(n=sample_size, random_state=RANDOM_STATE)
    y = y.loc[sample.index].astype(int)
    discrete = set(CANDIDATES["binary"] + CANDIDATES["onehot"] + ["month"])
    mi = mutual_info_classif(sample, y, random_state=RANDOM_STATE,
                             discrete_features=[c in discrete for c in sample])
    forest = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=50,
                                    n_jobs=-1, random_state=RANDOM_STATE).fit(sample, y)
    scores = pd.DataFrame({
        "correlation_cible": sample.corrwith(y),
        "info_mutuelle": mi,
        "importance_arbres": forest.feature_importances_,
    }, index=sample.columns)
    scores["rang_moyen"] = scores[["info_mutuelle", "importance_arbres"]].rank(
        ascending=False
    ).mean(axis=1)
    return scores.drop("_bruit"), scores.loc["_bruit"], sample.drop(columns="_bruit").corr()


def select_features(scores, correlations, noise_importance, *, detailed=False):
    """Appliquer les deux règles, du meilleur rang au moins bon.

    Le format détaillé conserve les justifications du tableau du livrable 1.
    """
    scores = scores.sort_values("rang_moyen", kind="stable")
    scores["garde_regle1"] = (scores["info_mutuelle"] > MI_THRESHOLD) | (
        scores["importance_arbres"] > noise_importance
    )
    kept = []
    for name, row in scores.iterrows():
        if not row.garde_regle1:
            reason = "signal faible"
            if detailed:
                threshold = str(MI_THRESHOLD).replace(".", ",")
                reason = f"faible : sous la sonde de bruit et MI <= {threshold}"
        else:
            twin = next(
                (k for k in kept if abs(correlations.loc[name, k]) > CORRELATION_THRESHOLD),
                None,
            )
            if twin:
                reason = f"redondante avec {twin}"
                if detailed:
                    reason += f" (|r| = {abs(correlations.loc[name, twin]):.2f})"
            else:
                kept.append(name)
                reason = "retenue"
        scores.loc[name, "decision"] = reason
    return scores


def initial_history(df):
    """Isoler 2025 avant tout calcul, y compris l'écrêtage et les fréquences."""
    dates = pd.to_datetime(df["flight_date"])
    return df.loc[(dates >= "2025-01-01") & (dates < VALIDATION_START)]


def select_2025_features(df: pd.DataFrame) -> pd.DataFrame:
    """Produire le tableau de référence du livrable 2 dans son format versionné."""
    history = initial_history(df)
    X = OutlierClipper().fit_transform(history.drop(columns=TARGET))
    features = FeatureCreator().transform(X)
    scores, noise, correlations = score_candidates(features, history[TARGET])
    scores.index.name = "variable"
    scores["famille"] = scores.index.map(FAMILIES)
    scores["importance_bruit"] = noise["importance_arbres"]
    result = select_features(scores, correlations, noise["importance_arbres"])
    return result.drop(columns="garde_regle1").reset_index()


if __name__ == "__main__":
    result = select_2025_features(load_l2_dataset())
    SELECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(SELECTION_FILE, index=False, float_format="%.10g", lineterminator="\n")
    print(result[["variable", "decision"]].to_string(index=False))
    print(f"{(result.decision == 'retenue').sum()} variables retenues sur {len(result)}")
