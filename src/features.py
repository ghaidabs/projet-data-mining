"""Feature engineering et pipeline de prétraitement (M5).

Pour le livrable 2, utiliser src.preprocessing et src.splitting.
Les deux livrables partagent les règles définies dans src.feature_selection.
Exemple historique (livrable 1) :

    import sys; sys.path.append("..")
    from src.features import (load_model_dataset, split_train_test,
                              build_preprocessing_pipeline)

    df = load_model_dataset()
    X_train, X_test, y_train, y_test = split_train_test(df)
    prep = build_preprocessing_pipeline()
    X_train_t = prep.fit_transform(X_train, y_train)   # fit sur le TRAIN seulement
    X_test_t = prep.transform(X_test)

    # ou directement dans un modèle :
    model = Pipeline([("prep", build_preprocessing_pipeline()), ("clf", LogisticRegression())])

Principes :
- les horaires sont planifiés. La météo observée du jour sert de substitut aux
  prévisions et peut contenir des observations postérieures au départ ;
- tout ce qui s'apprend sur les données (moyenne/écart-type, fréquences) est appris
  uniquement sur le train, à l'intérieur du Pipeline ;
- le Pipeline prend en entrée les colonnes brutes explicatives (RAW_INPUT_COLUMNS),
  donc l'API (M6) peut lui envoyer directement les champs d'un vol.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED_DIR, RANDOM_STATE, SAMPLE_DIR, TARGET, TEST_SIZE

# --------------------------------------------------------------------------- #
# 1. Colonnes brutes en entrée du pipeline (météo observée comme approximation)
# --------------------------------------------------------------------------- #
WEATHER_VARS = [
    "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
    "precipitation_sum", "snowfall_sum", "wind_speed_10m_max",
    "wind_direction_10m_dominant", "pressure_msl_mean",
]
WEATHER_COLUMNS = [f"{p}_{v}" for p in ("dep", "arr") for v in WEATHER_VARS]

RAW_INPUT_COLUMNS = [
    "flight_date", "airline", "origin", "dest",
    "sched_dep_hhmm", "sched_arr_hhmm", "sched_elapsed_min", "distance_mi",
] + WEATHER_COLUMNS

# Colonnes explicatives du dictionnaire volontairement NON utilisées (voir rapport §7) :
NOT_USED_COLUMNS = {
    "flight_number": "forte cardinalité, quasi-identifiant du vol (surapprentissage)",
    "year": "ne se généralise pas à une autre année (tendance 2025 → 2026)",
    "origin_state": "information déjà portée par origin (aéroport)",
    "dest_state": "information déjà portée par dest (aéroport)",
    "sched_elapsed_min": "corrélée à 0,98 avec distance_mi (redondance, retirée à la sélection)",
}

# --------------------------------------------------------------------------- #
# 2. Seuils des indicateurs (documentés dans le rapport)
# --------------------------------------------------------------------------- #
RAIN_MM = 1.0          # pluie : cumul journalier >= 1 mm
SNOW_CM = 0.0          # neige : cumul journalier > 0 cm
STRONG_WIND_KMH = 30.0  # vent fort : rafale/vitesse max journalière >= 30 km/h
                       # (>= 40 km/h ne concerne que 0,2 % des vols, et M4 écrête à ~35 km/h)
COLD_C = -5.0          # froid extrême : température min <= -5 °C
HEAT_C = 35.0          # chaleur extrême : température max >= 35 °C
PEAK_HOURS = (6, 7, 8, 9, 16, 17, 18, 19, 20)  # heures de pointe (heure locale de départ)
DISTANCE_BINS = [0, 500, 1500, 2500, np.inf]
DISTANCE_LABELS = ["court (<500 mi)", "moyen (500-1500 mi)", "long (1500-2500 mi)", "tres long (>2500 mi)"]
SEASONS = {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps", 5: "printemps",
           6: "ete", 7: "ete", 8: "ete", 9: "automne", 10: "automne", 11: "automne"}
TIME_BINS = [-1, 5, 11, 17, 23]
TIME_LABELS = ["nuit (0-5h)", "matin (6-11h)", "apres-midi (12-17h)", "soir (18-23h)"]

# Jours fériés fédéraux américains (plage large pour que l'API fonctionne aussi sur une date isolée)
_HOLIDAYS = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2035-12-31")
_HOLIDAY_SET = set(_HOLIDAYS.normalize())


# --------------------------------------------------------------------------- #
# 3. Création des variables (sans état : aucune statistique apprise ici)
# --------------------------------------------------------------------------- #
def hour_from_hhmm(s: pd.Series) -> pd.Series:
    """hhmm (ex. 25 -> 0, 1430 -> 14) en heure 0..23."""
    return (pd.to_numeric(s, errors="coerce").astype("float64") // 100 % 24)


class FeatureCreator(BaseEstimator, TransformerMixin):
    """Ajoute les variables temporelles, de route et météo aux colonnes brutes.

    Sans état (fit ne fait rien) : pas de risque de fuite. Les colonnes de départ ne sont
    pas supprimées ici ; c'est le ColumnTransformer qui choisit celles qu'il garde.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes en entrée : {missing}")

        # --- Variables temporelles -------------------------------------------------
        date = pd.to_datetime(df["flight_date"]).dt.normalize()
        df["month"] = date.dt.month.astype("int16")
        df["season"] = date.dt.month.map(SEASONS)
        df["day_of_week"] = date.dt.day_of_week.astype("int16")        # 0 = lundi
        df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
        df["is_holiday"] = date.isin(_HOLIDAY_SET).astype("int8")
        df["is_day_before_holiday"] = (date + pd.Timedelta(days=1)).isin(_HOLIDAY_SET).astype("int8")
        df["is_day_after_holiday"] = (date - pd.Timedelta(days=1)).isin(_HOLIDAY_SET).astype("int8")
        df["is_holiday_period"] = (
            df["is_holiday"] | df["is_day_before_holiday"] | df["is_day_after_holiday"]
        ).astype("int8")

        # --- Heure (planifiée, jamais réelle) --------------------------------------
        df["sched_dep_hour"] = hour_from_hhmm(df["sched_dep_hhmm"])
        df["sched_arr_hour"] = hour_from_hhmm(df["sched_arr_hhmm"])
        df["is_peak_hour"] = df["sched_dep_hour"].isin(PEAK_HOURS).astype("int8")
        df["dep_time_of_day"] = pd.cut(df["sched_dep_hour"], TIME_BINS, labels=TIME_LABELS).astype("object")

        # --- Route et distance -----------------------------------------------------
        df["route"] = df["origin"].astype(str) + "_" + df["dest"].astype(str)
        df["distance_cat"] = pd.cut(
            pd.to_numeric(df["distance_mi"], errors="coerce"), DISTANCE_BINS, labels=DISTANCE_LABELS,
            include_lowest=True,
        ).astype("object")

        # --- Météo (départ et arrivée) ---------------------------------------------
        for p in ("dep", "arr"):
            df[f"{p}_is_rain"] = (df[f"{p}_precipitation_sum"] >= RAIN_MM).astype("int8")
            df[f"{p}_is_snow"] = (df[f"{p}_snowfall_sum"] > SNOW_CM).astype("int8")
            df[f"{p}_is_strong_wind"] = (df[f"{p}_wind_speed_10m_max"] >= STRONG_WIND_KMH).astype("int8")
            df[f"{p}_is_extreme_temp"] = (
                (df[f"{p}_temperature_2m_min"] <= COLD_C) | (df[f"{p}_temperature_2m_max"] >= HEAT_C)
            ).astype("int8")
        df["any_bad_weather"] = df[
            [f"{p}_{k}" for p in ("dep", "arr") for k in ("is_rain", "is_snow", "is_strong_wind", "is_extreme_temp")]
        ].max(axis=1).astype("int8")
        return df


# Variables créées (pour le tableau du rapport et le contrôle anti-fuite)
CREATED_FEATURES = {
    # nom : (famille, description, colonnes brutes utilisées)
    "season": ("temps", "saison météorologique (hiver/printemps/été/automne)", ["flight_date"]),
    "day_of_week": ("temps", "jour de la semaine (0 = lundi)", ["flight_date"]),
    "is_weekend": ("temps", "samedi ou dimanche", ["flight_date"]),
    "is_holiday": ("temps", "jour férié fédéral américain", ["flight_date"]),
    "is_day_before_holiday": ("temps", "veille de jour férié", ["flight_date"]),
    "is_day_after_holiday": ("temps", "lendemain de jour férié", ["flight_date"]),
    "is_holiday_period": ("temps", "jour férié, veille ou lendemain", ["flight_date"]),
    "sched_dep_hour": ("heure", "heure de départ prévue (0-23)", ["sched_dep_hhmm"]),
    "sched_arr_hour": ("heure", "heure d'arrivée prévue (0-23)", ["sched_arr_hhmm"]),
    "is_peak_hour": ("heure", "départ prévu en heure de pointe (6-9 h, 16-20 h)", ["sched_dep_hhmm"]),
    "dep_time_of_day": ("heure", "tranche horaire du départ (nuit/matin/après-midi/soir)", ["sched_dep_hhmm"]),
    "route": ("route", "route origine_destination", ["origin", "dest"]),
    "distance_cat": ("route", "catégorie de distance (4 classes)", ["distance_mi"]),
    "dep_is_rain": ("météo", "pluie au départ (>= 1 mm)", ["dep_precipitation_sum"]),
    "arr_is_rain": ("météo", "pluie à l'arrivée (>= 1 mm)", ["arr_precipitation_sum"]),
    "dep_is_snow": ("météo", "neige au départ (> 0 cm)", ["dep_snowfall_sum"]),
    "arr_is_snow": ("météo", "neige à l'arrivée (> 0 cm)", ["arr_snowfall_sum"]),
    "dep_is_strong_wind": ("météo", "vent fort au départ (>= 30 km/h)", ["dep_wind_speed_10m_max"]),
    "arr_is_strong_wind": ("météo", "vent fort à l'arrivée (>= 30 km/h)", ["arr_wind_speed_10m_max"]),
    "dep_is_extreme_temp": ("météo", "température extrême au départ (<= -5 °C ou >= 35 °C)",
                            ["dep_temperature_2m_min", "dep_temperature_2m_max"]),
    "arr_is_extreme_temp": ("météo", "température extrême à l'arrivée (<= -5 °C ou >= 35 °C)",
                            ["arr_temperature_2m_min", "arr_temperature_2m_max"]),
    "any_bad_weather": ("météo", "au moins un indicateur météo défavorable (départ ou arrivée)",
                        ["dep_*", "arr_*"]),
    "origin_freq": ("encodage", "fréquence de l'aéroport de départ (apprise sur le train)", ["origin"]),
    "dest_freq": ("encodage", "fréquence de l'aéroport d'arrivée (apprise sur le train)", ["dest"]),
    "route_freq": ("encodage", "fréquence de la route (apprise sur le train)", ["route"]),
}


# --------------------------------------------------------------------------- #
# 4. Encodage fréquentiel (appris sur le train uniquement, dans le Pipeline)
# --------------------------------------------------------------------------- #
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Remplace chaque modalité par sa fréquence relative dans le jeu d'entraînement.

    Les modalités jamais vues à l'entraînement (nouvel aéroport, nouvelle route) reçoivent 0.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(self.columns) if self.columns is not None else list(X.columns)
        self.freq_ = {c: X[c].astype(str).value_counts(normalize=True).to_dict() for c in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for c in self.columns_:
            out[c] = X[c].astype(str).map(self.freq_[c]).fillna(0.0).astype("float64")
        return out.to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.columns_])


# --------------------------------------------------------------------------- #
# 5. Variables du livrable 1 uniquement (notebook 05)
# --------------------------------------------------------------------------- #
# Résultat de la sélection (notebooks/05_features.ipynb §4, règle : MI > 0,001 ou importance > sonde
# de bruit, puis suppression des redondances |r| > 0,90). 25 variables retenues sur 38 candidates.
# Binaires 0/1 : laissées telles quelles (pas de normalisation)
BINARY_FEATURES = ["dep_is_rain", "arr_is_rain", "dep_is_snow", "any_bad_weather"]
# Numériques : normalisées (StandardScaler, appris sur le train)
NUMERIC_FEATURES = [
    "month", "sched_dep_hour", "sched_arr_hour", "distance_mi",
    "dep_temperature_2m_mean", "dep_precipitation_sum", "dep_snowfall_sum",
    "dep_wind_speed_10m_max", "dep_pressure_msl_mean",
    "arr_temperature_2m_mean", "arr_precipitation_sum", "arr_snowfall_sum",
    "arr_wind_speed_10m_max", "arr_pressure_msl_mean",
]
# Catégorielles à faible cardinalité : One-Hot
ONEHOT_FEATURES = ["airline", "season", "day_of_week", "dep_time_of_day"]
# Catégorielles à forte cardinalité : encodage fréquentiel
FREQUENCY_FEATURES = ["origin", "dest", "route"]

FINAL_FEATURES = BINARY_FEATURES + NUMERIC_FEATURES + ONEHOT_FEATURES + FREQUENCY_FEATURES


def build_preprocessing_pipeline(
    *, binary=BINARY_FEATURES, numeric=NUMERIC_FEATURES,
    onehot=ONEHOT_FEATURES, frequency=FREQUENCY_FEATURES,
) -> Pipeline:
    """Pipeline de prétraitement non entraîné : création des variables + encodage + normalisation.

    Les listes par défaut reproduisent le livrable 1. Pour le livrable 2, le
    constructeur commun fournit les groupes issus de la sélection sur 2025.
    """
    column_transformer = ColumnTransformer(
        transformers=[
            ("binary", "passthrough", binary),
            ("num", StandardScaler(), numeric),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot),
            ("freq", FrequencyEncoder(columns=frequency), frequency),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FeatureCreator()), ("encode", column_transformer)])


# --------------------------------------------------------------------------- #
# 6. Chargement des données et découpage exploratoire du livrable 1
# --------------------------------------------------------------------------- #
def load_model_dataset(prefer_cleaned: bool = True) -> pd.DataFrame:
    """Charge le jeu de M4 (data/processed/flights_cleaned_m4.parquet) s'il existe.

    Sinon repart de l'échantillon de M1 et ne garde que les colonnes explicatives + la cible
    (équivalent du nettoyage de M4 pour les colonnes ; M4 y ajoute l'écrêtage des outliers).
    """
    cleaned = PROCESSED_DIR / "flights_cleaned_m4.parquet"
    if prefer_cleaned and cleaned.exists():
        df = pd.read_parquet(cleaned)
    else:
        df = pd.read_parquet(SAMPLE_DIR / "flights_sample_meteo.parquet")
    keep = [c for c in RAW_INPUT_COLUMNS if c in df.columns] + [TARGET]
    missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes attendues absentes du jeu : {missing}")
    return df[keep].reset_index(drop=True)


def split_train_test(df: pd.DataFrame, temporal: bool = False):
    """Découpage exploratoire 80/20 du livrable 1. Pour L2, voir src.splitting.

    - temporal=False (défaut, protocole du cahier des charges) : aléatoire stratifié, random_state = 42 ;
    - temporal=True : les 20 % de vols les plus récents forment le test (option « honnête »,
      docs/decisions-donnees.md §4).
    """
    X, y = df.drop(columns=[TARGET]), df[TARGET].astype(int)
    if temporal:
        order = pd.to_datetime(X["flight_date"]).sort_values(kind="stable").index
        n_test = int(round(len(df) * TEST_SIZE))
        test_idx, train_idx = order[-n_test:], order[:-n_test]
        return X.loc[train_idx], X.loc[test_idx], y.loc[train_idx], y.loc[test_idx]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
