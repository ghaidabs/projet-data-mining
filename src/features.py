"""M5 feature engineering and train-fitted frequency encoders."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


NUMERIC_FEATURES = (
    "year",
    "month",
    "scheduled_dep_hour",
    "scheduled_arr_hour",
    "scheduled_dep_hour_sin",
    "scheduled_dep_hour_cos",
    "sched_elapsed_min",
    "distance_mi",
    "dep_temperature_2m_mean",
    "dep_temperature_2m_min",
    "dep_temperature_2m_max",
    "dep_precipitation_sum",
    "dep_snowfall_sum",
    "dep_wind_speed_10m_max",
    "dep_wind_direction_10m_dominant",
    "dep_pressure_msl_mean",
    "arr_temperature_2m_mean",
    "arr_temperature_2m_min",
    "arr_temperature_2m_max",
    "arr_precipitation_sum",
    "arr_snowfall_sum",
    "arr_wind_speed_10m_max",
    "arr_wind_direction_10m_dominant",
    "arr_pressure_msl_mean",
)

CATEGORICAL_FEATURES = (
    "airline",
    "origin_state",
    "dest_state",
    "weekday_name",
    "season",
    "distance_category",
    "is_weekend",
    "is_us_holiday",
    "is_day_before_us_holiday",
    "is_day_after_us_holiday",
    "is_peak_hour",
    "dep_rain",
    "dep_snow",
    "dep_strong_wind",
    "dep_temperature_extreme",
    "arr_rain",
    "arr_snow",
    "arr_strong_wind",
    "arr_temperature_extreme",
)

FREQUENCY_FEATURES = (
    "origin",
    "dest",
    "route",
    "airline_flight",
)

M5_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + FREQUENCY_FEATURES


def _scheduled_hour(values: pd.Series, column_name: str) -> pd.Series:
    hhmm = pd.to_numeric(values, errors="coerce")
    invalid = hhmm.isna() | (hhmm < 0) | (hhmm > 2359) | ((hhmm % 100) >= 60)
    if invalid.any():
        examples = values.loc[invalid].head(5).tolist()
        raise ValueError(f"{column_name} contient des heures HHMM invalides: {examples}")
    hours = (hhmm // 100).astype("int16")
    if (hours >= 24).any():
        raise ValueError(f"{column_name} contient une heure supérieure ou égale à 24.")
    return hours


def make_m5_features(flights: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic pre-model features from the cleaned M4 flight table.

    Calendar features intentionally omit the day of month to avoid identifying a
    particular date across random train/test splits.
    """
    required = {
        "flight_date",
        "airline",
        "flight_number",
        "origin",
        "origin_state",
        "dest",
        "dest_state",
        "sched_dep_hhmm",
        "sched_arr_hhmm",
        "sched_elapsed_min",
        "distance_mi",
        *[name for name in NUMERIC_FEATURES if name.startswith(("dep_", "arr_"))],
    }
    missing = sorted(required.difference(flights.columns))
    if missing:
        raise ValueError(f"Colonnes requises absentes du dataset M4: {missing}")

    date = pd.to_datetime(flights["flight_date"], errors="coerce")
    if date.isna().any():
        raise ValueError("flight_date contient des dates invalides.")
    date = date.dt.normalize()

    dep_hour = _scheduled_hour(flights["sched_dep_hhmm"], "sched_dep_hhmm")
    arr_hour = _scheduled_hour(flights["sched_arr_hhmm"], "sched_arr_hhmm")
    month = date.dt.month.astype("int8")
    weekday = date.dt.dayofweek.astype("int8")

    calendar = USFederalHolidayCalendar()
    holiday_index = calendar.holidays(
        start=date.min() - pd.Timedelta(days=1),
        end=date.max() + pd.Timedelta(days=1),
    ).normalize()
    holidays = set(holiday_index)
    days_before = {holiday - pd.Timedelta(days=1) for holiday in holidays}
    days_after = {holiday + pd.Timedelta(days=1) for holiday in holidays}

    season_by_month = {
        12: "winter", 1: "winter", 2: "winter",
        3: "spring", 4: "spring", 5: "spring",
        6: "summer", 7: "summer", 8: "summer",
        9: "autumn", 10: "autumn", 11: "autumn",
    }
    result = pd.DataFrame(index=flights.index)
    result["year"] = date.dt.year.astype("int16")
    result["month"] = month
    result["scheduled_dep_hour"] = dep_hour
    result["scheduled_arr_hour"] = arr_hour
    result["scheduled_dep_hour_sin"] = np.sin(2 * np.pi * dep_hour / 24)
    result["scheduled_dep_hour_cos"] = np.cos(2 * np.pi * dep_hour / 24)
    result["sched_elapsed_min"] = pd.to_numeric(flights["sched_elapsed_min"], errors="coerce")
    result["distance_mi"] = pd.to_numeric(flights["distance_mi"], errors="coerce")

    result["weekday_name"] = date.dt.day_name()
    result["is_weekend"] = weekday >= 5
    result["season"] = month.map(season_by_month)
    result["is_us_holiday"] = date.isin(holidays)
    result["is_day_before_us_holiday"] = date.isin(days_before)
    result["is_day_after_us_holiday"] = date.isin(days_after)
    result["is_peak_hour"] = dep_hour.between(7, 9) | dep_hour.between(16, 19)

    result["route"] = (
        flights["origin"].astype("string").fillna("Inconnu")
        + "_"
        + flights["dest"].astype("string").fillna("Inconnu")
    ).astype("string")
    result["airline_flight"] = (
        flights["airline"].astype("string").fillna("Inconnu")
        + "_"
        + flights["flight_number"].astype("string").fillna("Inconnu")
    ).astype("string")
    result["origin"] = flights["origin"].astype("string").fillna("Inconnu")
    result["dest"] = flights["dest"].astype("string").fillna("Inconnu")
    result["airline"] = flights["airline"].astype("string").fillna("Inconnu")
    result["origin_state"] = flights["origin_state"].astype("string").fillna("Inconnu")
    result["dest_state"] = flights["dest_state"].astype("string").fillna("Inconnu")
    result["distance_category"] = pd.cut(
        result["distance_mi"],
        bins=[-np.inf, 500, 1500, np.inf],
        labels=["short", "medium", "long"],
        right=True,
    ).astype("string").fillna("Inconnu")

    result["dep_rain"] = flights["dep_precipitation_sum"] > 0
    result["dep_snow"] = flights["dep_snowfall_sum"] > 0
    result["dep_strong_wind"] = flights["dep_wind_speed_10m_max"] >= 30
    result["dep_temperature_extreme"] = (
        (flights["dep_temperature_2m_mean"] < 0)
        | (flights["dep_temperature_2m_mean"] > 30)
    )
    result["arr_rain"] = flights["arr_precipitation_sum"] > 0
    result["arr_snow"] = flights["arr_snowfall_sum"] > 0
    result["arr_strong_wind"] = flights["arr_wind_speed_10m_max"] >= 30
    result["arr_temperature_extreme"] = (
        (flights["arr_temperature_2m_mean"] < 0)
        | (flights["arr_temperature_2m_mean"] > 30)
    )

    for column in NUMERIC_FEATURES:
        if column.startswith(("dep_", "arr_")):
            result[column] = pd.to_numeric(flights[column], errors="coerce")

    return result.loc[:, M5_FEATURE_COLUMNS].copy()


class TrainFrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical values with frequencies learned from the fit dataset."""

    def __init__(self, columns: Sequence[str]):
        self.columns = columns

    @staticmethod
    def _values(values: pd.Series) -> pd.Series:
        return values.astype("string").fillna("__MISSING__")

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TrainFrequencyEncoder attend un DataFrame pandas.")
        missing = [column for column in self.columns if column not in X.columns]
        if missing:
            raise ValueError(f"Colonnes absentes pour l'encodage frequentiel: {missing}")
        if len(X) == 0:
            raise ValueError("Impossible d'ajuster l'encodage sur un DataFrame vide.")

        self.frequency_maps_ = {}
        for column in self.columns:
            self.frequency_maps_[column] = (
                self._values(X[column]).value_counts(normalize=True, dropna=False).to_dict()
            )
        self.feature_names_out_ = np.asarray(
            [f"frequency_{column}" for column in self.columns],
            dtype=object,
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "frequency_maps_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TrainFrequencyEncoder attend un DataFrame pandas.")
        missing = [column for column in self.columns if column not in X.columns]
        if missing:
            raise ValueError(f"Colonnes absentes pour l'encodage frequentiel: {missing}")
        encoded = [
            self._values(X[column]).map(self.frequency_maps_[column]).fillna(0.0).to_numpy()
            for column in self.columns
        ]
        return np.column_stack(encoded)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_.copy()


class M5FeatureTransformer(BaseEstimator, TransformerMixin):
    """Sklearn adapter that applies deterministic M5 feature engineering."""

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("M5FeatureTransformer attend un DataFrame pandas.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return make_m5_features(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(M5_FEATURE_COLUMNS, dtype=object)
