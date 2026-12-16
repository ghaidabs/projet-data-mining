"""Tests de src/features.py (M5). Lancer : python -m pytest tests -v"""
import numpy as np
import pandas as pd
import pytest

from src.features import (
    FINAL_FEATURES, FREQUENCY_FEATURES, RAW_INPUT_COLUMNS, WEATHER_VARS,
    FeatureCreator, FrequencyEncoder, build_preprocessing_pipeline, split_train_test,
)

LEAK_COLUMNS = [
    "dep_hhmm", "dep_delay_min", "dep_delayed_15", "taxi_out_min", "wheels_off_hhmm", "wheels_on_hhmm",
    "taxi_in_min", "arr_hhmm", "arr_delay_min", "arr_delayed_15", "actual_elapsed_min", "air_time_min",
    "delay_carrier_min", "delay_weather_min", "delay_nas_min", "delay_security_min", "delay_late_aircraft_min",
    "cancelled", "diverted", "cancellation_code", "tail_number",
]


def make_flights(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "flight_date": pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D"),
        "airline": rng.choice(["AA", "DL", "UA"], n),
        "origin": rng.choice(["ATL", "JFK", "LAX", "ORD"], n),
        "dest": rng.choice(["SEA", "MIA", "DEN"], n),
        "sched_dep_hhmm": rng.integers(1, 2359, n),
        "sched_arr_hhmm": rng.integers(1, 2359, n),
        "sched_elapsed_min": rng.integers(60, 400, n).astype(float),
        "distance_mi": rng.integers(100, 2800, n).astype(float),
    })
    for p in ("dep", "arr"):
        df[f"{p}_temperature_2m_mean"] = rng.normal(15, 10, n)
        df[f"{p}_temperature_2m_min"] = df[f"{p}_temperature_2m_mean"] - 5
        df[f"{p}_temperature_2m_max"] = df[f"{p}_temperature_2m_mean"] + 5
        df[f"{p}_precipitation_sum"] = rng.exponential(2, n)
        df[f"{p}_snowfall_sum"] = rng.exponential(0.2, n) * (rng.random(n) < 0.1)
        df[f"{p}_wind_speed_10m_max"] = rng.normal(18, 6, n).clip(0)
        df[f"{p}_wind_direction_10m_dominant"] = rng.integers(0, 360, n).astype(float)
        df[f"{p}_pressure_msl_mean"] = rng.normal(1015, 8, n)
    df["class"] = (rng.random(n) < 0.23).astype(int)
    return df


def test_no_leak_column_in_pipeline_inputs():
    assert not set(RAW_INPUT_COLUMNS) & set(LEAK_COLUMNS)
    assert not set(FINAL_FEATURES) & set(LEAK_COLUMNS)
    assert "class" not in RAW_INPUT_COLUMNS


def test_no_day_of_month_feature():
    fe = FeatureCreator().transform(make_flights(20))
    assert "day_of_month" not in fe.columns and "day" not in fe.columns


def test_time_features():
    df = make_flights(3)
    df["flight_date"] = pd.to_datetime(["2025-07-03", "2025-07-04", "2025-07-05"])  # veille, férié (Fête nationale), lendemain
    df["sched_dep_hhmm"] = [25, 1430, 2359]
    fe = FeatureCreator().transform(df)
    assert fe["sched_dep_hour"].tolist() == [0, 14, 23]          # 25 -> 00h25
    assert fe["is_day_before_holiday"].tolist() == [1, 0, 0]
    assert fe["is_holiday"].tolist() == [0, 1, 0]
    assert fe["is_day_after_holiday"].tolist() == [0, 0, 1]
    assert fe["is_holiday_period"].tolist() == [1, 1, 1]
    assert fe["is_weekend"].tolist() == [0, 0, 1]                 # 5 juillet 2025 = samedi
    assert fe["day_of_week"].tolist() == [3, 4, 5]
    assert set(fe["season"]) == {"ete"}
    assert fe["dep_time_of_day"].tolist() == ["nuit (0-5h)", "apres-midi (12-17h)", "soir (18-23h)"]


def test_weather_indicators_use_thresholds():
    df = make_flights(2)
    df.loc[0, ["dep_precipitation_sum", "dep_snowfall_sum", "dep_wind_speed_10m_max"]] = [5.0, 2.0, 35.0]
    df.loc[1, ["dep_precipitation_sum", "dep_snowfall_sum", "dep_wind_speed_10m_max"]] = [0.2, 0.0, 10.0]
    df.loc[0, "dep_temperature_2m_min"] = -10
    df.loc[1, ["dep_temperature_2m_min", "dep_temperature_2m_max"]] = [5, 20]
    fe = FeatureCreator().transform(df)
    assert fe["dep_is_rain"].tolist() == [1, 0]
    assert fe["dep_is_snow"].tolist() == [1, 0]
    assert fe["dep_is_strong_wind"].tolist() == [1, 0]
    assert fe["dep_is_extreme_temp"].tolist() == [1, 0]


def test_route_and_distance_category():
    df = make_flights(3)
    df["distance_mi"] = [300.0, 1000.0, 2700.0]
    df["origin"], df["dest"] = ["ATL", "JFK", "LAX"], ["MIA", "SEA", "ORD"]
    fe = FeatureCreator().transform(df)
    assert fe["route"].tolist() == ["ATL_MIA", "JFK_SEA", "LAX_ORD"]
    assert fe["distance_cat"].tolist() == ["court (<500 mi)", "moyen (500-1500 mi)", "tres long (>2500 mi)"]


def test_feature_creator_rejects_missing_columns():
    df = make_flights(5).drop(columns=["dep_pressure_msl_mean"])
    with pytest.raises(ValueError):
        FeatureCreator().transform(df)


def test_frequency_encoder_learns_on_train_only_and_unseen_is_zero():
    train = pd.DataFrame({"origin": ["A", "A", "A", "B"]})
    enc = FrequencyEncoder(columns=["origin"]).fit(train)
    out = enc.transform(pd.DataFrame({"origin": ["A", "B", "Z"]}))
    assert out[:, 0].tolist() == [0.75, 0.25, 0.0]
    assert enc.get_feature_names_out().tolist() == ["origin_freq"]


def test_pipeline_output_clean_and_fitted_on_train_only():
    df = make_flights(600)
    X_train, X_test, y_train, _ = split_train_test(df)
    prep = build_preprocessing_pipeline()
    A = prep.fit_transform(X_train, y_train)
    B = prep.transform(X_test)
    assert A.shape[1] == B.shape[1]
    assert not np.isnan(A).any() and not np.isnan(B).any()
    names = list(prep.named_steps["encode"].get_feature_names_out())
    num_idx = [names.index(c) for c in ["distance_mi", "month"]]
    assert np.allclose(A[:, num_idx].mean(axis=0), 0, atol=1e-8)       # normalisé sur le train
    assert not np.allclose(B[:, num_idx].mean(axis=0), 0, atol=1e-8)   # mais pas sur le test
    for c in FREQUENCY_FEATURES:                                       # fréquences dans [0, 1]
        col = A[:, names.index(f"{c}_freq")]
        assert col.min() > 0 and col.max() <= 1


def test_pipeline_handles_unknown_categories():
    df = make_flights(300)
    X_train, X_test, y_train, _ = split_train_test(df)
    prep = build_preprocessing_pipeline().fit(X_train, y_train)
    new = X_test.head(2).copy()
    new["origin"], new["dest"], new["airline"] = "ZZZ", "YYY", "XX"
    out = prep.transform(new)
    assert not np.isnan(out).any()


def test_split_is_stratified_and_reproducible():
    df = make_flights(1000)
    a = split_train_test(df)
    b = split_train_test(df)
    assert a[0].index.equals(b[0].index)
    assert abs(a[2].mean() - a[3].mean()) < 0.01
    assert len(a[1]) == 200


def test_temporal_split_puts_recent_flights_in_test():
    df = make_flights(500)
    X_train, X_test, _, _ = split_train_test(df, temporal=True)
    assert X_train["flight_date"].max() <= X_test["flight_date"].min()
    assert len(X_test) == 100
