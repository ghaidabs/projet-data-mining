"""Météo journalière Open-Meteo (API historique) pour les aéroports de l'échantillon.

Source : https://open-meteo.com/en/docs/historical-weather-api — licence CC BY 4.0 (citer Open-Meteo).

Principe
--------
- Un appel par aéroport couvrant toute la période (2025-01-01 → 2026-08-31).
- Chaque réponse est mise en cache dans ``data/raw/meteo/<CODE>.json`` : un aéroport déjà
  téléchargé ne l'est jamais une deuxième fois, et le téléchargement peut reprendre après une
  interruption.
- Quotas de l'offre gratuite : 600 appels/min, 5 000/heure, 10 000/jour. Une requête de plus de
  2 semaines compte comme plusieurs appels (608 jours ≈ 43 appels par aéroport). Le script
  espace donc les requêtes et attend quand le quota journalier est atteint.

Lancer le téléchargement (depuis la racine du dépôt) :
    python -m src.meteo    # tous les aéroports manquants (~2 jours seul, à cause du quota)
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from src.config import RAW_DIR, PROCESSED_DIR

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = date(2025, 1, 1)
END_DATE = date(2026, 8, 31)
DAILY_VARS = [
    "temperature_2m_mean",          # °C
    "temperature_2m_min",           # °C
    "temperature_2m_max",           # °C
    "precipitation_sum",            # mm (pluie + neige fondue)
    "snowfall_sum",                 # cm
    "wind_speed_10m_max",           # km/h
    "wind_direction_10m_dominant",  # degrés (0 = nord)
    "pressure_msl_mean",            # hPa
]

CACHE_DIR = RAW_DIR / "meteo"
AIRPORTS_CSV = RAW_DIR / "B_teddybrown" / "out" / "airports.csv"
SAMPLE_PATH = PROCESSED_DIR / "flights_sample.parquet"

# Coordonnées absentes de airports.csv, complétées à la main (source : FAA / OurAirports).
# PBI = Palm Beach International (renommé DJT en août 2026, recodé PBI dans le notebook 01).
MANUAL_COORDS = {"PBI": (26.6832, -80.0956)}

# Marges de sécurité sous les quotas officiels (5 000 / heure, 10 000 / jour).
HOURLY_BUDGET = 4_500
DAILY_BUDGET = 9_500
USAGE_LOG = CACHE_DIR / "_usage_log.csv"


class QuotaReached(Exception):
    """L'API a refusé la requête (HTTP 429) : quota dépassé."""


def call_weight(start: date = START_DATE, end: date = END_DATE, n_vars: int = len(DAILY_VARS)) -> float:
    """Nombre d'« appels » décomptés par Open-Meteo pour une requête.

    Règle officielle : plus de 2 semaines ou plus de 10 variables → appels multiples (fractionnaires).
    """
    days = (end - start).days + 1
    return max(1.0, days / 14) * max(1.0, n_vars / 10)


def airport_coords(codes) -> pd.DataFrame:
    """Coordonnées (lat, lon) des aéroports demandés, depuis airports.csv + MANUAL_COORDS."""
    airports = pd.read_csv(AIRPORTS_CSV).set_index("code")
    rows = []
    for code in sorted(codes):
        lat = airports["latitude_deg"].get(code)
        lon = airports["longitude_deg"].get(code)
        source = "airports.csv"
        if pd.isna(lat) or pd.isna(lon):
            if code in MANUAL_COORDS:
                lat, lon = MANUAL_COORDS[code]
                source = "manuel"
            else:
                lat = lon = float("nan")
                source = "absent"
        rows.append({"airport": code, "latitude": lat, "longitude": lon, "source_coord": source})
    return pd.DataFrame(rows)


def cache_path(code: str) -> Path:
    return CACHE_DIR / f"{code}.json"


def _usage_since(hours: float) -> float:
    """Somme des poids d'appels envoyés depuis `hours` heures (journal local)."""
    if not USAGE_LOG.exists():
        return 0.0
    log = pd.read_csv(USAGE_LOG, parse_dates=["timestamp"])
    return float(log.loc[log["timestamp"] >= datetime.now() - timedelta(hours=hours), "weight"].sum())


def _log_usage(code: str, weight: float) -> None:
    new = not USAGE_LOG.exists()
    with open(USAGE_LOG, "a", encoding="utf-8") as f:
        if new:
            f.write("timestamp,airport,weight\n")
        f.write(f"{datetime.now().isoformat(timespec='seconds')},{code},{weight:.2f}\n")


def fetch_airport(code: str, lat: float, lon: float, session: requests.Session, retries: int = 4) -> Path:
    """Télécharge la météo d'un aéroport (si absente du cache) et renvoie le chemin du fichier."""
    path = cache_path(code)
    if path.exists():
        return path
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE.isoformat(),
        "end_date": END_DATE.isoformat(),
        "daily": ",".join(DAILY_VARS),
        # Journée locale de l'aéroport, comme les dates BTS (flight_date en heure locale).
        "timezone": "auto",
    }
    for attempt in range(1, retries + 1):
        try:
            r = session.get(ARCHIVE_URL, params=params, timeout=120)
        except requests.RequestException as e:
            if attempt == retries:
                raise
            print(f"  {code} : erreur réseau ({e}), nouvel essai dans {30 * attempt} s")
            time.sleep(30 * attempt)
            continue
        _log_usage(code, call_weight())
        if r.status_code == 429:
            raise QuotaReached(r.text)
        if r.status_code >= 500 and attempt < retries:
            # Erreur temporaire côté serveur (502 Bad Gateway, 503…) : on attend puis on réessaie
            print(f"  {code} : erreur serveur HTTP {r.status_code}, nouvel essai dans {60 * attempt} s", flush=True)
            time.sleep(60 * attempt)
            continue
        r.raise_for_status()
        data = r.json()
        missing = set(DAILY_VARS) - set(data.get("daily", {}))
        if missing:
            raise ValueError(f"{code} : variables absentes de la réponse : {missing}")
        data["_requested"] = {"airport": code, "latitude": lat, "longitude": lon}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)  # écriture atomique : jamais de fichier à moitié écrit dans le cache
        return path
    raise RuntimeError("inaccessible")


def download_all(coords: pd.DataFrame, wait_for_quota: bool = True) -> list[str]:
    """Télécharge les aéroports manquants en respectant les quotas. Renvoie la liste des manquants restants."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    todo = coords[(coords["source_coord"] != "absent")
                  & ~coords["airport"].map(lambda c: cache_path(c).exists())]
    w = call_weight()
    pause = w * 3600 / HOURLY_BUDGET  # espacement qui garantit < HOURLY_BUDGET appels par heure
    print(f"{len(coords) - len(todo)} aéroports déjà en cache, {len(todo)} à télécharger "
          f"(≈ {w:.1f} appels décomptés chacun, une requête toutes les {pause:.0f} s)")

    with requests.Session() as session:
        for i, row in enumerate(todo.itertuples(), 1):
            while _usage_since(24) + w > DAILY_BUDGET:
                if not wait_for_quota:
                    print("Quota journalier atteint : relancer plus tard.")
                    return _missing(coords)
                print(f"[{datetime.now():%H:%M}] quota journalier atteint, attente 30 min…", flush=True)
                time.sleep(1800)
            while True:
                try:
                    fetch_airport(row.airport, row.latitude, row.longitude, session)
                    break
                except QuotaReached:
                    if not wait_for_quota:
                        print("HTTP 429 (quota) : relancer plus tard.")
                        return _missing(coords)
                    print(f"[{datetime.now():%H:%M}] HTTP 429 (quota) sur {row.airport}, attente 30 min…", flush=True)
                    time.sleep(1800)
            print(f"[{datetime.now():%H:%M}] {i}/{len(todo)} {row.airport} ✔", flush=True)
            if i < len(todo):
                time.sleep(pause)
    return _missing(coords)


def _missing(coords: pd.DataFrame) -> list[str]:
    return [c for c in coords["airport"] if not cache_path(c).exists()]


def load_meteo_daily(codes=None) -> pd.DataFrame:
    """Assemble le cache en une table meteo_daily(airport, date, <variables>)."""
    files = sorted(CACHE_DIR.glob("*.json"))
    if codes is not None:
        files = [f for f in files if f.stem in set(codes)]
    frames = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        df = pd.DataFrame(data["daily"]).rename(columns={"time": "date"})
        df.insert(0, "airport", f.stem)
        df["timezone"] = data.get("timezone")
        frames.append(df)
    meteo = pd.concat(frames, ignore_index=True)
    meteo["date"] = pd.to_datetime(meteo["date"])
    meteo["airport"] = meteo["airport"].astype("category")
    meteo[DAILY_VARS] = meteo[DAILY_VARS].astype("float32")
    return meteo


def sample_airports() -> set[str]:
    """Aéroports (départ ∪ arrivée) présents dans l'échantillon."""
    s = pd.read_parquet(SAMPLE_PATH, columns=["origin", "dest"])
    return set(s["origin"].astype(str)) | set(s["dest"].astype(str))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    coords = airport_coords(sample_airports())
    absent = coords.loc[coords["source_coord"] == "absent", "airport"].tolist()
    if absent:
        print("Aéroports sans coordonnées (pas de météo) :", absent)
    missing = download_all(coords)
    print(f"Manquants : {missing} → relancer la même commande" if missing else "Terminé.")
