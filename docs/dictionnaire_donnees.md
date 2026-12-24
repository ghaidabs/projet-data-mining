# Dictionnaire des données — `data/sample/flights_sample_meteo.parquet`

*Rédigé par M1 · 11 décembre 2026 · version lisible de [`dictionnaire_donnees.csv`](dictionnaire_donnees.csv) (même contenu, à charger avec pandas).*

**Fichier** : 400 000 vols × 55 colonnes, janvier 2025 → août 2026, produit par `notebooks/01_collecte.ipynb`.

**Sources**
- **BTS** : *Reporting Carrier On-Time Performance*, via Kaggle [teddybrown414](https://www.kaggle.com/datasets/teddybrown414/us-flight-delays-and-on-time-performance-2022-2026) (CC0).
- **Open-Meteo** : [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (CC BY 4.0, à citer), météo journalière de l'aéroport, jointe sur (aéroport, date) : préfixe `dep_` = aéroport de départ, `arr_` = aéroport d'arrivée.

**Rôles**

| Rôle | Nb | Signification |
|---|---|---|
| `cible` | 1 | Variable à prédire |
| `explicative` | 29 | Variable candidate pour l'analyse et la préparation des données |
| `exclue` | 25 | À retirer avant l'entraînement (motif ci-dessous) |

Motifs d'exclusion (liste de `docs/decisions-donnees.md` §3) :
- **`fuite`** (20 colonnes) : information connue seulement **pendant ou après** le vol. La garder ferait « tricher » le modèle.
- **`redondante`** : doublon d'une autre colonne (`origin_airport_id`, `dest_airport_id`, `origin_city`, `dest_city`).
- **`identifiant`** : quasi unique, risque de surapprentissage (`tail_number`).

⚠️ **Attention aux préfixes** : `dep_hhmm`, `dep_delay_min`, `dep_delayed_15` sont des colonnes **BTS** (fuite), alors que
les `dep_temperature_…`, `dep_precipitation_…`, etc. sont des colonnes **Open-Meteo** (explicatives).

**Livrable 2.** Le [pipeline](../src/features.py) reçoit les **24 colonnes brutes** de `RAW_INPUT_COLUMNS`. Parmi les 29 candidates du dictionnaire, il laisse de côté `flight_number`, `origin_state`, `dest_state`, `year` et `month`. Le mois est dérivé de `flight_date`. Utiliser [`load_l2_dataset()`](../src/preprocessing.py) pour charger ces entrées avec la cible. La météo journalière observée sert d'approximation des prévisions et peut inclure des événements postérieurs au départ, comme l'explique le [protocole](protocole-modelisation.md).

**Nettoyage du livrable 1 (M4).** Pour sélectionner les colonnes candidates à partir du dictionnaire, exécuter ce code depuis la racine avec l'échantillon chargé dans `df`.

```python
import pandas as pd

dico = pd.read_csv("docs/dictionnaire_donnees.csv")
FEATURES = dico.loc[dico["role"] == "explicative", "colonne"].tolist()
LEAKAGE = dico.loc[dico["motif_exclusion"] == "fuite", "colonne"].tolist()
X, y = df[FEATURES], df["class"]
```

**Formats** : les heures `hhmm` sont des entiers en heure locale (`25` = 00 h 25, `1430` = 14 h 30). Les types sont ceux de pandas
après lecture du Parquet (`Int16`/`Int32` = entiers acceptant les valeurs manquantes).

## Vols (BTS)

| Colonne | Type | Description | Unité | Source | Rôle | Motif d'exclusion | Manquants (%) | Remarque |
|---|---|---|---|---|---|---|---|---|
| `flight_date` | datetime64[ms] | Date du vol (jour local de l'aéroport de départ) | date | BTS | explicative |  | 0.0 | Sert à dériver jour de la semaine, jour de l'année, vacances… Voir decisions-donnees.md §4 pour le jour du mois |
| `airline` | category | Code IATA de la compagnie (nom complet dans carriers.csv) | code | BTS | explicative |  | 0.0 | 14 compagnies |
| `tail_number` | string | Immatriculation de l'avion | code | BTS | exclue | identifiant | 0.0 | Quasi unique (≈ 6 400 valeurs) : risque de surapprentissage |
| `flight_number` | Int32 | Numéro de vol commercial (propre à la compagnie) | numéro | BTS | explicative |  | 0.0 | Forte cardinalité : à combiner avec airline ou à encoder avec prudence |
| `origin_airport_id` | Int32 | Identifiant BTS de l'aéroport de départ | code | BTS | exclue | redondante | 0.0 | Doublon de origin |
| `origin` | category | Code IATA de l'aéroport de départ | code | BTS | explicative |  | 0.0 | DJT recodé en PBI (même aéroport, notebook 01 §2.4) |
| `origin_city` | category | Ville de l'aéroport de départ | texte | BTS | exclue | redondante | 0.0 | Doublon de origin |
| `origin_state` | category | État américain (ou territoire) de l'aéroport de départ | code | BTS | explicative |  | 0.0 |  |
| `dest_airport_id` | Int32 | Identifiant BTS de l'aéroport d'arrivée | code | BTS | exclue | redondante | 0.0 | Doublon de dest |
| `dest` | category | Code IATA de l'aéroport d'arrivée | code | BTS | explicative |  | 0.0 | DJT recodé en PBI |
| `dest_city` | category | Ville de l'aéroport d'arrivée | texte | BTS | exclue | redondante | 0.0 | Doublon de dest |
| `dest_state` | category | État américain (ou territoire) de l'aéroport d'arrivée | code | BTS | explicative |  | 0.0 |  |
| `sched_dep_hhmm` | Int16 | Heure de départ prévue | hhmm, heure locale | BTS | explicative |  | 0.0 | Ex. 25 = 00 h 25, 1430 = 14 h 30 |
| `dep_hhmm` | Int16 | Heure de départ réelle (porte) | hhmm, heure locale | BTS | exclue | fuite | 0.0 | Connue seulement au départ |
| `dep_delay_min` | float32 | Retard au départ (négatif = en avance) | min | BTS | exclue | fuite | 0.0 | Connu seulement au départ ; très corrélé à la cible |
| `dep_delayed_15` | float32 | 1 si retard au départ ≥ 15 min, sinon 0 | 0/1 | BTS | exclue | fuite | 0.0 |  |
| `taxi_out_min` | float32 | Temps de roulage entre la porte et le décollage | min | BTS | exclue | fuite | 0.0 |  |
| `wheels_off_hhmm` | Int16 | Heure de décollage réelle | hhmm, heure locale | BTS | exclue | fuite | 0.0 |  |
| `wheels_on_hhmm` | Int16 | Heure d'atterrissage réelle | hhmm, heure locale | BTS | exclue | fuite | 0.0 |  |
| `taxi_in_min` | float32 | Temps de roulage entre l'atterrissage et la porte | min | BTS | exclue | fuite | 0.0 |  |
| `sched_arr_hhmm` | Int16 | Heure d'arrivée prévue | hhmm, heure locale de l'arrivée | BTS | explicative |  | 0.0 |  |
| `arr_hhmm` | Int16 | Heure d'arrivée réelle (porte) | hhmm, heure locale de l'arrivée | BTS | exclue | fuite | 0.0 |  |
| `arr_delay_min` | float32 | Retard à l'arrivée (négatif = en avance) | min | BTS | exclue | fuite | 0.0 | Sert uniquement à calculer class |
| `arr_delayed_15` | float32 | 1 si retard à l'arrivée ≥ 15 min, sinon 0 (indicateur officiel BTS) | 0/1 | BTS | exclue | fuite | 0.0 | Identique à class |
| `cancelled` | bool | Vol annulé | booléen | BTS | exclue | fuite | 0.0 | Toujours False (vols annulés retirés, notebook 01 §2.2) |
| `cancellation_code` | category | Motif d'annulation (A compagnie, B météo, C NAS, D sûreté) | code | BTS | exclue | fuite | 100.0 | Toujours vide (vols annulés retirés) |
| `diverted` | bool | Vol dévié vers un autre aéroport | booléen | BTS | exclue | fuite | 0.0 | Toujours False (vols déviés retirés) |
| `sched_elapsed_min` | float32 | Durée de vol prévue (porte à porte) | min | BTS | explicative |  | 0.0 |  |
| `actual_elapsed_min` | float32 | Durée de vol réelle (porte à porte) | min | BTS | exclue | fuite | 0.0 |  |
| `air_time_min` | float32 | Temps de vol réel (décollage à atterrissage) | min | BTS | exclue | fuite | 0.0 |  |
| `distance_mi` | float32 | Distance entre les deux aéroports | miles | BTS | explicative |  | 0.0 | 1 mile = 1,609 km |
| `delay_carrier_min` | float32 | Part du retard due à la compagnie | min | BTS | exclue | fuite | 77.15 | Renseignée seulement si retard à l'arrivée ≥ 15 min |
| `delay_weather_min` | float32 | Part du retard due à une météo extrême | min | BTS | exclue | fuite | 77.15 | Renseignée seulement si retard à l'arrivée ≥ 15 min |
| `delay_nas_min` | float32 | Part du retard due au système aérien national (contrôle aérien, trafic…) | min | BTS | exclue | fuite | 77.15 | Renseignée seulement si retard à l'arrivée ≥ 15 min |
| `delay_security_min` | float32 | Part du retard due à la sûreté | min | BTS | exclue | fuite | 77.15 | Renseignée seulement si retard à l'arrivée ≥ 15 min |
| `delay_late_aircraft_min` | float32 | Part du retard due à l'arrivée tardive de l'avion (vol précédent) | min | BTS | exclue | fuite | 77.15 | Renseignée seulement si retard à l'arrivée ≥ 15 min |
| `year` | int16 | Année du vol | année | BTS (dérivée de flight_date) | explicative |  | 0.0 | Ajoutée dans le notebook 01 |
| `month` | int8 | Mois du vol (1 à 12) | mois | BTS (dérivée de flight_date) | explicative |  | 0.0 | Ajoutée dans le notebook 01 ; strate de l'échantillonnage |
| `class` | int8 | 1 si retard à l'arrivée ≥ 15 min (définition officielle BTS/FAA), sinon 0 | 0/1 | BTS (calculée à partir de arr_delay_min) | cible |  | 0.0 | ≈ 22,8 % de 1 (classes déséquilibrées) |

## Météo (Open-Meteo)

Les mêmes 8 variables pour l'aéroport de départ (`dep_`) et d'arrivée (`arr_`). Aucune valeur manquante (notebook 01 §5.1).

| Colonne | Type | Description | Unité | Source | Rôle | Motif d'exclusion | Manquants (%) | Remarque |
|---|---|---|---|---|---|---|---|---|
| `dep_temperature_2m_mean` | float32 | Température moyenne de l'air à 2 m, aéroport de départ, journée locale du vol | °C | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `dep_temperature_2m_min` | float32 | Température minimale de l'air à 2 m, aéroport de départ, journée locale du vol | °C | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `dep_temperature_2m_max` | float32 | Température maximale de l'air à 2 m, aéroport de départ, journée locale du vol | °C | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `dep_precipitation_sum` | float32 | Cumul des précipitations (pluie + neige en équivalent eau), aéroport de départ, journée locale du vol | mm | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `dep_snowfall_sum` | float32 | Cumul de neige fraîche, aéroport de départ, journée locale du vol | cm | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `dep_wind_speed_10m_max` | float32 | Vitesse maximale du vent à 10 m, aéroport de départ, journée locale du vol | km/h | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `dep_wind_direction_10m_dominant` | float32 | Direction dominante du vent à 10 m (0 = nord, 90 = est), aéroport de départ, journée locale du vol | degrés | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `dep_pressure_msl_mean` | float32 | Pression moyenne au niveau de la mer, aéroport de départ, journée locale du vol | hPa | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_temperature_2m_mean` | float32 | Température moyenne de l'air à 2 m, aéroport de arrivée, journée locale du vol | °C | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_temperature_2m_min` | float32 | Température minimale de l'air à 2 m, aéroport de arrivée, journée locale du vol | °C | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_temperature_2m_max` | float32 | Température maximale de l'air à 2 m, aéroport de arrivée, journée locale du vol | °C | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_precipitation_sum` | float32 | Cumul des précipitations (pluie + neige en équivalent eau), aéroport de arrivée, journée locale du vol | mm | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_snowfall_sum` | float32 | Cumul de neige fraîche, aéroport de arrivée, journée locale du vol | cm | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_wind_speed_10m_max` | float32 | Vitesse maximale du vent à 10 m, aéroport de arrivée, journée locale du vol | km/h | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_wind_direction_10m_dominant` | float32 | Direction dominante du vent à 10 m (0 = nord, 90 = est), aéroport de arrivée, journée locale du vol | degrés | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
| `arr_pressure_msl_mean` | float32 | Pression moyenne au niveau de la mer, aéroport de arrivée, journée locale du vol | hPa | Open-Meteo | explicative |  | 0.0 | Météo observée du jour, utilisée comme approximation de la prévision (limite, decisions-donnees.md §5) |
