# Prévision des retards de vols — Projet Data Mining (CRISP-DM)

Module Machine Learning & Data Mining · Ingénieur Informatique GL · 4ème année · S1 · Équipe de 6

**Objectif** : prédire, **avant le départ**, si un vol arrivera **en retard** (`class = 1` : retard à l'arrivée ≥ 15 min) ou **à l'heure** (`class = 0`), puis exposer le modèle via une API et une interface Streamlit.

| Livrable | Contenu | Phases CRISP-DM | Date de remise |
|---|---|---|---|
| 1 | Sujet, données, préparation, analyse descriptive, visualisation, clustering | 1, 2, 3 | 17 décembre 2026 |
| 2 | Modèles de prédiction, choix justifié du modèle final, application | 4, 5, 6 | 23 janvier 2027 |

Le cahier des charges complet se trouve dans [docs/](docs/).

## Données

> **Choix des données : lire [docs/decisions-donnees.md](docs/decisions-donnees.md)** (comparaison, expériences, décisions).

- Vols : [US Flight Delays & On-Time Performance 2022-2026](https://www.kaggle.com/datasets/teddybrown414/us-flight-delays-and-on-time-performance-2022-2026) (Kaggle, BTS, CC0), années **2025 + 2026** (jan. 2025 → août 2026).
- Météo : [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (CC BY 4.0), journalière, aéroports de départ et d'arrivée.
- Cible `class` : `1` si retard à l'arrivée **≥ 15 min** (définition officielle BTS/FAA), sinon `0`.

### Fichiers partagés (`data/sample/`)

| Fichier | Contenu | Pour qui |
|---|---|---|
| `flights_sample_meteo.parquet` | 400 000 vols (échantillon stratifié par mois) + météo du jour au départ (`dep_*`) et à l'arrivée (`arr_*`) | **tout le monde** : point de départ de M2 → M5 |
| `meteo_daily.parquet` | météo journalière complète : 358 aéroports × 608 jours (01/2025 → 08/2026) | analyses météo (M3), clustering (M6), application (livrable 2) |

Produits par `notebooks/01_collecte.ipynb` ; la météo est téléchargée par `python -m src.meteo` (voir le notebook, partie 4).

**Dictionnaire des données** : [docs/dictionnaire_donnees.md](docs/dictionnaire_donnees.md) (lisible) et [docs/dictionnaire_donnees.csv](docs/dictionnaire_donnees.csv) (à charger avec pandas) : type, description, unité, source et rôle de chaque colonne (cible / explicative / exclue, avec la liste des colonnes à exclure pour fuite de données).

## Structure du dépôt

```
DM-PROJECT/
├── data/
│   ├── raw/          # fichiers Kaggle bruts (non versionnés)
│   ├── processed/    # fichiers intermédiaires (non versionnés)
│   └── sample/       # échantillon final partagé avec l'équipe (.parquet)
├── docs/             # cahier des charges
├── notebooks/        # un notebook par étape (01_collecte, 02_exploration, ...)
├── src/              # fonctions réutilisables (config, prétraitement, métriques)
├── models/           # pipeline final (.joblib)
├── app/              # api.py et app_streamlit.py
├── tests/            # tests pytest (pipeline de prétraitement, variables créées)
├── reports/
│   ├── figures/      # figures exportées par les notebooks
│   ├── tables/       # tableaux (.csv) exportés par les notebooks, repris dans le rapport
│   └── latex/        # rapport LaTeX (une section par membre)
├── requirements.txt
└── README.md
```

## Installation

Les versions de `requirements.txt` sont figées pour **Python 3.14**. Sous Windows, si plusieurs versions de Python sont installées, créer l'environnement avec `py -3.14 -m venv .venv`.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Accès Kaggle

Chaque membre utilise **son propre** jeton API Kaggle (kaggle.com → Settings → API → *Generate New Token*) :

- placer le jeton dans `~/.kaggle/access_token` (Windows : `C:\Users\<vous>\.kaggle\access_token`),
- ou définir la variable d'environnement `KAGGLE_API_TOKEN`.

⚠️ Ne jamais versionner un jeton ou un fichier `kaggle.json` (déjà exclus par `.gitignore`).

## Exécution

Les notebooks s'exécutent **dans l'ordre de leur numéro** depuis le dossier `notebooks/`. Les constantes communes (`RANDOM_STATE = 42`, chemins, cible) sont définies dans [src/config.py](src/config.py).

| Ordre | Notebook | Responsable | Entrée | Sorties principales |
|---|---|---|---|---|
| 1 | `01_collecte` | M1 | téléchargement Kaggle + API Open-Meteo (**jeton Kaggle requis**, voir ci-dessus) | `data/sample/*.parquet`, `docs/dictionnaire_donnees.*`, `reports/tables/collecte_*` |
| 2 | `02_exploration` | M2 | `data/sample/flights_sample_meteo.parquet` | `reports/tables/exploration_*`, `reports/figures/exploration_*` |
| 3 | `03_visualisation` | M3 | idem | `reports/tables/visualisation/`, `reports/figures/visualisation/` |
| 4 | `04_nettoyage` | M4 | idem | `data/processed/flights_cleaned_m4.parquet` (non versionné), `reports/tables/nettoyage_*` (dont le journal des transformations et le test anti-fuite) |
| 5 | `05_features` | M5 | sortie de `04_nettoyage` (sinon l'échantillon) | `models/preprocessing_pipeline.joblib`, `reports/tables/features_*` |
| 6 | `06_clustering` | M6 | `data/sample/flights_sample_meteo.parquet` | `reports/figures/clustering/`, `reports/tables/clustering/` (dont `clustering_aeroports_mapping.csv` : aéroport → cluster, appris sur le train) |

L'échantillon de `data/sample/` étant versionné, **les notebooks 02 à 06 se relancent sans jeton Kaggle** ; seul `01_collecte` nécessite le téléchargement des données brutes. Lancer `04_nettoyage` avant `05_features` : le fichier nettoyé de `data/processed/` n'est pas versionné.

Pour tout relancer de bout en bout sans ouvrir Jupyter (depuis `notebooks/`, environnement activé) :

```bash
jupyter nbconvert --to notebook --execute --inplace 02_exploration.ipynb 03_visualisation.ipynb 04_nettoyage.ipynb 05_features.ipynb 06_clustering.ipynb
```

### Tests

Depuis la racine du dépôt :

```bash
pytest -q tests
```

## Rapport

Le rapport est rédigé en LaTeX dans [reports/latex/](reports/latex/). Chaque membre édite **uniquement** ses fichiers dans `reports/latex/sections/` ; M6 assemble via `main.tex`.

```bash
cd reports/latex
latexmk -pdf main.tex
```

Les références sont dans [reports/latex/references.bib](reports/latex/references.bib) (citer avec `\cite{clé}`). La bibliographie utilise `biblatex` + **biber** : `latexmk` lance biber automatiquement ; si votre éditeur compile avec BibTeX, la bibliographie reste vide.

## Règles communes

- `random_state = 42` partout ; même découpage train/test stratifié pour tous les modèles.
- Une branche par membre (`m1` … `m6`), *pull request* relue par un autre membre avant fusion dans `main`.
- Commits fréquents (preuve de contribution).
- Tout code généré par IA est lu, testé et compris avant d'être intégré.
