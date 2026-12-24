# Prévision des retards de vols — Projet Data Mining (CRISP-DM)

**Objectif** : prédire, **avant le départ**, si un vol arrivera **en retard** (`class = 1` : retard à l'arrivée ≥ 15 min) ou **à l'heure** (`class = 0`), puis exposer le modèle via une API et une interface Streamlit.

| Livrable | Contenu | Phases CRISP-DM | Date de remise |
|---|---|---|---|
| 1 | Sujet, données, préparation, analyse descriptive, visualisation, clustering | 1, 2, 3 | 17 décembre 2026 |
| 2 | Modèles de prédiction, choix justifié du modèle final, application | 4, 5, 6 | 23 janvier 2027 |

## Livrable 2 — Par où commencer ?

**[Lire le guide de travail de l'équipe](docs/guide-livrable-2.md)** pour retrouver les missions de M1 à M6, les résultats à transmettre et les vérifications avant la remise. Il remplace le cadrage initial, désormais archivé.

Le [protocole de modélisation](docs/protocole-modelisation.md) fixe les données, les cinq mois de validation et le test final. Pour essayer un modèle, reprendre [l'exemple de code](#réutiliser-le-protocole-de-m1-dans-un-autre-modèle). Pour reproduire les références, [lancer directement le notebook 07](#reproduire-les-résultats-de-m1). Les deux utilisent les fichiers du dépôt, sans téléchargement Kaggle.

## Données

> **Choix des données : lire [docs/decisions-donnees.md](docs/decisions-donnees.md)** (comparaison, expériences, décisions).

- Vols : [US Flight Delays & On-Time Performance 2022-2026](https://www.kaggle.com/datasets/teddybrown414/us-flight-delays-and-on-time-performance-2022-2026) (Kaggle, BTS, CC0), années **2025 + 2026** (jan. 2025 → août 2026).
- Météo : [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (CC BY 4.0), journalière, aéroports de départ et d'arrivée.
- Cible `class` : `1` si retard à l'arrivée **≥ 15 min** (définition officielle BTS/FAA), sinon `0`.

### Fichiers partagés (`data/sample/`)

| Fichier | Contenu | Pour qui |
|---|---|---|
| `flights_sample_meteo.parquet` | 400 000 vols (échantillon stratifié par mois) + météo du jour au départ (`dep_*`) et à l'arrivée (`arr_*`) | Échantillon commun aux deux livrables |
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
├── docs/             # guide du livrable 2, protocole, décisions et dictionnaire
├── notebooks/        # un notebook par étape (01_collecte, 02_exploration, ...)
├── src/              # fonctions réutilisables (config, prétraitement, métriques)
├── models/           # prétraitement du livrable 1 et futur pipeline final
├── app/              # API et interface Streamlit à développer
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

### Reconstruire l'échantillon avec le notebook 01 (facultatif)

Pour récupérer les fichiers bruts via l'API Kaggle, créer un jeton personnel (kaggle.com → Settings → API → *Generate New Token*). Le placer dans `~/.kaggle/access_token` ou définir la variable d'environnement `KAGGLE_API_TOKEN`.

⚠️ Ne jamais versionner un jeton ou un fichier `kaggle.json` (déjà exclus par `.gitignore`).

1. Télécharger les fichiers Kaggle et placer `flights_2025.parquet`, `flights_2026.parquet`, `airports.csv` et `carriers.csv` dans `data/raw/B_teddybrown/out/`.
2. Exécuter les parties 1 à 3 du [notebook 01](notebooks/01_collecte.ipynb) pour produire `data/processed/flights_sample.parquet`.
3. Depuis la racine, exécuter `python -m src.meteo` pour récupérer la météo manquante. Reprendre ensuite le notebook à la partie 4 pour vérifier les données et effectuer la jointure.

## Livrable 1 — Exécution

La numérotation indique l'ordre de lecture. Depuis `notebooks/`, les notebooks 02, 03, 04 et 06 peuvent chacun démarrer avec l'échantillon versionné. Exécuter 04 avant 05 pour inclure le nettoyage de M4. Les constantes communes (`RANDOM_STATE = 42`, chemins, cible) sont définies dans [src/config.py](src/config.py).

| Ordre | Notebook | Responsable | Entrée | Sorties principales |
|---|---|---|---|---|
| 1 | `01_collecte` | M1 | fichiers bruts Kaggle et cache météo Open-Meteo | `data/sample/*.parquet`, `reports/tables/collecte_*` |
| 2 | `02_exploration` | M2 | échantillon partagé et dictionnaire CSV | `reports/tables/exploration_*`, `reports/figures/exploration_*` |
| 3 | `03_visualisation` | M3 | échantillon partagé | `reports/tables/visualisation/`, `reports/figures/visualisation/` |
| 4 | `04_nettoyage` | M4 | échantillon partagé et deux tableaux versionnés pour les figures ([valeurs manquantes](reports/tables/nettoyage_manquants_avant_complete.csv), [lignes](reports/tables/nettoyage_comparaison_lignes.csv)) | `data/processed/flights_cleaned_m4.parquet` (non versionné), `reports/tables/nettoyage_*` (dont le journal des transformations et le test anti-fuite) |
| 5 | `05_features` | M5 | sortie de `04_nettoyage` (sinon l'échantillon) et dictionnaire CSV | `models/preprocessing_pipeline.joblib`, `reports/tables/features_*` |
| 6 | `06_clustering` | M6 | `data/sample/flights_sample_meteo.parquet` | `reports/figures/clustering/`, `reports/tables/clustering/` (dont `clustering_aeroports_mapping.csv` : aéroport → cluster, appris sur le train) |

Pour relancer les notebooks 02 à 06 sans jeton Kaggle, exécuter cette commande depuis `notebooks/` avec l'environnement activé.

```bash
python -m nbconvert --to notebook --execute --inplace 02_exploration.ipynb 03_visualisation.ipynb 04_nettoyage.ipynb 05_features.ipynb 06_clustering.ipynb
```

## Livrable 2 — L'heure de départ suffit-elle à repérer les retards ?

Le [notebook 07](notebooks/07_modeles_de_reference.ipynb) compare la régression logistique
pondérée et Bayes naïf gaussien à deux références. La première prédit toujours une arrivée
à l'heure. La seconde classe les vols selon le taux de retard historique de leur heure de départ prévue.

Sur les cinq mois de validation, la régression repère **11 629 retards** avec 35 967 alertes.
Pour le même nombre d'alertes chaque mois, la règle horaire en repère environ **10 147**
en moyenne si les ex æquo sont départagés au hasard. Le [détail mensuel](reports/tables/modeles/alertes_egales.csv)
montre un gain estimé de 1 482 retards (+14,6 %). La régression émet aussi 24 338 fausses alertes.

### Reproduire les résultats de M1

Après installation, lancer les commandes suivantes depuis la racine avec l'environnement activé.
Le notebook utilise directement l'échantillon partagé et la
[sélection de 2025](reports/tables/modeles/selection_2025.csv). Les deux fichiers sont versionnés.
On peut donc exécuter le notebook sans jeton Kaggle et sans relancer les notebooks 01 à 06.

```bash
python -m pytest -q tests
cd notebooks
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 07_modeles_de_reference.ipynb
cd ..
```

### Quelles variables utiliser ?

Pour entraîner un modèle du livrable 2, utiliser `build_l2_pipeline` comme dans l'exemple ci-dessous.
Le pipeline lit les 24 variables retenues dans le tableau versionné. Il n'y a rien à recalculer.

| Fichier | Rôle |
|---|---|
| [`05_features.ipynb`](notebooks/05_features.ipynb) | Présente l'expérience du livrable 1 et ses 25 variables retenues sur le découpage aléatoire. |
| [`src/features.py`](src/features.py) | Crée et encode les variables. Ses listes par défaut reproduisent le livrable 1. |
| [`src/feature_selection.py`](src/feature_selection.py) | Évalue les 38 candidates et applique les mêmes règles de sélection aux deux expériences. |
| [`src/preprocessing.py`](src/preprocessing.py) | Construit le pipeline du livrable 2 avec la sélection sur 2025 et le modèle choisi. |

Pour **reproduire la sélection de 2025**, la commande facultative `python -m src.feature_selection`
s'exécute depuis la racine. Elle remplace [`selection_2025.csv`](reports/tables/modeles/selection_2025.csv)
avec les scores calculés sur 100 000 vols de 2025.

### Réutiliser le protocole de M1 dans un autre modèle

Exemple exécutable à la racine. Dans un notebook ouvert depuis `notebooks/`, ajouter
la racine au chemin Python comme dans la première cellule de code du notebook 07.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from src.config import RANDOM_STATE
from src.preprocessing import build_l2_pipeline, load_l2_dataset
from src.splitting import chronological_split, temporal_cv

X_dev, X_test, y_dev, y_test = chronological_split(load_l2_dataset())
folds = temporal_cv(X_dev)
model = LogisticRegression(
    solver="lbfgs", alpha=1.0, class_weight="balanced",
    max_iter=1000, random_state=RANDOM_STATE,
)
scores = cross_validate(
    build_l2_pipeline(model), X_dev, y_dev, cv=folds,
    scoring=["average_precision", "roc_auc"], error_score="raise",
)
print(scores["test_average_precision"].mean(), scores["test_roc_auc"].mean())
```

Les clés `test_*` de `cross_validate` désignent les **mois de validation**. Le code ci-dessus
doit donner environ 0,3561 et 0,6672. Les 62 723 vols de juin à août 2026 restent réservés
au test final après choix du modèle et du seuil. Le raisonnement et les limites de la météo
journalière observée figurent dans le [protocole](docs/protocole-modelisation.md).

- Les indices de chaque pli sont des positions dans `X_dev` et `y_dev`. Utiliser `.iloc`.
- Passer les 24 colonnes brutes au pipeline. Il apprend les bornes, les fréquences et les transformations à chaque ajustement. Les paramètres du classifieur prennent le préfixe `clf__` dans une recherche sur grille.
- Le pipeline de prétraitement non ajusté du notebook 05 et les clusters du notebook 06 restent propres aux analyses exploratoires.
- M2 peut reprendre les colonnes de [validation_plis.csv](reports/tables/modeles/validation_plis.csv) et la [règle horaire](src/benchmarks.py) pour l'évaluation commune. M5 dispose de la [synthèse](reports/tables/modeles/synthese.csv), des [erreurs par groupe](reports/tables/modeles/erreurs.csv), des [coefficients](reports/tables/modeles/coefficients.csv) et des [figures](reports/figures/modeles/). Les temps dépendent de la machine.

## Rapport

Le rapport est rédigé en LaTeX dans [reports/latex/](reports/latex/). Chaque membre édite ses fichiers dans `reports/latex/sections/`. M6 a assemblé le livrable 1. M1 intègre les contributions du livrable 2 dans `main.tex`.

```bash
cd reports/latex
latexmk -pdf main.tex
```

Les références sont dans [reports/latex/references.bib](reports/latex/references.bib) (citer avec `\cite{clé}`). La bibliographie utilise `biblatex` + **biber** : `latexmk` lance biber automatiquement ; si votre éditeur compile avec BibTeX, la bibliographie reste vide.

Si `latexmk` est indisponible, compiler depuis `reports/latex/` avec `pdflatex main.tex`,
puis `biber main`, puis deux passages de `pdflatex main.tex`.

## Règles communes

- Graine 42 pour les tirages aléatoires. En modélisation, les cinq plis mensuels croissants et le test d'été sont communs à tous les modèles.
- Une branche par membre (`m1` … `m6`), *pull request* relue par un autre membre avant fusion dans `main`.
- Commits fréquents (preuve de contribution).
- Tout code généré par IA est lu, testé et compris avant d'être intégré.

## Historique

Le [cadrage initial](docs/archive/cadrage-initial.pdf) conserve les hypothèses de départ. Ses choix de données, son découpage aléatoire et sa répartition des tâches sont obsolètes pour le livrable 2.
