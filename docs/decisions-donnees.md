# Choix des données — décisions et justification

*Rédigé par M1 · 10 décembre 2026 · à lire par toute l'équipe avant de commencer sa partie.*

> **En bref** : on **n'utilise pas** le dataset « US 2023 Civil Flights » (bordanova) proposé dans le document initial.
> On utilise le dataset **US Flight Delays & On-Time Performance 2022-2026**, années **2025 + 2026** (jan. 2025 → août 2026),
> enrichi avec la **météo Open-Meteo** des aéroports de départ et d'arrivée. Pas de caractéristiques des avions.
> **Mise à jour du 23 décembre 2026.** L'échantillon est versionné. Le [protocole du livrable 2](protocole-modelisation.md) fixe le calendrier de validation et de test.

---

## 1. Les deux datasets comparés

| | **A — bordanova (2023)** | **B — teddybrown414 (2022-2026)** ✅ retenu |
|---|---|---|
| Lien | https://www.kaggle.com/datasets/bordanova/2023-us-civil-flights-delay-meteo-and-aircraft | https://www.kaggle.com/datasets/teddybrown414/us-flight-delays-and-on-time-performance-2022-2026 |
| Source | BTS (vols) + Meteostat (météo) | BTS *Reporting Carrier On-Time Performance* (données officielles brutes) |
| Volume | 6,7 M vols (2023), 1 CSV de 1,15 Go | 32,4 M vols, 1 fichier Parquet par année (~200 Mo) |
| Licence | CC0 | CC0 (domaine public, données fédérales US) |

**Constat clé** : A est une **version dérivée et appauvrie** des mêmes données BTS que B. Sur 2023, les deux contiennent exactement les mêmes 6 743 404 vols et nous avons vérifié que les retards sont **identiques à 100 %** sur 6,28 M vols appariés. La vraie question n'était donc pas « quelle source » mais « quelles colonnes ».

### Colonnes disponibles avant le départ

| Information | A | B |
|---|---|---|
| Heure de départ **prévue** | ❌ 4 créneaux seulement (Morning/Afternoon/Evening/Night) | ✅ exacte (`sched_dep_hhmm`) |
| Heure d'arrivée prévue | ❌ | ✅ `sched_arr_hhmm` |
| Durée **prévue** | ❌ (seulement la durée réelle = fuite) | ✅ `sched_elapsed_min` |
| Distance | ❌ 3 catégories, mal étiquetées | ✅ `distance_mi` |
| N° de vol, codes aéroports BTS, États | ❌ | ✅ |
| Météo | ✅ incluse | ❌ → **à ajouter** (Open-Meteo) |
| Constructeur / modèle / âge de l'avion | ✅ | ❌ (seulement `tail_number`) |

### Qualité des données

| Vérification | A | B (2026) |
|---|---|---|
| Étiquettes erronées | `Distance_type` = « Short Haul >1500Mi » pour des vols de ~2 h ; `Dep_Delay_Type` « Low <5min » pour des retards jusqu'à 15 min | aucune |
| Valeurs manquantes | causes de retard codées 0 au lieu de vide | causes vides quand pas de retard (honnête) |
| Doublons complets | 31 | 0 |
| Heures invalides | — | 0 |

---

## 2. Expériences réalisées (preuves)

Modèle identique partout : `HistGradientBoostingClassifier`, échantillon de 400 000 vols, `random_state = 42`.
Métriques : AUC-ROC et AUC-PR (classe « retard »).

> *Note (10/12/2026)* : ces expériences ont été menées avec une cible « retard > 15 min ». L'équipe a ensuite
> adopté la règle officielle BTS/FAA « ≥ 15 min » (section 3). Seuls 0,69 % des vols changent de classe :
> les comparaisons et conclusions ci-dessous restent valables. Les taux de retard cités ici (calculés avec « > 15 »)
> sont légèrement inférieurs aux taux définitifs (22,3 % en 2025, 23,6 % en 2026).

### E1 — Qu'apportent la météo, l'avion et les colonnes précises ? (données 2023, split aléatoire 80/20)

| Variables | AUC | AUC-PR |
|---|---|---|
| Colonnes grossières de A (créneau, catégorie de distance) | 0,694 | 0,377 |
| Dataset A complet (+ météo + avion) | 0,720 | 0,415 |
| Colonnes précises de B | 0,701 | 0,384 |
| B + avion | 0,701 | 0,385 |
| **B + météo départ et arrivée** | **0,727** | **0,423** |
| B + météo + avion | 0,728 | 0,423 |
| B + météo départ seulement | 0,717 | 0,412 |

**Conclusions** :
- La **météo est le gain le plus important** (+0,026 AUC, +0,04 AUC-PR). La météo à l'**arrivée** apporte +0,009 en plus du départ → on prend les deux.
- Les **caractéristiques de l'avion n'apportent rien** (+0,0005 AUC = bruit) → on ne les ajoute pas.
- Les colonnes précises de B (+0,007 AUC) font mieux que les colonnes grossières de A, et **B + météo bat A complet**.

### E2 — Faut-il combiner 2025 et 2026 ?

Comparaison des deux années :
- Taux de retard : **21,6 % (2025)** vs **22,9 % (2026)**.
- Parts des compagnies quasi identiques. Seules différences : Hawaiian (HA) disparaît en 2026 (fusion avec Alaska), Spirit (NK) passe de 2,8 % à 0,9 %.
- Même saisonnalité : été le pire (juin-juillet ≈ 27-28 %), **décembre à 26 %**. 2026 s'arrête en août : il lui manque septembre à décembre.

Test « réaliste » : prédire l'avenir → entraînement sur le passé, test sur **2026 juin-août** (100 000 vols).

| Entraînement | Mois couverts | AUC | AUC-PR |
|---|---|---|---|
| 2026 janv.-mai (320 k) | 5 mois, **sans été** | 0,675 | 0,409 |
| 2025 complet (320 k) | 12 mois, avec un été | 0,688 | 0,410 |
| 2025 + 2026 janv.-mai (320 k) | 17 mois | 0,689 | 0,413 |
| **2025 + 2026 janv.-mai (640 k)** | 17 mois | **0,693** | **0,415** |

**Conclusions** :
- Ajouter 2025 aide (+0,014 AUC), surtout parce que cela **couvre les saisons manquantes**. 2025 seul ne bat que « 2026 janv.-mai » (qui n'a pas d'été), pas la combinaison.
- Doubler le volume n'apporte presque rien (+0,004) : **la couverture des saisons compte plus que le nombre de lignes**. Un échantillon de 400 000 vols suffit.
- 2026 reste indispensable : c'est l'état **actuel** du trafic (compagnies, routes).

---

## 3. Décisions

| Sujet | Décision |
|---|---|
| Dataset | B, fichiers `flights_2025.parquet` + `flights_2026.parquet` + `airports.csv` + `carriers.csv` |
| Période | 1ᵉʳ janvier 2025 → 31 août 2026 (20 mois, ≈ 11,5 M vols exploitables) |
| Filtrage | suppression des vols annulés (`cancelled`) et déviés (`diverted`) |
| Échantillon | 400 000 vols, `random_state = 42`, colonne `year` conservée ; vérifier que le taux de retard est conservé par année et par mois |
| Cible `class` | `1` si `arr_delay_min >= 15`, sinon `0` : **définition officielle BTS/FAA** (un vol est à l'heure s'il arrive moins de 15 min après l'heure prévue). Identique à la colonne BTS `arr_delayed_15` (vérifié sur les 11,5 M vols). Le document de cadrage proposait « > 15 » ; l'écart ne concerne que les 78 925 vols (0,69 %) arrivés exactement 15 min en retard. Taux de retard : 22,3 % (2025), 23,6 % (2026), 22,8 % au total |
| Météo | Open-Meteo (API historique : https://open-meteo.com/en/docs/historical-weather-api), données **journalières** pour l'aéroport de **départ** (`dep_*`) et d'**arrivée** (`arr_*`) : température moy./min./max., précipitations, neige, vent (vitesse, direction), pression. Coordonnées tirées de `airports.csv` (356/358 aéroports). Licence CC BY 4.0 → citer Open-Meteo |
| Avion | **non inclus** (aucun gain mesuré) |
| Variables exploitables | date (mois, jour de semaine…), compagnie, aéroports départ/arrivée, heures prévues, durée prévue, distance, météo |

### Colonnes de B à exclure (fuite de données — pour M4)

Connues seulement pendant ou après le vol :
`dep_hhmm`, `dep_delay_min`, `dep_delayed_15`, `taxi_out_min`, `wheels_off_hhmm`, `wheels_on_hhmm`, `taxi_in_min`, `arr_hhmm`, `arr_delay_min` (sert seulement à créer la cible), `arr_delayed_15`, `actual_elapsed_min`, `air_time_min`, `delay_carrier_min`, `delay_weather_min`, `delay_nas_min`, `delay_security_min`, `delay_late_aircraft_min`, `cancelled`, `diverted`, `cancellation_code`.
Identifiant quasi unique (risque de surapprentissage) : `tail_number`. Redondants : `origin_airport_id`/`dest_airport_id` (doublons de `origin`/`dest`), `origin_city`, `dest_city`.

---

## 4. ⚠️ Point d'attention pour l'évaluation (M2, M5 — livrable 2)

Sur 2026 seul, un **split aléatoire** 80/20 donne AUC = **0,722**, mais un test sur les **mois futurs** ne donne que **0,675**.

**Pourquoi** : les vols d'une même journée partagent leurs retards (orage, problème de contrôle aérien). Avec un split aléatoire, le modèle voit des vols d'une journée dans le train et d'autres de la même journée dans le test ; « mois + jour du mois » identifie la date, donc il apprend « ce jour-là était mauvais », ce qu'on ne peut pas savoir à l'avance. **Les scores en split aléatoire sont optimistes.**

**Décision du livrable 2.** Chaque mois de janvier à mai 2026 est prédit à partir des vols antérieurs. Juin à août 2026 forment le test final. Le découpage aléatoire reste celui des contrôles exploratoires du livrable 1.

---

## 5. Limites à mentionner dans le rapport

- La météo **observée** du jour représente la **prévision** disponible avant le départ. Les cumuls et les maxima peuvent inclure un épisode survenu après le départ. L'écart de performance avec de véritables prévisions reste à mesurer.
- Données limitées aux compagnies américaines soumises au reporting BTS et aux vols intérieurs.
- Le retard reste en partie aléatoire : un AUC autour de 0,70-0,75 est normal pour ce problème.

---

## 6. Calendrier initial du livrable 1 (archive)

| Qui | Quoi |
|---|---|
| M1 | Télécharger 2025 + 2026, filtrer, échantillonner, récupérer et joindre la météo Open-Meteo, dictionnaire des données, sections 1-3 du rapport → **prévient M2 dès que l'échantillon est disponible** |
| M2 → M6 | En attendant : préparer son notebook à partir des noms de colonnes ci-dessus (section 1 et 3) |
| Équipe | Trancher le protocole d'évaluation (section 4) avant le livrable 2 |
