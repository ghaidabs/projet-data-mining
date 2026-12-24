# Livrable 2 — Guide de travail de l'équipe

**Prévision des retards de vols · Remise le 23 janvier 2027 · CRISP-DM, phases 4 à 6**

Nous voulons repérer avant le départ les vols qui arriveront avec **au moins 15 minutes de retard**. Pour la remise, il faut pouvoir expliquer quel modèle nous avons choisi, combien de retards il détecte, combien de fausses alertes il produit et comment utiliser l'application.

Ce guide remplace le cadrage initial pour l'organisation de l'équipe. Le [protocole de modélisation](protocole-modelisation.md) fixe les règles de comparaison. Le [README](../README.md) explique comment installer le projet, lancer les notebooks et compiler le rapport.

## 1. Par où commencer ?

| Si vous travaillez sur… | Première action | Résultat attendu |
|---|---|---|
| Les modèles (M2, M3, M4) | Reprendre l'[exemple du README](../README.md#réutiliser-le-protocole-de-m1-dans-un-autre-modèle) et remplacer le classifieur | Cinq résultats mensuels par modèle |
| La comparaison (M5) | Lire les [résultats de M1](../reports/tables/modeles/validation_plis.csv) et reproduire la [synthèse](../reports/tables/modeles/synthese.csv) | Un comparatif prêt à accueillir les autres modèles |
| L'application (M6) | Examiner les entrées du [pipeline](../src/features.py) et préparer un exemple de vol | Un formulaire et une requête de prédiction testables avant le choix final |
| Le rapport et l'oral (M1) | Vérifier les chapitres 9 et 10 et préparer le fil de la démonstration | Une explication commune de l'objectif, du protocole et des références |

### Ce qui est déjà disponible

Les notebooks 01 à 06 documentent le premier livrable. Le [notebook 07](../notebooks/07_modeles_de_reference.ipynb) démarre directement avec l'[échantillon de 400 000 vols](../data/sample/flights_sample_meteo.parquet) de janvier 2025 à août 2026 et la [sélection de variables calculée sur 2025](../reports/tables/modeles/selection_2025.csv). Ces fichiers sont dans le dépôt. On peut commencer sans jeton Kaggle et sans relancer les six premières étapes.

Le notebook 07 compare deux règles simples (« toujours à l'heure » et « heure de départ seule ») à la régression logistique pondérée et à Bayes naïf gaussien. À nombre d'alertes égal, le gain estimé de la régression sur la règle horaire atteint [1 482 retards supplémentaires détectés](../reports/tables/modeles/alertes_egales.csv) sur les cinq mois de validation. C'est un premier repère pour juger ce qu'apportent les modèles suivants.

Le découpage aléatoire, le fichier nettoyé du notebook 04, le pipeline enregistré par le 05 et les groupes du 06 restent propres à l'exploration. Le [prétraitement commun](../src/preprocessing.py) reprend les transformations utiles et les ajuste sur l'historique disponible à chaque étape.

## 2. Répartition proposée

Chaque membre rédige sa contribution au rapport et prépare une explication de ses choix. Les tâches ci-dessous répartissent le travail restant. Les noms de fichiers à créer sont des suggestions pour faciliter l'intégration.

### M1 — Protocole, modèles de référence et coordination

- **Déjà disponible.** Découpage chronologique, préparation commune, notebook 07, résultats de référence et chapitres 9 et 10. M2 peut reprendre les calculs de métriques du notebook.
- **À terminer.** Intégrer les contributions dans le rapport, vérifier la cohérence des résultats avec M5, préparer le support commun et organiser une répétition avec M6.
- **À expliquer.** Pourquoi comparer les méthodes à nombre d'alertes égal ? Que gagne la régression par rapport à l'heure seule ?

### M2 — Évaluation commune, KNN et arbre de décision

- Reprendre les métriques du notebook 07 dans une fonction réutilisable, par exemple dans `src/evaluation.py`. Vérifier qu'elle reproduit les scores de référence, y compris le cas où aucune alerte n'est émise. Partager cette fonction avec M3, M4 et M5.
- Comparer plusieurs nombres de voisins pour KNN et quelques profondeurs ou tailles minimales de feuille pour l'arbre. Illustrer le surapprentissage avec les scores d'apprentissage et de validation.
- **À livrer.** Fonction testée, notebook, résultats mensuels et figure commentée. Expliquer l'importance de la normalisation pour KNN et l'effet de la profondeur de l'arbre.

### M3 — Forêt aléatoire, boosting et interprétation

- Comparer une forêt aléatoire et un modèle de boosting, par exemple XGBoost. Mesurer le gain par rapport à l'arbre de M2, le coût d'entraînement et la stabilité d'un mois à l'autre.
- Examiner l'importance des variables sur les mois de validation, par exemple par permutation. Rapprocher les résultats des observations du [notebook 03](../notebooks/03_visualisation.ipynb). Une analyse SHAP reste facultative.
- **À livrer.** Notebook, résultats mensuels et graphique d'importance commenté. Expliquer la différence entre bagging et boosting et les limites de l'interprétation.

### M4 — SVM, réseau de neurones et déséquilibre des classes

- Commencer par un SVM linéaire et un petit réseau de neurones (MLP). Un noyau RBF peut être essayé sur un historique réduit si le temps de calcul le permet.
- Isoler l'effet du déséquilibre en comparant, sur un même modèle, l'apprentissage habituel, la pondération des classes et un sous-échantillonnage des vols à l'heure. Appliquer tout rééchantillonnage aux seuls vols d'apprentissage. Justifier le recours éventuel à SMOTE pour des données comprenant des catégories.
- **À livrer.** Notebook, résultats mensuels et recommandation pour M5. Chiffrer les retards supplémentaires détectés et les fausses alertes associées.

### M5 — Comparaison, choix du seuil et test final

- Rassembler les résultats de M1 à M4. Comparer la précision moyenne (AP), le rappel, le F1, la stabilité et le temps de calcul. Vérifier que les mêmes vols ont servi à la validation.
- Affiner les candidats les plus prometteurs avec les mêmes plis chronologiques. Utiliser les scores individuels de validation pour tracer les courbes, examiner les erreurs et choisir un seuil en fonction du coût des fausses alertes et des retards manqués.
- Figer le modèle, ses paramètres et le seuil. Réentraîner sur les **337 277 vols** disponibles jusqu'à fin mai 2026, puis évaluer une seule fois sur les **62 723 vols** de juin à août.
- **À livrer.** Comparatif, justification du choix, bilan du test final et pipeline ajusté pour M6 avec le seuil et la définition du score. Expliquer pourquoi ce choix répond à l'objectif métier.

### M6 — API, interface Streamlit et tests

- Préparer le formulaire et l'API ensemble. Définir comment obtenir les 24 entrées de `RAW_INPUT_COLUMNS`, notamment les horaires prévus et les données météo des deux aéroports. Un vol historique permet de tester le parcours complet.
- À réception du pipeline de M5, enregistrer la version utilisée dans `models/` avec son seuil. Faire appeler l'API par Streamlit. Vérifier qu'un même vol reçoit le même score et la même décision dans le notebook, l'API et l'interface.
- **À livrer.** Code dans `app/`, tests des entrées valides et invalides, dépendances, commandes de lancement, guide d'utilisation et démonstration de secours. Expliquer le traitement d'un aéroport inconnu ou d'une donnée météo absente.

## 3. Dans quel ordre avancer ?

| Étape | Travail possible en parallèle | Passage à l'étape suivante |
|---|---|---|
| Dès maintenant | M2 prépare les métriques. M3 et M4 testent leurs modèles. M5 prépare le comparatif. M6 prépare l'application. | M2 vérifie le format avec M1 et diffuse un exemple reproductible. |
| Comparaison | M2 à M4 produisent leurs résultats. M1 relit les contributions. M5 et M6 conviennent du format du pipeline et du seuil. | M5 dispose des résultats des cinq mois et peut reproduire les candidats retenus. |
| Décision | M5 fixe le modèle et le seuil, puis réalise le test final. M6 teste les scénarios de démonstration. | M5 transmet le pipeline évalué à M6 et les chiffres définitifs à M1. |
| Remise | M6 vérifie l'application. M1 assemble le rapport et la présentation. Chaque membre relit sa partie. | L'équipe reproduit la démonstration et vérifie les fichiers à remettre. |

## 4. Comment transmettre les résultats ?

**Organisation des fichiers.** Travailler sur sa branche et faire relire sa contribution avant fusion. Donner aux notebooks un nom qui indique les méthodes étudiées, par exemple `08_knn_arbre.ipynb`. Placer le code partagé dans `src/`, les tests dans `tests/` et les figures dans `reports/figures/`. Indiquer la commande d'exécution et les dépendances ajoutées dans la demande de fusion.

**Même calendrier pour tous.** Utiliser [`chronological_split` et `temporal_cv`](../src/splitting.py) avec [`build_l2_pipeline`](../src/preprocessing.py). Pour chaque mois de janvier à mai 2026, ajuster un nouveau pipeline sur les mois antérieurs. Si un modèle est lent, préciser la taille de l'historique réduit et la graine utilisée. Garder chaque mois de validation entier. Réserver l'été au test final de M5.

**Un fichier par contribution.** Conserver les résultats de M1 dans `validation_plis.csv`. Ajouter par exemple `validation_m2.csv`, `validation_m3.csv` et `validation_m4.csv` dans [`reports/tables/modeles/`](../reports/tables/modeles/). Reprendre [l'en-tête existant](../reports/tables/modeles/validation_plis.csv) et donner un nom distinct à chaque variante. Un contrôle simple consiste à vérifier que `tn + fp + fn + tp = n_val` et que `n_val` correspond au [calendrier](../reports/tables/modeles/calendrier.csv).

**Pour le choix du seuil.** Les moyennes mensuelles ne permettent pas de reconstruire une courbe précision-rappel. Pour chaque candidat retenu, M5 doit pouvoir reproduire les prédictions de validation et retrouver l'indice du vol, le mois, la classe réelle et le score continu de la classe 1.

**Interprétation du score.** Documenter les paramètres et le type de score. Pour un SVM qui renvoie une marge signée, le seuil usuel est 0. Pour une probabilité, le seuil initial est 0,5. Dans l'application, réserver le mot « probabilité » aux scores dont la calibration a été vérifiée.

## 5. Rapport et présentation

Les chapitres 1 à 8 couvrent le premier livrable. Les chapitres [9](../reports/latex/sections/09_protocole_modelisation.tex) et [10](../reports/latex/sections/10_modeles_de_reference.tex) présentent le protocole et les références. Chaque membre ajoute son texte dans [`reports/latex/sections/`](../reports/latex/sections/) et indique les figures et tableaux correspondants. M1 intègre les contributions disponibles dans [`main.tex`](../reports/latex/main.tex) dans l'ordre de lecture, sans réserver de numéros à l'avance.

À l'oral, partir d'un vol, expliquer la décision et montrer ce qui change quand on déplace le seuil. Chaque membre prépare un résultat chiffré et une limite. La [météo journalière observée](decisions-donnees.md) sert d'approximation des prévisions. Si la démo rejoue un vol historique, l'indiquer à l'écran. Les cumuls de la journée peuvent inclure des événements postérieurs au départ.

## 6. Vérifications avant la remise

- [ ] **M1 à M4** — Les notebooks s'exécutent avec les [données partagées](../data/sample/) et le [dictionnaire](dictionnaire_donnees.md). Les résultats mensuels suivent le protocole.
- [ ] **M5** — Le tableau distingue validation et test final. Le modèle, le seuil et les erreurs du test sont documentés.
- [ ] **M6** — Le pipeline sauvegardé se recharge. Les tests passent et l'application démarre dans un environnement neuf avec les dépendances indiquées.
- [ ] **M1** — Le rapport compile avec ses références. Les tableaux concordent avec les résultats et les contributions sont identifiables.
- [ ] **Équipe** — Les liens vers les données, le code et les instructions sont accessibles. Les diapositives et la démonstration de secours ont été vérifiées.
