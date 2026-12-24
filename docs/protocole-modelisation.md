# Livrable 2 — Protocole de modélisation

Nous estimons avant le départ la probabilité qu'un vol intérieur américain arrive avec **au moins 15 minutes de retard**. La classe positive est `class = 1`. Un retard manqué est un faux négatif. La référence prédit toujours « à l'heure ».

## Périodes communes

Un tirage aléatoire répartit les vols d'une même journée entre apprentissage et évaluation. Dans le découpage exploratoire du livrable 1, les 608 dates apparaissent des deux côtés. Pour mesurer la généralisation aux mois suivants, tous les modèles du livrable 2 suivent le même calendrier par date locale de vol.

| Étape | Apprentissage à partir du 1er janvier 2025 | Évaluation | Vols évalués |
|---|---|---|---:|
| Pli 1 | jusqu'au 31 décembre 2025 | janvier 2026 | 18 009 |
| Pli 2 | jusqu'au 31 janvier 2026 | février 2026 | 17 492 |
| Pli 3 | jusqu'au 28 février 2026 | mars 2026 | 20 621 |
| Pli 4 | jusqu'au 31 mars 2026 | avril 2026 | 20 585 |
| Pli 5 | jusqu'au 30 avril 2026 | mai 2026 | 21 042 |
| Test final | jusqu'au 31 mai 2026 | juin à août 2026 | 62 723 |

Le développement comprend **337 277 vols** dont 239 528 en 2025 et 97 749 évalués chacun une fois de janvier à mai 2026. Chaque mois de validation rejoint ensuite l'historique du pli suivant. Conserver les journées entières et les proportions naturelles de chaque mois. La graine 42 s'applique aux opérations aléatoires.

Le test final reste hors des comparaisons, du choix des variables, des réglages et du choix du seuil. M5 fige les décisions sur la validation, réentraîne le pipeline sur tout le développement puis mesure sa performance sur l'été. Cette période a déjà été explorée au livrable 1. Elle fournit une évaluation historique estivale dont la portée reste limitée aux conditions de cette période.

## Préparation reproductible

1. Utiliser exclusivement [l'échantillon versionné](../data/sample/flights_sample_meteo.parquet) dans son ordre d'origine. Conserver les entrées autorisées de M5 et la cible séparée. La présence du fichier intermédiaire de M4 sur une machine ne doit avoir aucun effet.
2. Utiliser la [liste commune de 24 variables](../reports/tables/modeles/selection_2025.csv), figée avant la validation. Les [règles de sélection du notebook 05](../src/feature_selection.py) ont été appliquées aux vols de **2025 seulement**, y compris le calcul des fréquences et des bornes. La commande facultative `python -m src.feature_selection` reproduit ce tableau. Les 25 variables et les clusters du livrable 1 proviennent du découpage aléatoire.
3. À chaque pli, ajuster un pipeline neuf. Apprendre les bornes de M4 sur l'historique du pli (1,5 fois l'écart interquartile au-delà des quartiles pour la distance et la durée prévue, centiles 1 et 99 pour la météo). Écrêter, créer les variables, encoder et normaliser avant le classifieur. Réutiliser ces paramètres pour le mois évalué. Toute opération de rééquilibrage est réservée à l'apprentissage.
4. Garder les observations météo journalières Open-Meteo au départ et à destination, ainsi que leurs indicateurs candidats. Elles servent d'approximation des prévisions. Un cumul de pluie ou un maximum de vent sur la journée peut inclure des événements ultérieurs au départ. Les scores mesurent donc une simulation avec météo observée. Une évaluation en conditions réelles demanderait des prévisions archivées émises avant chaque départ.

## Deux références et deux classifieurs

Dans le [notebook 07](../notebooks/07_modeles_de_reference.ipynb), la question est de savoir combien de retards supplémentaires on repère en combinant les caractéristiques du vol.

| Méthode | Information utilisée |
|---|---|
| Toujours à l'heure | La référence constante prédit 0 pour chaque vol. |
| Heure seule | La règle attribue à un vol prévu à 7 h 45 le taux de retard historique de tous les départs de 7 h à 7 h 59, en heure locale. Pour une heure absente de l'historique, elle utilise le taux global du pli. |
| Régression logistique | Les variables sélectionnées sur 2025 alimentent une régression avec régularisation L2 et pondération équilibrée des classes. |
| Bayes naïf gaussien | Les mêmes variables alimentent un classifieur qui les suppose indépendantes à classe fixée. |

La règle horaire recalcule les taux sur les seuls mois antérieurs à chaque validation. Elle peut classer les vols par risque même si aucun score n'atteint 0,5. On conserve donc deux lectures distinctes.

1. **Seuil commun de 0,5.** Les alertes déterminent les matrices de confusion, la précision, le rappel et le F1. L'AP et l'AUC-ROC utilisent les scores avant seuillage.
2. **Même nombre d'alertes.** Pour chaque mois, on compte les alertes de la régression à 0,5. La règle horaire sélectionne autant de vols en commençant par les heures les plus risquées. Si une heure ne tient que partiellement dans le quota, on compte le nombre attendu de retards en tirant les ex æquo au hasard. Avec deux places pour six vols dont trois en retard, cela donne un retard attendu. Les résultats réels interviennent uniquement dans le décompte des succès. Le [tableau par mois](../reports/tables/modeles/alertes_egales.csv) mesure ce gain, sans régler de seuil sur les étiquettes de validation.

## Comparaison et transmission

- M1 fournit le découpage, le prétraitement et les quatre méthodes ci-dessus. M2 coordonne l'évaluation commune. Les modèles lents peuvent réduire leur historique avec la graine 42 en précisant l'effectif. Les mois de validation restent entiers.
- Fournir une ligne CSV par modèle et par mois. Indiquer les effectifs, l'exactitude, la précision, le rappel, le F1, l'aire ROC, la précision moyenne (AP), les quatre effectifs de confusion et le temps d'ajustement du pipeline en secondes. Utiliser le score continu de la classe 1 pour les courbes et l'AP. Une précision sans prédiction positive vaut zéro par convention.
- Comparer les moyennes mensuelles non pondérées et les écarts-types des cinq mois. Examiner d'abord l'AP, le rappel et le F1. Additionner les matrices pour décrire les erreurs individuelles. Le seuil initial des modèles probabilistes vaut 0,5. Les poids de classe peuvent modifier la calibration des probabilités.
- M5 choisit le modèle et le seuil selon les résultats de validation et le coût des erreurs. M6 conserve le pipeline complet pour l'application. Chaque membre consigne ses paramètres et explique ses limites.
