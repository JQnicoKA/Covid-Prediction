# Prédiction du COVID-19 à partir d'analyses sanguines

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Prédire si un patient est positif au **SARS-CoV-2** à partir de ses analyses sanguines et de ses tests viraux, avec des modèles de machine learning classiques (scikit-learn).

L'objectif est d'obtenir un bon **recall** sur les cas positifs : dans un contexte de dépistage, rater un patient malade (faux négatif) coûte plus cher qu'une fausse alerte.

## Données

[Diagnosis of COVID-19 and its clinical spectrum](https://www.kaggle.com/datasets/einsteindata4u/covid19) : données anonymisées de l'hôpital Israelita Albert Einstein (São Paulo, Brésil).

- **5 644 patients**, 111 variables (quantile d'âge, analyses sanguines, autres tests viraux)
- **Cible :** `SARS-Cov-2 exam result`, avec environ **10 % de positifs** (fort déséquilibre)
- **Données très lacunaires :** la plupart des variables sanguines manquent pour environ 89 % des patients

Les notebooks chargent le CSV directement depuis GitHub, aucun téléchargement manuel n'est nécessaire.

## Démarche

| Notebook | Contenu |
|---|---|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Analyse exploratoire : forme des données, valeurs manquantes, relations cible/variables, tests d'hypothèse (test de Student) |
| [`02_pretraitement.ipynb`](notebooks/02_pretraitement.ipynb) | Huit essais de pré-traitement (imputation, sélection et création de variables, `SelectKBest`, expansion polynomiale), évalués en validation croisée avec des learning curves |
| [`03_modelisation.ipynb`](notebooks/03_modelisation.ipynb) | Comparaison de modèles, gestion du déséquilibre, optimisation du SVM (`RandomizedSearchCV`, validation imbriquée), choix du seuil de décision, évaluation finale et interprétation |

**Méthode d'évaluation**

- Un découpage train/test unique, stratifié, et un testset utilisé **une seule fois**, pour l'évaluation finale
- Tous les choix (pré-traitement, modèle, hyperparamètres, seuil) sont faits par **validation croisée répétée** sur le trainset, avec les résultats en moyenne ± écart-type
- Métrique principale : le **F2**, qui donne deux fois plus de poids au recall qu'à la précision

**Pipeline final** (un seul objet scikit-learn, des données brutes à la prédiction)

1. Périmètre : les patients ayant fait une prise de sang (603 patients, dont 83 positifs)
2. Feature engineering : les 17 tests viraux résumés en `est malade` (autre infection détectée) et `teste viral`
3. Imputation par la médiane des rares valeurs sanguines manquantes
4. `StandardScaler` → `SVC(class_weight="balanced")`, avec les hyperparamètres optimisés sur le F2
5. Seuil de décision choisi par validation croisée (`TunedThresholdClassifierCV`)

## Résultats

Métriques sur la **classe positive** :

| Modèle (validation croisée sur le trainset) | PR-AUC | F2 | Recall | Précision |
|---|---|---|---|---|
| Hasard (`DummyClassifier`) | 0,15 | 0,14 | 0,13 | 0,16 |
| Random Forest | 0,65 | 0,49 | 0,46 | 0,69 |
| AdaBoost | 0,61 | 0,50 | 0,48 | 0,64 |
| KNN | 0,56 | 0,52 | 0,51 | 0,62 |
| SVM | 0,68 | 0,49 | 0,46 | 0,73 |
| SVM, `class_weight="balanced"` | 0,73 | 0,74 | 0,83 | 0,53 |
| **SVM optimisé + seuil ajusté** | **0,71** | **0,74** | **0,88** | **0,47** |

- **Le gain principal vient du traitement du déséquilibre des classes** : le recall du SVM passe de 0,46 à 0,83.
- Estimation la plus prudente (validation imbriquée, qui inclut la recherche d'hyperparamètres) : F2 de 0,71 ± 0,09, recall de 0,80.
- **Testset** (121 patients, dont 17 positifs) : recall de 0,59 et précision de 0,29. C'est nettement en dessous de la validation croisée : avec 17 positifs, chaque malade compte pour 6 points de recall.
- Variables les plus utilisées : leucocytes, éosinophiles, plaquettes, et la présence d'une autre infection virale.

## Limites

- Seuls **603 patients** ont des analyses sanguines, dont 83 positifs : les estimations restent très incertaines, comme le montre l'écart entre validation croisée et testset.
- Les données viennent d'un seul hôpital, au début de la pandémie (2020).
- Il s'agit d'un projet d'apprentissage, pas d'un outil médical.

## Installation

```bash
git clone https://github.com/JQnicoKA/Covid-Prediction.git
cd Covid-Prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Chaque notebook peut aussi être ouvert dans Google Colab grâce au badge en haut du fichier.

## Licence

[MIT](LICENSE)
