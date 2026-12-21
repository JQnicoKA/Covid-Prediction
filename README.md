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
| [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) | Six essais de prétraitement (stratégies d'imputation, sélection et création de variables), évalués avec un arbre de décision et des learning curves pour lutter contre l'overfitting |
| [`03_modeling.ipynb`](notebooks/03_modeling.ipynb) | Comparaison de modèles, optimisation des hyperparamètres (`RandomizedSearchCV`), compromis précision/recall et choix du seuil de décision |

**Pipeline final**

1. Conserver l'âge, les variables sanguines et les variables virales (groupes identifiés par taux de valeurs manquantes lors de l'EDA)
2. Encoder les résultats catégoriels (`positive` / `detected` → 1)
3. Feature engineering : regrouper les tests viraux en une seule variable `est malade` (présence d'une autre infection)
4. Supprimer les lignes contenant des valeurs manquantes
5. `PolynomialFeatures` → `SelectKBest(f_classif)` → `StandardScaler` → `SVC`
6. Optimiser les hyperparamètres sur le **recall**, puis abaisser le seuil de décision pour détecter plus de positifs

## Résultats

Jeu de test : 111 patients, dont 16 positifs. Métriques sur la **classe positive** :

| Modèle | Précision | Recall | F1 |
|---|---|---|---|
| Random Forest | 0,56 | 0,31 | 0,40 |
| AdaBoost | 0,50 | 0,38 | 0,43 |
| KNN | 0,53 | 0,50 | 0,52 |
| SVM | 0,67 | 0,38 | 0,48 |
| SVM optimisé | 0,50 | 0,50 | 0,50 |
| **SVM optimisé, seuil = −1** | **≈ 0,41** | **0,69** | **0,51** |

Abaisser le seuil de décision fait passer le recall de 0,50 à 0,69 au prix d'une baisse de précision, ce qui correspond à un usage de dépistage.

## Limites

- Après suppression des valeurs manquantes, il ne reste qu'environ 600 patients ; le jeu de test ne contient que **16 cas positifs**, donc les métriques sont très variables.
- Un seul découpage train/test est utilisé ; une validation croisée stratifiée donnerait des estimations plus fiables.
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
