# Système Intelligent Multi-Modèles pour la Maintenance Prédictive Industrielle

[![CI](https://github.com/djibril1212/projet-m1-efrei-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/djibril1212/projet-m1-efrei-maintenance/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Next.js](https://img.shields.io/badge/Next.js-16-black.svg)
![Tests](https://img.shields.io/badge/tests-36%20passing-success.svg)

Projet M1 — EFREI Dev. Manager Full Stack — Année 2025-26.

## Vue d'ensemble

Plateforme prédictive complète qui transforme des mesures capteurs (vibration, température, RPM,
pression, courant, mode opératoire, heures depuis maintenance, etc.) en une **probabilité de panne
dans les 24 heures**, exploitable par un responsable maintenance.

**Tâche choisie :** classification binaire — variable cible `failure_within_24h`.

Le système couvre l'intégralité du pipeline Data Science :

1. **EDA** et qualité des données
2. **Pipeline de préparation** (imputation, scaling, encoding) anti-fuite
3. **Modélisation multi-algorithmes** : Logistic Regression, Random Forest, Gradient Boosting, MLP
4. **Évaluation rigoureuse** (CV stratifiée 5-folds, F1, ROC-AUC, PR-AUC, matrices de confusion)
5. **Gestion du déséquilibre** via SMOTE + `class_weight`
6. **Interprétabilité** — permutation importance
7. **API REST FastAPI** — endpoints `/predict`, `/health`, `/model-info`
8. **Dashboard Streamlit** décisionnel (KPI, simulation, comparaison modèles, interprétabilité)
9. **CLI** `predict.py` pour tests rapides

## Résultats

### Baseline (4 modèles comparés)

| Modèle              | Accuracy | Precision | Recall | F1    | ROC-AUC | PR-AUC | CV F1 (5-fold)  |
|---------------------|----------|-----------|--------|-------|---------|--------|-----------------|
| LogisticRegression  | 0.910    | 0.641     | 0.895  | 0.747 | 0.959   | 0.838  | 0.745 ± 0.011   |
| RandomForest        | 0.951    | 0.774     | 0.948  | 0.852 | 0.991   | 0.951  | 0.861 ± 0.006   |
| **GradientBoosting**| **0.956**| **0.793** | **0.948** | **0.864** | **0.991** | **0.953** | **0.873 ± 0.014** |
| MLP (DL)            | 0.948    | 0.767     | 0.927  | 0.840 | 0.983   | 0.897  | 0.838 ± 0.009   |

### Après tuning + optimisation du seuil

| | F1 | Precision | Recall | FN | FP |
|---|---|---|---|---|---|
| GB baseline @ seuil 0.5  | 0.864 | 0.793 | 0.948 | 39 | 175 |
| GB tuné @ seuil 0.5       | 0.891 | 0.843 | 0.945 | 39 | 126 |
| **GB tuné @ seuil 0.832** | **0.917** | **0.961** | 0.877 | 67 | **49** |
| GB tuné @ seuil 0.073 (min coût) | 0.821 | 0.706 | **0.992** | **6** | 301 |

**Modèle retenu : Gradient Boosting tuné** (CV F1 = 0.903 ± 0.007), avec seuil 0.832 en
production (configurable à 0.073 pour zero-miss en cas critique).

## Architecture

```
.
├── data/                  # dataset
├── src/                   # code source
│   ├── config.py          # chemins, features, constantes
│   ├── data_preprocessing.py
│   ├── eda.py
│   └── train.py
├── api/main.py            # API REST FastAPI
├── dashboard/app.py       # Dashboard Streamlit
├── predict.py             # CLI de prédiction
├── models/                # artefacts entraînés
├── figures/               # visualisations
├── reports/               # tableaux comparatifs, rapport
└── requirements.txt
```

## Installation

### Option 1 — Local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Option 2 — Docker (recommandé)

```bash
docker compose up --build
# API     → http://localhost:8000
# Dashboard → http://localhost:3000
```

## Utilisation

### 1. Re-entraîner les modèles

```bash
python -m src.eda             # génère les figures EDA
python -m src.train           # baseline : entraîne et compare 4 modèles
python -m src.run_advanced    # AVANCÉ : tuning + threshold optim + erreurs + SHAP (~3 min)
```

### 1bis. Tests

```bash
python -m pytest              # 36 tests : preprocessing + API + modèle (~1 sec)
```

### 2. Lancer l'API REST

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
# Doc Swagger interactive : http://localhost:8000/docs
```

Exemple `curl` :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "vibration_rms": 6.5, "temperature_motor": 110.0, "current_phase_avg": 18.0,
    "pressure_level": 65.0, "rpm": 3800.0, "hours_since_maintenance": 700.0,
    "ambient_temp": 28.0, "machine_type": "CNC", "operating_mode": "peak"
  }'
```

Réponse :

```json
{
  "failure_probability": 0.8937,
  "failure_prediction": 1,
  "risk_level": "CRITICAL",
  "threshold": 0.5,
  "model_name": "GradientBoosting"
}
```

### 3. Lancer le dashboard

```bash
streamlit run dashboard/app.py
# Ouverture automatique : http://localhost:8501
```

Le dashboard détecte automatiquement si l'API tourne (sinon il utilise le modèle local en fallback),
ce qui permet une démo même sans serveur API actif.

### 4. CLI rapide

```bash
python predict.py --vibration 3.2 --temp 85 --rpm 2400 --hours 350 --type CNC --mode normal
```

## Endpoints API

| Méthode | Route             | Description                                                    |
|---------|-------------------|----------------------------------------------------------------|
| GET     | `/health`         | État du service et chargement modèle                           |
| GET     | `/model-info`     | Nom, métriques, features attendues, seuil optimal, tuning      |
| GET     | `/explain`        | Top features SHAP (explication globale)                        |
| POST    | `/predict`        | Prédiction sur un échantillon (utilise seuil optimisé)         |
| POST    | `/predict/batch`  | Prédictions multiples                                          |

Validation des entrées via Pydantic v2 (types + bornes) → 422 si entrée invalide.

## Choix techniques majeurs

- **Anti-fuite** : `Pipeline` scikit-learn imbriqué (preprocessing + SMOTE + modèle) — l'imputation
  et le scaling ne sont appris que sur le train fold.
- **Déséquilibre 5.75:1** : SMOTE appliqué **uniquement** sur les folds d'entraînement
  (via `imblearn.pipeline.Pipeline` qui désactive automatiquement SMOTE en test).
- **Validation croisée stratifiée 5-folds** : conserve la proportion de classes sur chaque pli.
- **Métrique de sélection : F1-score** (et non accuracy), car le coût d'un faux négatif
  (panne ratée) >> coût d'un faux positif en contexte industriel.
- **Interprétabilité** : permutation importance (agnostique au modèle).
- **Sérialisation** : `joblib` du pipeline complet → l'API charge un seul artefact.

## Limites & améliorations

- Split aléatoire : un split temporel (train sur t < T, test sur t ≥ T) reproduirait mieux le
  déploiement réel.
- Pas de tuning hyperparamètres exhaustif — GridSearch ou Optuna recommandés ensuite.
- Pas de monitoring drift implémenté ; à ajouter (Evidently, PSI).
- SHAP non utilisé ici (permutation importance jugée suffisante et plus rapide) — facile à ajouter
  pour de l'explicabilité locale par échantillon.

## Auteur

Djibril ABALTOU — M1 Dev. Manager Full Stack — EFREI 2025-26.
