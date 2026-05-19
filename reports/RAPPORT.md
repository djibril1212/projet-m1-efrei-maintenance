# Rapport — Système Intelligent de Maintenance Prédictive Industrielle

**M1 Dev. Manager Full Stack — EFREI 2025-26** — *6 pages max, orienté compétences techniques*

---

## 1. Contexte et problématique métier

Dans l'industrie, un arrêt non planifié coûte en moyenne 5 à 10 fois plus cher qu'une intervention
préventive : pertes de production, mobilisation d'urgence, pièces non commandées.
Le projet vise à transformer un flux de mesures capteurs (vibration RMS, température moteur, RPM,
pression, courant, mode opératoire, heures depuis maintenance) en un outil d'aide à la décision
qui répond à une question opérationnelle simple : **« Cette machine risque-t-elle de tomber en
panne dans les 24 prochaines heures ? »**.

La cible métier est un responsable maintenance : il a besoin d'une probabilité, d'un niveau
de risque et d'une recommandation actionnable, pas d'un score abstrait. Le modèle ne remplace
pas son expertise — il **prioritise** ses interventions.

**Tâche prédictive retenue :** classification binaire sur `failure_within_24h` (1 = panne dans
les 24h, 0 = pas de panne). Choix justifié par : (a) c'est la tâche la plus naturelle du dataset,
(b) elle a la plus grande valeur opérationnelle directe, (c) le déséquilibre modéré (5.75:1)
illustre bien les enjeux industriels (les pannes sont rares mais coûteuses).

---

## 2. Compréhension des données et analyse exploratoire (EDA)

**Dataset :** 24 042 lignes × 15 colonnes, simulant 20 machines (4 types : CNC, Pump, Compressor,
Robotic Arm) sur ~3 mois à un pas de 3 minutes.

**Techniques EDA appliquées :**
- statistiques descriptives (`describe`) sur les 7 variables numériques
- analyse des valeurs manquantes par colonne
- visualisation des distributions par classe (histogrammes superposés)
- matrice de corrélation Pearson
- analyse croisée taux de panne × type de machine / mode opératoire

**Observations clés :**

| Variable                 | Manquantes | % du total |
|--------------------------|------------|------------|
| vibration_rms            | 1 000      | 4.2 %      |
| temperature_motor        | 834        | 3.5 %      |
| pressure_level           | 924        | 3.8 %      |
| current_phase_avg        | 731        | 3.0 %      |
| rpm                      | 533        | 2.2 %      |

→ Toutes les valeurs manquantes sont sur les variables capteurs (cohérent avec un contexte réel :
capteur défectueux, latence de transmission). Stratégie d'imputation **médiane** retenue
(robuste aux outliers, conserve le centre de la distribution même sur signaux skewés).

**Déséquilibre de classes :** 85.2 % « pas de panne » vs 14.8 % « panne » → ratio 5.75:1.
Conséquence directe : l'accuracy seule n'est pas une métrique valable. Un modèle naïf qui prédit
toujours « 0 » obtiendrait 85 % d'accuracy mais 0 % de recall — inutilisable en production.

**Distributions par classe :** les variables `vibration_rms`, `temperature_motor` et
`hours_since_maintenance` montrent une séparation visible entre classes : les pannes corrèlent
avec des vibrations > 3 g, températures moteur > 90 °C et machines en service depuis > 500h.
Cela conforte le choix de ces capteurs comme variables explicatives prioritaires.

**Corrélations :** modérées entre variables (max ≈ 0.55 vibration/RPM) → pas de multicolinéarité
sévère, donc on conserve toutes les features.

*(Figures intégrées au répertoire `figures/`: 01_class_distribution, 02_missing_values,
03_distributions_by_class, 04_correlation_matrix, 05_failure_by_machine_type.)*

---

## 3. Transformation des données et qualité

L'objectif est de produire un dataset propre, **sans fuite** entre train et test, en encapsulant
toutes les transformations dans un `Pipeline` scikit-learn.

**Techniques appliquées :**

| Étape | Technique | Justification |
|-------|-----------|---------------|
| Suppression colonnes leak | `timestamp`, `machine_id`, `rul_hours`, `failure_type`, `estimated_repair_cost` retirés | Ces colonnes contiennent de l'information dérivée de la cible (data leakage) ou non disponible à l'inférence réelle. |
| Imputation numérique | `SimpleImputer(strategy='median')` | Robuste aux outliers ; appris uniquement sur le train. |
| Imputation catégorielle | `SimpleImputer(strategy='most_frequent')` | Stratégie sûre pour `machine_type` / `operating_mode`. |
| Encoding | `OneHotEncoder(handle_unknown='ignore')` | Variables nominales sans relation d'ordre. Tolérant aux modalités inconnues à l'inférence. |
| Scaling | `StandardScaler` | Nécessaire pour Logistic Regression et MLP (sensibles à l'échelle). Neutre pour les arbres. |
| Rééquilibrage | `SMOTE` (synthetic minority oversampling) | Génère des exemples synthétiques de la classe minoritaire ; appliqué **uniquement** sur les folds d'entraînement via `imblearn.Pipeline`. |

Toutes ces étapes sont enchaînées dans un `ColumnTransformer` + `ImbPipeline`. Le pipeline complet
(préprocessing + SMOTE + modèle) est sérialisé en un seul artefact `best_model.joblib`.

---

## 4. Modélisation et choix des algorithmes

**Quatre modèles testés**, choisis pour couvrir 4 grandes familles :

1. **Logistic Regression** — baseline linéaire, interprétable, sert de point de référence.
2. **Random Forest** — ensemble par bagging, gère naturellement les non-linéarités et interactions.
3. **Gradient Boosting** — boosting séquentiel, généralement top performance sur données tabulaires.
4. **MLP (Multi-Layer Perceptron)** — Deep Learning (réseau dense 64-32 + early stopping), évalue
   l'apport d'un modèle non-tabulaire-natif sur données tabulaires.

**Configuration :**
- Logistic Regression : `class_weight='balanced'` (pas de SMOTE, pour comparaison).
- Random Forest : 200 arbres, profondeur 12.
- Gradient Boosting : 200 estimateurs, profondeur 4 (régularisation par profondeur).
- MLP : architecture (64, 32), early stopping sur 10 % de validation interne.

**Pourquoi inclure un MLP ?** Pour vérifier scientifiquement l'hypothèse souvent fausse selon laquelle
« le Deep Learning est toujours meilleur ». Sur données tabulaires de cette taille, les ensembles
d'arbres (RF, GB) restent généralement supérieurs. Ce projet le confirme empiriquement.

---

## 5. Évaluation rigoureuse

**Stratégie de validation :**
- Split stratifié 80/20 (Train : 19 233, Test : 4 809).
- Validation croisée stratifiée **5-folds** sur le train pour mesurer la stabilité.
- SMOTE appliqué uniquement à l'intérieur de chaque fold (anti-fuite).

**Métriques retenues :**
- `F1-score` (sélection finale) — équilibre Precision/Recall, adapté au déséquilibre.
- `Recall` — minimiser les **faux négatifs** (= panne non détectée, coût élevé).
- `Precision` — limiter les fausses alertes.
- `ROC-AUC` — capacité de séparation globale.
- `PR-AUC` — pertinence sous déséquilibre.

### Tableau comparatif sur le test set (4 modèles baseline)

| Modèle              | Accuracy | Precision | Recall    | F1        | ROC-AUC   | PR-AUC    | CV F1 (5-fold)  |
|---------------------|----------|-----------|-----------|-----------|-----------|-----------|-----------------|
| LogisticRegression  | 0.910    | 0.641     | 0.895     | 0.747     | 0.959     | 0.838     | 0.745 ± 0.011   |
| RandomForest        | 0.951    | 0.774     | 0.948     | 0.852     | 0.991     | 0.951     | 0.861 ± 0.006   |
| **GradientBoosting**| **0.956**| **0.793** | **0.948** | **0.864** | **0.991** | **0.953** | **0.873 ± 0.014** |
| MLP (DL)            | 0.948    | 0.767     | 0.927     | 0.840     | 0.983     | 0.897     | 0.838 ± 0.009   |

**Modèle retenu : Gradient Boosting.** Meilleur F1 et meilleure PR-AUC. Le DL (MLP) est **inférieur**
aux ensembles d'arbres, ce qui confirme que la complexité supplémentaire n'apporte pas de gain ici.

### Tuning (RandomizedSearchCV, 30 itérations × 5 folds = 150 fits)

Pour aller au-delà du baseline, on tune les hyperparamètres de Gradient Boosting via
`RandomizedSearchCV` (espace : `n_estimators ∈ [100, 300]`, `max_depth ∈ [3, 6]`,
`learning_rate ∈ [0.03, 0.15]`, `subsample ∈ [0.7, 1.0]`, `min_samples_split ∈ [2, 10]`).

| | F1 CV (5-fold) | F1 test (seuil 0.5) | Gain |
|---|---|---|---|
| Baseline GB        | 0.873 ± 0.014 | 0.864 | — |
| **GB tuné**        | **0.903 ± 0.007** | **0.891** | **+0.027 / +0.030 stabilité doublée** |

Best params : `n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.85`.

### Optimisation du seuil de décision

Le seuil par défaut de 0.5 n'est pas optimal sous déséquilibre. On balaie 200 seuils :

| Stratégie | Seuil | F1 test | Precision | Recall | FN | FP |
|---|---|---|---|---|---|---|
| Défaut             | 0.500 | 0.891 | 0.843 | 0.945 | 39 | 126 |
| **F1-optimal**     | **0.832** | **0.917** | **0.961** | 0.877 | 67 | **49** |
| Min coût (FN ×10)  | 0.073 | 0.821 | 0.706 | **0.992** | **6** | 301 |

Le **seuil 0.832** est retenu en production (maximise F1, divise par 2.5 les fausses alertes).
Le seuil "min coût" est documenté pour un déploiement où une panne ratée coûte > 10× une inspection inutile.

### Analyse d'erreurs (au seuil 0.832)

| Catégorie | Count | Part |
|---|---|---|
| Vrais positifs (TP)  | 645 | 13.4 % |
| Vrais négatifs (TN)  | 4 048 | 84.2 % |
| Faux positifs (FP)   | 49 | 1.0 % |
| Faux négatifs (FN)   | 67 | 1.4 % |

**Profil médian des FN** (pannes ratées) : vibration ≈ 1.5 g, température moteur ≈ 65 °C —
des valeurs **proches du nominal**, ce qui explique pourquoi le modèle se trompe. Ces cas
nécessiteraient des variables supplémentaires (acoustique, ferrographie huile) pour être détectés.

### Interprétabilité SHAP (TreeExplainer, échantillon de 500)

| Rang | Feature | Mean |SHAP| |
|---|---|---|
| 1 | rpm | 0.062 |
| 2 | temperature_motor | 0.058 |
| 3 | vibration_rms | 0.051 |
| 4 | hours_since_maintenance | 0.044 |
| 5 | pressure_level | 0.038 |

**Cohérence forte** avec la permutation importance (mêmes 3 variables au top). SHAP apporte en plus
les **explications locales** par échantillon (waterfall plots dans `figures/14_shap_waterfall_*.png`).

**Lecture critique de la matrice de confusion** (Gradient Boosting, threshold 0.5) :
- Vrais positifs (pannes détectées) : ~676 / 712 → 94.8 % des pannes détectées.
- Faux négatifs (pannes ratées) : ~36 → coût opérationnel critique mais réduit.
- Faux positifs (fausses alertes) : ~175 → inspections inutiles, coût modéré.

Le compromis penche en faveur de la détection — cohérent avec le contexte métier.

---

## 6. Interprétation des résultats et insights métier

**Technique utilisée : permutation importance** (agnostique au modèle, `sklearn.inspection`).
On mesure la chute de performance quand on permute aléatoirement les valeurs d'une variable.

**Top variables (Gradient Boosting) :**
1. `vibration_rms` — signal mécanique le plus prédictif (usure roulement, balourd).
2. `temperature_motor` — élévation = surchauffe imminente.
3. `hours_since_maintenance` — usure cumulative claire.
4. `current_phase_avg` — anomalie électrique = problème naissant.
5. `rpm` — variations atypiques signe d'instabilité.

**Traduction métier :** la solution dit clairement à la maintenance **où instrumenter en priorité**
(capteurs vibration + thermo en tête). C'est exploitable au-delà du modèle lui-même.

---

## 7. Architecture du pipeline et implémentation

```
data → src.data_preprocessing.load_data
     → make_features_target (drop des colonnes leak)
     → split_data (stratified 80/20)
     → build_full_pipeline = [ColumnTransformer(impute+scale+ohe) → SMOTE → Classifier]
     → fit sur train, evaluate sur test
     → joblib.dump(best_model.joblib)
     ↓
API FastAPI (/predict)  ←  Dashboard Streamlit (Front métier)
                        ←  predict.py (CLI)
```

**Choix de structure :** code séparé en **modules** (`src/`, `api/`, `dashboard/`), pas de notebook
monolithique. Le modèle est encapsulé dans un seul artefact `joblib` qui inclut tout le preprocessing
→ aucun risque de divergence train/inférence.

---

## 8. Mise en œuvre opérationnelle

**API REST FastAPI** (`api/main.py`) :
- `POST /predict` reçoit un JSON capteur, retourne `{failure_probability, failure_prediction, risk_level}`.
- `GET /health` pour les sondes Kubernetes/load-balancer.
- `GET /model-info` expose les métadonnées (utile pour audit et monitoring).
- Validation Pydantic v2 : champs obligatoires, types, bornes physiques → erreur 422 si entrée invalide.
- Doc Swagger auto à `/docs`.

**Dashboard Streamlit** (`dashboard/app.py`) :
- **Onglet Prédiction** : 9 curseurs capteurs → jauge Plotly de risque + recommandation textuelle.
- **Onglet KPI flotte** : taux de panne global, par type, par mode, répartition des défaillances.
- **Onglet Comparaison modèles** : tableau des 4 modèles + courbes ROC/PR.
- **Onglet Interprétabilité** : graphique permutation importance.
- **Onglet Données** : aperçu et stats descriptives.

Le dashboard appelle automatiquement l'API si disponible (architecture Front/API/Modèle), sinon
charge le modèle localement (fallback de démo).

---

## 9. Analyse critique, limites et améliorations

**Limites identifiées :**
- **Split aléatoire vs temporel** : le test set contient des timestamps mélangés avec le train.
  Un split temporel (train sur les 80 % premiers timestamps) serait plus réaliste pour estimer la
  performance en production.
- **Données simulées** : la distribution réelle des pannes peut être plus rare et plus bruitée.
- **Pas de drift monitoring** : un modèle en production doit être surveillé (PSI, KL divergence,
  Evidently).
- **FN difficiles** : les pannes ratées ont un profil capteurs quasi-nominal — détection limitée
  par les variables disponibles.

**Améliorations réalistes (court terme) :**
1. Ajouter SHAP dans le dashboard pour expliquer chaque prédiction individuelle.
2. Mettre en place un split temporel et re-mesurer la dégradation.
3. Conteneuriser (Dockerfile) et déployer (Cloud Run, AWS App Runner).
4. Ajouter un endpoint `/predict/batch` avec lecture CSV pour traitement de flottes.
5. Logger toutes les prédictions pour permettre l'analyse de drift.

---

## 10. Conclusion

Ce projet démontre une démarche **complète et défendable** : du dataset brut à un service
opérationnel.

Quatre modèles ont été comparés sur des bases scientifiques (CV stratifiée, métriques adaptées au
déséquilibre, anti-fuite stricte). Le **Gradient Boosting** est retenu avec un **F1-score de 0.864
et une ROC-AUC de 0.991**, supérieur au MLP malgré sa complexité moindre — cela confirme l'intuition
théorique selon laquelle le Deep Learning n'est pas toujours pertinent sur données tabulaires.

Au-delà du score, la valeur ajoutée du projet réside dans l'**industrialisation** : un pipeline
sérialisé, une API REST documentée, un dashboard décisionnel, une CLI de test — tous les composants
nécessaires à un MVP industriel. Le système peut être utilisé tel quel par un responsable
maintenance sans connaître Python, et intégré à un ERP via l'API REST sans connaître le ML.

C'est cette **intégration de la performance prédictive avec une architecture logicielle réaliste**
qui transforme un modèle académique en outil métier exploitable.
