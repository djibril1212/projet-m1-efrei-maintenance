# 📋 Brief slides — Projet Maintenance Prédictive Industrielle

> Document destiné au créateur des slides. Tout le contenu, les visuels et le timing y sont.

**Format** : 13 slides · 10 min max · orienté technique · style sobre/professionnel
**Outil suggéré** : Canva, Google Slides, PowerPoint, ou Keynote
**Palette** : fond #0a0a0a (dark) ou #ffffff (light) + accent bleu #3b82f6 + texte neutre
**Police** : Inter, DM Sans, ou Geist (toutes gratuites Google Fonts)

---

## Slide 1 — Garde (10s)

**Contenu** :
- Titre : « Système Intelligent de Maintenance Prédictive Industrielle »
- Sous-titre : « Prédire les pannes 24h à l'avance — Pipeline ML + API + Dashboard »
- Nom(s) + EFREI M1 Dev. Manager Full Stack + 2025-26
- Logo EFREI (optionnel)

---

## Slide 2 — Problème métier (45s)

**Titre** : « Le coût caché des pannes industrielles »

**Contenu (3 bullets max)** :
- Un arrêt non planifié coûte 5 à 10× plus cher qu'une intervention préventive
- Question opérationnelle : *« Cette machine va-t-elle tomber en panne dans les 24h ? »*
- Utilisateur cible : responsable maintenance — il a besoin d'un risque chiffré + recommandation, pas d'un score abstrait

**Visuel** : icône usine + flèche → graphique de coûts (icônes Lucide ou pictos)

---

## Slide 3 — Dataset & déséquilibre (45s)

**Titre** : « 24 042 enregistrements, 20 machines, 5.75:1 de déséquilibre »

**Contenu** :
- 9 variables capteurs (vibration, T° moteur, RPM, pression, courant, mode, heures depuis maintenance…)
- Tâche choisie : **classification binaire `failure_within_24h`**
- 14.8 % de pannes vs 85.2 % normal → métrique **F1** retenue, pas accuracy

**Visuel à insérer** : `figures/01_class_distribution.png` (barre verte vs rouge)

---

## Slide 4 — Pipeline Data Science (60s)

**Titre** : « Du capteur à la décision — vue d'ensemble »

**Visuel central** : schéma de flux

```
Données brutes → EDA → Preprocessing (ColumnTransformer) →
SMOTE intra-fold → 4 modèles (CV 5-folds) → Sélection F1 →
Modèle sérialisé (joblib) → API REST → Dashboard
```

**Bullet à droite** : « Anti-fuite garantie : imputation + scaling appris uniquement sur le train »

---

## Slide 5 — EDA : insights clés (60s)

**Titre** : « Ce que les données nous apprennent »

**Visuel** : `figures/04_correlation_matrix.png` (heatmap)

**Bullets** :
- ~4 % de valeurs manquantes sur tous les capteurs (cohérent contexte réel) → imputation médiane
- Pannes corrélées avec vibration > 3 g, T° moteur > 90 °C, +500 h sans maintenance
- Pas de multicolinéarité sévère → on garde toutes les features

---

## Slide 6 — Modélisation : 4 approches (45s)

**Titre** : « 4 familles d'algorithmes pour identifier le meilleur compromis »

**Tableau** :

| Modèle | Famille | Rôle |
|---|---|---|
| Logistic Regression | Linéaire | Baseline interprétable |
| Random Forest | Bagging arbres | Non-linéarités + interactions |
| Gradient Boosting | Boosting arbres | Top perf tabulaire |
| MLP | Deep Learning | Tester l'apport du DL |

**Phrase clé à dire** : *« Pourquoi un MLP ? Pour vérifier scientifiquement que le DL n'est pas toujours supérieur. »*

---

## Slide 7 — Évaluation & comparaison (75s) ⭐ slide critique

**Titre** : « Validation croisée stratifiée 5-folds — résultats robustes »

**Tableau** (mettre en **gras** le GradientBoosting) :

| Modèle | F1 | ROC-AUC | Recall | Stabilité CV |
|---|---|---|---|---|
| LogReg | 0.747 | 0.959 | 0.895 | ±0.011 |
| RandomForest | 0.852 | 0.991 | 0.948 | ±0.006 |
| **GradientBoosting** | **0.864** | **0.991** | **0.948** | **±0.014** |
| MLP (DL) | 0.840 | 0.983 | 0.927 | ±0.009 |

**Visuel** : `figures/06_roc_curves.png`

**Punchline à dire** : *« Le Deep Learning ne gagne PAS sur tabulaire — le Gradient Boosting reste roi. »*

---

## Slide 8 — Modèle retenu : Gradient Boosting (45s)

**Titre** : « Pourquoi Gradient Boosting ? »

**4 critères** :
- ✅ Meilleur F1 (0.864) et PR-AUC (0.953)
- ✅ Recall 94.8 % — seulement 36 pannes sur 712 ratées
- ✅ Stabilité CV comparable au RandomForest
- ✅ Inférence rapide, sérialisable, déployable

**Visuel** : `figures/08_cm_GradientBoosting.png` (matrice de confusion)

---

## Slide 9 — Interprétabilité (45s)

**Titre** : « Quelles variables drivent la prédiction ? »

**Visuel** : `figures/09_feature_importance_GradientBoosting.png`

**Bullets** :
- Méthode : **Permutation Importance** (agnostique au modèle)
- Top 3 : `vibration_rms`, `temperature_motor`, `hours_since_maintenance`
- **Insight métier** : ces 3 capteurs doivent être instrumentés en priorité

---

## Slide 10 — Architecture logicielle (45s)

**Titre** : « Du notebook à la production »

**Schéma** : 3 colonnes

```
   FastAPI                 Next.js 16              CLI
   /predict                Dashboard               predict.py
   /health                 5 pages
   /model-info             Tailwind + shadcn
       ↓                       ↓                      ↓
   ┌─────────────────────────────────────────────────────┐
   │   best_model.joblib  (pipeline complet sérialisé)   │
   └─────────────────────────────────────────────────────┘
```

**Phrase à dire** : *« Un seul artefact, trois points d'entrée — pas de divergence train/inférence. »*

---

## Slide 11 — Démo (90s) 🎬

**Titre** : « Démonstration live »

**Contenu** : 1 seule capture d'écran du dashboard (page `/predict` avec jauge CRITIQUE)

**Notes pour le présentateur** :
- Lancer le dashboard en parallèle ([http://localhost:3000](http://localhost:3000))
- Montrer 3 actions :
  1. Saisir capteurs (preset *Nominal*) → résultat LOW
  2. Preset *Critique* → jauge passe rouge, risque 89 %
  3. Appel Swagger `http://localhost:8001/docs` pour montrer l'API derrière

---

## Slide 12 — Limites & améliorations (30s)

**Titre** : « Honnêteté scientifique »

**2 colonnes** :

| Limites identifiées | Améliorations prévues |
|---|---|
| Split aléatoire (vs temporel) | SHAP local + threshold optimization |
| Pas de tuning hyperparam | GridSearchCV + Docker |
| Données simulées | Drift monitoring (PSI) |
| Pas de SHAP local | Endpoint `/predict/batch` CSV |

---

## Slide 13 — Conclusion + Q&A (30s)

**Titre** : « En résumé »

- ✅ F1 = 0.864, Recall = 94.8 % — modèle déployable
- ✅ Du dataset brut au dashboard métier en architecture modulaire
- ✅ Industrialisation : API + dashboard + CLI + sérialisation
- 🔗 Code : `github.com/djibril1212/projet-m1-efrei-maintenance`

**Phrase finale** : *« On a transformé un dataset académique en outil métier exploitable. Questions ? »*

---

## 📦 Assets à fournir au créateur

Crée un ZIP contenant :
1. **Toutes les figures** du dossier `figures/` (déjà PNG haute déf)
2. **Le tableau comparatif** : `reports/model_comparison.csv`
3. **Captures d'écran du dashboard** (à prendre sur [http://localhost:3000](http://localhost:3000))
4. **L'URL GitHub** pour QR code éventuel : https://github.com/djibril1212/projet-m1-efrei-maintenance

---

## ⏱ Timing total

| Slide | Durée |
|---|---|
| 1 (intro) | 10s |
| 2-4 (contexte + EDA + pipeline) | 2 min 30 |
| 5-6 (insights + modèles) | 1 min 45 |
| 7-9 (eval + choix + interprétation) | 2 min 45 |
| 10-11 (archi + démo) | 2 min 15 |
| 12-13 (limites + conclusion) | 1 min |
| **Total** | **~10 min** ✓ |

---

## 💡 Conseils visuels pour le créateur des slides

- **1 slide = 1 idée** — éviter les murs de texte
- **Code = badge optionnel** uniquement (max 3 lignes)
- Mettre les **chiffres en gros** (0.864, 94.8 %, ×5.75)
- **Images** uniquement celles du dossier `figures/` (cohérence visuelle)
- Police lisible : **Inter** ou **DM Sans** (gratuites Google Fonts)
- **Animations** : éviter, sauf transitions fade simples
- **Marge** : laisser de l'air, ne pas remplir 100 % de l'écran

---

## 🎤 Conseils pour la présentation orale

- **Répéter au moins 2 fois** pour caler le timing
- Préparer une **phrase punchline par slide** (déjà fournie en italique ci-dessus)
- **Pas lire les slides** : les slides supportent, le présentateur explique
- Prévoir un **plan B technique** : avoir un GIF de la démo au cas où le dashboard plante en live
- **Q&A** : anticiper 3 questions probables :
  - *Pourquoi pas un XGBoost / LightGBM ?* → cohérent avec GB, gain marginal, garder la simplicité
  - *Pourquoi le DL ne gagne pas ?* → données tabulaires de taille modérée, RF/GB capturent déjà les interactions
  - *Comment passer en prod ?* → Dockerfile + endpoint /predict + monitoring drift

---

*Plan généré pour le projet M1 EFREI 2025-26. Adapter selon le temps disponible.*
