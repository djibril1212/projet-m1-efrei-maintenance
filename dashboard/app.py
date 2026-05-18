"""Dashboard décisionnel Streamlit pour responsable maintenance.

Lancement : streamlit run dashboard/app.py

Le dashboard appelle l'API FastAPI si disponible, sinon charge le modèle directement
(fallback pour démo locale). Ainsi on respecte une vraie architecture Front / API / Modèle
tout en restant utilisable sans l'API.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

API_URL = "http://localhost:8000"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
DATA_PATH = ROOT / "data" / "industrial_machine_maintenance.csv"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(
    page_title="Maintenance Prédictive — Cockpit",
    page_icon="🏭",
    layout="wide",
)


@st.cache_resource
def load_model_local():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(META_PATH) as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


def api_healthy() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=1.5)
        return r.ok and r.json().get("model_loaded", False)
    except Exception:
        return False


def predict(payload: dict) -> dict:
    if api_healthy():
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=3)
        r.raise_for_status()
        return r.json()
    model = load_model_local()
    proba = float(model.predict_proba(pd.DataFrame([payload]))[0, 1])
    if proba >= 0.7:
        risk = "CRITICAL"
    elif proba >= 0.4:
        risk = "ELEVATED"
    elif proba >= 0.2:
        risk = "MODERATE"
    else:
        risk = "LOW"
    return {
        "failure_probability": round(proba, 4),
        "failure_prediction": int(proba >= 0.5),
        "risk_level": risk,
        "threshold": 0.5,
        "model_name": load_metadata().get("model_name", "unknown"),
    }


metadata = load_metadata()

st.title("🏭 Cockpit de Maintenance Prédictive Industrielle")
st.caption(
    f"Modèle déployé : **{metadata['model_name']}** | "
    f"Tâche : prédiction de panne dans les 24h | "
    f"API : {'✅ connectée' if api_healthy() else '⚠️ fallback local'}"
)

tab_pred, tab_kpi, tab_compare, tab_explain, tab_data = st.tabs(
    ["🔮 Prédiction temps réel", "📊 KPI flotte", "⚖️ Comparaison modèles",
     "🧠 Interprétabilité", "📁 Données"]
)

with tab_pred:
    st.subheader("Saisie d'un scénario machine")
    col1, col2, col3 = st.columns(3)
    with col1:
        machine_type = st.selectbox("Type de machine", ["CNC", "Pump", "Compressor", "Robotic Arm"])
        operating_mode = st.selectbox("Mode opératoire", ["idle", "normal", "peak"])
        hours_since_maintenance = st.slider("Heures depuis maintenance", 0.0, 1000.0, 300.0, 10.0)
    with col2:
        vibration_rms = st.slider("Vibrations RMS (g)", 0.0, 10.0, 1.5, 0.1)
        temperature_motor = st.slider("Température moteur (°C)", 0.0, 150.0, 60.0, 1.0)
        ambient_temp = st.slider("Température ambiante (°C)", -10.0, 50.0, 22.0, 0.5)
    with col3:
        current_phase_avg = st.slider("Courant phase moyen (A)", 0.0, 30.0, 8.0, 0.1)
        pressure_level = st.slider("Pression (bar)", 0.0, 100.0, 30.0, 1.0)
        rpm = st.slider("RPM", 0.0, 5000.0, 1500.0, 50.0)

    payload = {
        "vibration_rms": vibration_rms,
        "temperature_motor": temperature_motor,
        "current_phase_avg": current_phase_avg,
        "pressure_level": pressure_level,
        "rpm": rpm,
        "hours_since_maintenance": hours_since_maintenance,
        "ambient_temp": ambient_temp,
        "machine_type": machine_type,
        "operating_mode": operating_mode,
    }

    if st.button("🚀 Lancer la prédiction", type="primary", use_container_width=True):
        result = predict(payload)
        proba = result["failure_probability"]
        risk = result["risk_level"]
        color = {
            "CRITICAL": "#e74c3c", "ELEVATED": "#e67e22",
            "MODERATE": "#f1c40f", "LOW": "#27ae60",
        }[risk]
        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilité de panne (24h)", f"{proba*100:.1f} %")
        c2.metric("Décision modèle", "🔴 PANNE" if result["failure_prediction"] else "🟢 OK")
        c3.metric("Niveau de risque", risk)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba * 100,
            title={"text": "Risque de panne (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 20], "color": "#d5f5e3"},
                    {"range": [20, 40], "color": "#fcf3cf"},
                    {"range": [40, 70], "color": "#f5cba7"},
                    {"range": [70, 100], "color": "#f5b7b1"},
                ],
            },
        ))
        st.plotly_chart(gauge, use_container_width=True)

        recos = {
            "CRITICAL": "⛔ Arrêt préventif immédiat recommandé. Mobiliser une équipe technique.",
            "ELEVATED": "⚠️ Planifier une intervention dans les 24h. Vérifier vibrations & température.",
            "MODERATE": "🟡 Surveillance renforcée. Recommencer un contrôle dans 8h.",
            "LOW": "🟢 Fonctionnement nominal. Maintenir le cycle préventif standard.",
        }
        st.info(f"**Recommandation opérationnelle** — {recos[risk]}")

with tab_kpi:
    st.subheader("Indicateurs clés de la flotte")
    df = load_dataset()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Enregistrements", f"{len(df):,}")
    c2.metric("Machines uniques", df["machine_id"].nunique())
    c3.metric("Taux pannes 24h", f"{df['failure_within_24h'].mean()*100:.1f}%")
    c4.metric("Coût moyen panne", f"{df.loc[df['failure_within_24h']==1, 'estimated_repair_cost'].mean():.0f} €")

    col_a, col_b = st.columns(2)
    with col_a:
        fail_by_machine = df.groupby("machine_type")["failure_within_24h"].mean().reset_index()
        fail_by_machine["failure_within_24h"] *= 100
        fig = px.bar(
            fail_by_machine, x="machine_type", y="failure_within_24h",
            title="Taux de panne 24h par type de machine (%)",
            color="failure_within_24h", color_continuous_scale="Reds",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        fail_by_mode = df.groupby("operating_mode")["failure_within_24h"].mean().reset_index()
        fail_by_mode["failure_within_24h"] *= 100
        fig = px.bar(
            fail_by_mode, x="operating_mode", y="failure_within_24h",
            title="Taux de panne 24h par mode opératoire (%)",
            color="failure_within_24h", color_continuous_scale="Reds",
        )
        st.plotly_chart(fig, use_container_width=True)

    failure_types = df.loc[df["failure_type"] != "none", "failure_type"].value_counts().reset_index()
    failure_types.columns = ["failure_type", "count"]
    fig = px.pie(failure_types, names="failure_type", values="count",
                 title="Répartition des types de défaillance (pannes uniquement)")
    st.plotly_chart(fig, use_container_width=True)

with tab_compare:
    st.subheader("Comparaison quantitative des modèles testés")
    if (REPORTS_DIR / "model_comparison.csv").exists():
        cmp = pd.read_csv(REPORTS_DIR / "model_comparison.csv").set_index("model")
        st.dataframe(cmp.style.background_gradient(cmap="Greens", subset=["f1", "roc_auc", "pr_auc"]),
                     use_container_width=True)

        st.markdown("**Critères de sélection du modèle final**")
        st.markdown("""
- **F1-score** : équilibre précision/rappel — critère retenu (déséquilibre des classes).
- **ROC-AUC** : capacité de séparation globale.
- **PR-AUC** : pertinence sous déséquilibre (zone Precision-Recall).
- **CV F1 stabilité** : écart-type sur 5 plis pour mesurer la robustesse.
        """)
        cmp_long = cmp.reset_index().melt(id_vars="model",
                                          value_vars=["precision", "recall", "f1", "roc_auc"],
                                          var_name="metric", value_name="score")
        fig = px.bar(cmp_long, x="metric", y="score", color="model", barmode="group",
                     title="Comparaison des métriques par modèle")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Lance d'abord `python -m src.train`.")

    st.markdown("**Courbes ROC / PR**")
    col_a, col_b = st.columns(2)
    roc_path = FIGURES_DIR / "06_roc_curves.png"
    pr_path = FIGURES_DIR / "07_pr_curves.png"
    if roc_path.exists():
        col_a.image(str(roc_path), caption="Courbes ROC", use_container_width=True)
    if pr_path.exists():
        col_b.image(str(pr_path), caption="Courbes Precision-Recall", use_container_width=True)

with tab_explain:
    st.subheader("Interprétabilité du modèle final")
    st.markdown(
        f"Modèle : **{metadata['model_name']}** — méthode : **Permutation Importance** (agnostique). "
        "La métrique mesure la chute du score quand on permute aléatoirement une variable : "
        "plus la chute est grande, plus la variable est importante."
    )
    fi_csv = list(REPORTS_DIR.glob("feature_importance_*.csv"))
    if fi_csv:
        fi = pd.read_csv(fi_csv[0]).sort_values("importance", ascending=True)
        fig = px.bar(fi, x="importance", y="feature", orientation="h",
                     title="Importance des features (permutation)",
                     color="importance", color_continuous_scale="Viridis")
        st.plotly_chart(fig, use_container_width=True)
        top = fi.tail(3)["feature"].tolist()[::-1]
        st.success(f"**Insights métier** : les 3 variables les plus déterminantes sont {top}. "
                   "Elles doivent être instrumentées en priorité côté capteurs.")
    else:
        st.warning("Lance d'abord `python -m src.train`.")

with tab_data:
    st.subheader("Aperçu et statistiques du dataset")
    df = load_dataset()
    st.dataframe(df.head(100), use_container_width=True, height=300)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Valeurs manquantes par colonne**")
        st.dataframe(df.isnull().sum().rename("missing").to_frame())
    with c2:
        st.markdown("**Statistiques descriptives**")
        st.dataframe(df.describe().round(2))
