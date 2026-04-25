import os
import json
import joblib
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# DASHBOARD CONFIGURATION (CYBER-TACTICAL WAR ROOM)
# =============================================================================
st.set_page_config(
    page_title="BIO-INTEL | IDSP SURVEILLANCE",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Global */
    .stApp {
        background-color: #0c0e12;
        color: #e0e0e0;
        font-family: 'Courier New', Courier, monospace;
    }
    #MainMenu, header, footer {visibility: hidden;}
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0rem !important;
    }

    /* Headings */
    h1,h2,h3,h4,h5,h6 {
        color: #00F2FF !important;
        font-family: 'Courier New', Courier, monospace;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-top: 0.3rem !important;
        margin-bottom: 0.3rem !important;
    }
    h3 { font-size: 1.1rem !important; }
    h4 { font-size: 0.95rem !important; }

    /* KPI Cards */
    .kpi-card {
        background: rgba(0,242,255,0.05);
        border: 1px solid rgba(0,242,255,0.3);
        border-radius: 6px;
        padding: 12px 15px;
        text-align: center;
        box-shadow: 0 0 12px rgba(0,242,255,0.08);
        margin-bottom: 8px;
    }
    .kpi-label { color:#00F2FF; font-size:0.7rem; font-weight:bold; letter-spacing:1px; margin-bottom:4px; }
    .kpi-value-critical { color:#FF3131; font-size:1.5rem; font-weight:bold; text-shadow:0 0 8px rgba(255,49,49,0.4); }
    .kpi-value-warn { color:#FFD700; font-size:1.3rem; font-weight:bold; text-shadow:0 0 8px rgba(255,215,0,0.4); }
    .kpi-value-info { color:#00F2FF; font-size:1.3rem; font-weight:bold; text-shadow:0 0 8px rgba(0,242,255,0.4); }
    .kpi-sub { color:#9e9e9e; font-size:0.7rem; margin-top:3px; }

    /* Accents */
    .cyan-text { color: #00F2FF; }
    .amber-text { color: #FFD700; font-weight: bold; }
    .red-text { color: #FF3131; font-weight: bold; }

    /* Radio */
    div[data-testid="stRadio"] label, div[data-testid="stRadio"] p,
    div[data-testid="stRadio"] span, div[role="radiogroup"] {
        color: #00F2FF !important; font-weight: bold; font-size: 0.85rem !important;
    }
    div[data-testid="stRadio"] > div {
        background: rgba(0,242,255,0.05); padding:6px 12px; border-radius:6px;
        border: 1px solid rgba(0,242,255,0.2);
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(0,242,255,0.05); border:1px solid rgba(0,242,255,0.25);
        border-radius:6px; padding:10px; text-align:center;
    }
    div[data-testid="stMetric"] label { color:#00F2FF !important; font-weight:bold !important; font-size:0.75rem !important; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color:#FFD700 !important; font-weight:bold !important; font-size:1.1rem !important; }

    /* Comparison Table */
    .cmp-table { width:100%; border-collapse:collapse; font-family:'Courier New',monospace; font-size:0.75rem; }
    .cmp-table th { background:rgba(0,242,255,0.12); color:#00F2FF; padding:8px 6px; text-align:center; border:1px solid rgba(0,242,255,0.3); font-size:0.7rem; letter-spacing:0.8px; }
    .cmp-table td { padding:7px 6px; text-align:center; border:1px solid rgba(0,242,255,0.15); color:#e0e0e0; }
    .cmp-table tr:hover { background:rgba(0,242,255,0.05); }
    .cmp-best { color:#00FF88 !important; font-weight:bold; text-shadow:0 0 6px rgba(0,255,136,0.4); }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# VIEW STATE (dashboard ↔ explainability ↔ models)
# =============================================================================
if "view" not in st.session_state:
    st.session_state.view = "dashboard"

# =============================================================================
# ROW 1: SIMULATION HUD + HORIZON SELECTOR
# =============================================================================
simulated_today = datetime.datetime.now() - datetime.timedelta(days=365)

col_title, col_filter, col_nav = st.columns([5, 3, 2])
with col_title:
    st.markdown(
        f"""<div style="border-bottom:1px solid rgba(0,242,255,0.4); padding-bottom:6px; margin-bottom:10px;">
            <span style="color:#00F2FF; font-size:1.1rem; font-weight:bold;">▶ BIO-INTEL [SIMULATION_ACTIVE]</span>
            &nbsp;&nbsp;&nbsp;
            <span style="color:#9e9e9e; font-size:0.85rem;">CLOCK:</span>
            <span class="amber-text" style="font-size:0.85rem;">{simulated_today.strftime('%Y-%m-%d %H:%M:%S')}</span>
        </div>""", unsafe_allow_html=True)
with col_filter:
    horizon_map = {"7D": 1, "14D": 2, "28D": 4, "56D": 8, "84D": 12}
    horizon_selection = st.radio("FORECAST HORIZON:", list(horizon_map.keys()), horizontal=True)
    horizon_weeks = horizon_map[horizon_selection]
with col_nav:
    if st.button("🔍 EXPLAINABILITY", use_container_width=True, type="primary"):
        st.session_state.view = "explainability"
        st.rerun()
    if st.button("📊 MODEL ANALYTICS", use_container_width=True, type="primary"):
        st.session_state.view = "models"
        st.rerun()

# =============================================================================
# DATA LOADING & CACHING
# =============================================================================
@st.cache_resource
def load_heavy_data():
    """Cache heavy objects (DataFrames, model). These rarely change."""
    features_path = os.path.join("data", "processed", "features.csv")
    state_features_path = os.path.join("data", "processed", "state_features.csv")
    model_path = os.path.join("models", "xgb_bundle.pkl")

    df = pd.read_csv(features_path) if os.path.exists(features_path) else pd.DataFrame()
    state_df = pd.read_csv(state_features_path) if os.path.exists(state_features_path) else pd.DataFrame()
    xgb_bundle = joblib.load(model_path) if os.path.exists(model_path) else None

    return df, state_df, xgb_bundle


def load_model_metadata():
    """Load fresh metadata on every page load so retraining is reflected immediately."""
    metadata_path = os.path.join("models", "model_metadata.json")
    try:
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                raw = json.load(f)
            # The JSON stores metrics under "models" → "xgboost"/"lstm"/"gru"
            # with lowercase keys: "r2", "mae", "r2_log"
            models_block = raw.get("models", {})
            return {
                "xgboost": models_block.get("xgboost", {}),
                "lstm":    models_block.get("lstm", {}),
                "gru":     models_block.get("gru", {}),
            }
    except Exception:
        pass
    # Fallback only if file is missing or corrupt
    return {
        "xgboost": {"r2": 0.70, "mae": 0.78},
        "lstm":    {"r2": 0.62, "mae": 0.80},
        "gru":     {"r2": 0.63, "mae": 0.78},
    }


df, state_df, xgb_bundle = load_heavy_data()
model_meta = load_model_metadata()

if df.empty or xgb_bundle is None:
    st.error("[ERROR] CORE DATAFILES OFFLINE. INITIATE TRAINING SEQUENCE.")
    st.stop()

# ── VIEW ROUTING (after data computation below) ──

# =============================================================================
# PREDICTION LOGIC (DASHBOARD VIEW)
# =============================================================================
from src.models import _feature_matrix, LSTMForecaster, GRUForecaster
import torch
import sys
# Register DL model classes in __main__ so torch.load can unpickle them
sys.modules['__main__'].LSTMForecaster = LSTMForecaster
sys.modules['__main__'].GRUForecaster = GRUForecaster

# =============================================================================
# MODEL ANALYTICS PAGE RENDERER
# =============================================================================
def _render_models_page(xgb_bundle, model_meta):
    """Full-page model analytics dashboard."""
    # Back button
    if st.button("◀ BACK TO DASHBOARD", type="primary"):
        st.session_state.view = "dashboard"
        st.rerun()

    st.markdown("""<div style="border-bottom:2px solid rgba(0,242,255,0.4); padding-bottom:8px; margin-bottom:15px;">
        <span style="color:#00F2FF; font-size:1.3rem; font-weight:bold; letter-spacing:2px;">📊 MODEL ANALYTICS CONSOLE</span>
    </div>""", unsafe_allow_html=True)

    # ── Load all bundles ──
    lstm_path = os.path.join("models", "lstm_bundle.pth")
    gru_path = os.path.join("models", "gru_bundle.pth")
    lstm_bundle = torch.load(lstm_path, map_location="cpu", weights_only=False) if os.path.exists(lstm_path) else None
    gru_bundle = torch.load(gru_path, map_location="cpu", weights_only=False) if os.path.exists(gru_path) else None

    bundles = {"XGBoost": xgb_bundle}
    if lstm_bundle: bundles["LSTM"] = lstm_bundle
    if gru_bundle: bundles["GRU"] = gru_bundle

    # ── SECTION 1: MODEL ARCHITECTURE CARDS ──
    st.markdown("#### 🏗️ MODEL ARCHITECTURES")
    arch_cols = st.columns(len(bundles))
    arch_info = {
        "XGBoost": ("⚡", "Gradient Boosted Trees", "log1p + reg:squarederror", "Optuna 100-trial HPO", "#FF3131"),
        "LSTM":    ("🧠", "Long Short-Term Memory", "MSE + Softplus Output", "StandardScaler + Per-Disease Sequences", "#00F2FF"),
        "GRU":     ("🧠", "Gated Recurrent Unit", "MSE + Softplus Output", "StandardScaler + Per-Disease Sequences", "#00F2FF"),
    }
    for col, (name, bundle) in zip(arch_cols, bundles.items()):
        icon, arch_type, obj, detail, color = arch_info.get(name, ("🤖", "Unknown", "N/A", "N/A", "#e0e0e0"))
        train_yrs = bundle.get("train_years", "N/A")
        test_yrs = bundle.get("test_years", "N/A")
        with col:
            st.markdown(f"""<div class="kpi-card" style="text-align:left;">
                <div style="font-size:1.2rem; color:{color}; font-weight:bold; margin-bottom:6px;">{icon} {name}</div>
                <div style="color:#9e9e9e; font-size:0.72rem; line-height:1.6;">
                    <b style="color:#e0e0e0;">Type:</b> {arch_type}<br>
                    <b style="color:#e0e0e0;">Objective:</b> {obj}<br>
                    <b style="color:#e0e0e0;">Strategy:</b> {detail}<br>
                    <b style="color:#e0e0e0;">Train:</b> {train_yrs}<br>
                    <b style="color:#e0e0e0;">Test:</b> {test_yrs}
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(0,242,255,0.15); margin:15px 0;'>", unsafe_allow_html=True)

    # ── SECTION 2: FULL METRICS COMPARISON TABLE ──
    st.markdown("#### 📋 TEST SET METRICS COMPARISON")

    metric_labels = [
        ("R² (Original Scale)", "r2", True),
        ("R² (Log Scale)", "r2_log", True),
        ("MAE", "mae", False),
        ("RMSE", "rmse", False),
        ("MAPE (%)", "mape", False),
        ("Median AE", "median_ae", False),
        ("Directional Accuracy (%)", "directional_acc", True),
        ("Explained Variance", "explained_variance", True),
    ]

    header = "<tr><th>METRIC</th>" + "".join(f"<th>{n}</th>" for n in bundles) + "</tr>"
    rows_html = ""
    for label, key, higher_better in metric_labels:
        vals = {}
        for name, bundle in bundles.items():
            m = bundle.get("metrics", {})
            vals[name] = m.get(key, 0.0)
        best_name = max(vals, key=vals.get) if higher_better else min(vals, key=vals.get)
        cells = ""
        for name in bundles:
            v = vals[name]
            cls = " class='cmp-best'" if name == best_name else ""
            fmt_v = f"{v:.2f}" if key == "mape" or key == "directional_acc" else f"{v:.4f}"
            cells += f"<td{cls}>{fmt_v}</td>"
        rows_html += f"<tr><td style='text-align:left; color:#00F2FF; font-weight:bold;'>{label}</td>{cells}</tr>"

    st.markdown(f"<table class='cmp-table'>{header}{rows_html}</table>", unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(0,242,255,0.15); margin:15px 0;'>", unsafe_allow_html=True)

    # ── SECTION 3: BAR CHART COMPARISON ──
    st.markdown("#### 📊 VISUAL COMPARISON")
    chart_col1, chart_col2 = st.columns(2)

    model_names = list(bundles.keys())
    colors_map = {"XGBoost": "#FF3131", "LSTM": "#00F2FF", "GRU": "#FFD700"}
    bar_colors = [colors_map.get(n, "#e0e0e0") for n in model_names]

    with chart_col1:
        mae_vals = [bundles[n].get("metrics", {}).get("mae", 0) for n in model_names]
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor('#0c0e12')
        ax.set_facecolor('#0c0e12')
        bars = ax.bar(model_names, mae_vals, color=bar_colors, edgecolor='#00F2FF', linewidth=0.5, width=0.5)
        for bar, v in zip(bars, mae_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f"{v:.4f}",
                    ha='center', va='bottom', color='#e0e0e0', fontsize=9, fontweight='bold')
        ax.set_ylabel("MAE ↓ (lower is better)", color='#9e9e9e', fontsize=8)
        ax.set_title("MEAN ABSOLUTE ERROR", color='#00F2FF', fontsize=10, pad=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#00F2FF')
        ax.spines['left'].set_color('#00F2FF')
        ax.tick_params(colors='#e0e0e0', labelsize=8)
        plt.tight_layout()
        st.pyplot(fig, transparent=True)

    with chart_col2:
        r2_vals = [bundles[n].get("metrics", {}).get("r2", 0) for n in model_names]
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        fig2.patch.set_facecolor('#0c0e12')
        ax2.set_facecolor('#0c0e12')
        bars2 = ax2.bar(model_names, r2_vals, color=bar_colors, edgecolor='#00F2FF', linewidth=0.5, width=0.5)
        for bar, v in zip(bars2, r2_vals):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{v:.4f}",
                     ha='center', va='bottom', color='#e0e0e0', fontsize=9, fontweight='bold')
        ax2.set_ylabel("R² ↑ (higher is better)", color='#9e9e9e', fontsize=8)
        ax2.set_title("R² SCORE", color='#00F2FF', fontsize=10, pad=8)
        ax2.set_ylim(0, 1.0)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['bottom'].set_color('#00F2FF')
        ax2.spines['left'].set_color('#00F2FF')
        ax2.tick_params(colors='#e0e0e0', labelsize=8)
        plt.tight_layout()
        st.pyplot(fig2, transparent=True)

    st.markdown("<hr style='border-color:rgba(0,242,255,0.15); margin:15px 0;'>", unsafe_allow_html=True)

    # ── SECTION 4: WALK-FORWARD CV ──
    st.markdown("#### 🔄 WALK-FORWARD CROSS-VALIDATION")

    cv_data = {}
    for name, bundle in bundles.items():
        cv = bundle.get("cv_results", [])
        if cv:
            cv_data[name] = cv

    if cv_data:
        # CV Table
        cv_col1, cv_col2 = st.columns([4, 6])
        with cv_col1:
            for name, folds in cv_data.items():
                st.markdown(f"<span style='color:{colors_map.get(name, '#e0e0e0')}; font-weight:bold; font-size:0.85rem;'>{name} CV FOLDS</span>", unsafe_allow_html=True)
                cv_header = "<tr><th>FOLD</th><th>VAL YEAR</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>"
                cv_rows = ""
                for i, fold in enumerate(folds, 1):
                    cv_rows += f"<tr><td>{i}</td><td>{fold['validate_year']}</td><td>{fold['mae']:.4f}</td><td>{fold['rmse']:.4f}</td><td>{fold['r2']:.4f}</td></tr>"
                mean_mae = np.mean([f['mae'] for f in folds])
                mean_rmse = np.mean([f['rmse'] for f in folds])
                mean_r2 = np.mean([f['r2'] for f in folds])
                cv_rows += f"<tr style='border-top:2px solid rgba(0,242,255,0.4);'><td colspan='2' style='color:#FFD700; font-weight:bold;'>MEAN</td><td style='color:#FFD700; font-weight:bold;'>{mean_mae:.4f}</td><td style='color:#FFD700; font-weight:bold;'>{mean_rmse:.4f}</td><td style='color:#FFD700; font-weight:bold;'>{mean_r2:.4f}</td></tr>"
                st.markdown(f"<table class='cmp-table'>{cv_header}{cv_rows}</table>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

        # CV Line Chart
        with cv_col2:
            fig3, ax3 = plt.subplots(figsize=(7, 4))
            fig3.patch.set_facecolor('#0c0e12')
            ax3.set_facecolor('#0c0e12')
            for name, folds in cv_data.items():
                years = [f['validate_year'] for f in folds]
                maes = [f['mae'] for f in folds]
                color = colors_map.get(name, '#e0e0e0')
                ax3.plot(years, maes, 'o-', color=color, label=name, linewidth=2, markersize=6)
                for x, y in zip(years, maes):
                    ax3.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                                 xytext=(0, 10), ha='center', color=color, fontsize=7)
            ax3.set_xlabel("Validation Year", color='#9e9e9e', fontsize=9)
            ax3.set_ylabel("MAE", color='#9e9e9e', fontsize=9)
            ax3.set_title("CV MAE ACROSS VALIDATION YEARS", color='#00F2FF', fontsize=10, pad=8)
            ax3.legend(framealpha=0.1, fontsize=8, labelcolor='#e0e0e0')
            ax3.spines['top'].set_visible(False)
            ax3.spines['right'].set_visible(False)
            ax3.spines['bottom'].set_color('#00F2FF')
            ax3.spines['left'].set_color('#00F2FF')
            ax3.tick_params(colors='#e0e0e0', labelsize=8)
            plt.tight_layout()
            st.pyplot(fig3, transparent=True)
    else:
        st.markdown("<span class='cyan-text'>[INFO] No CV results available.</span>", unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(0,242,255,0.15); margin:15px 0;'>", unsafe_allow_html=True)

    # ── SECTION 5: ALERT QUALITY + CONFIDENCE + NAIVE ──
    st.markdown("#### 🚨 OPERATIONAL METRICS")
    op_col1, op_col2, op_col3 = st.columns(3)

    with op_col1:
        st.markdown("<div style='color:#00F2FF; font-weight:bold; font-size:0.8rem; margin-bottom:8px;'>ALERT QUALITY (XGBoost)</div>", unsafe_allow_html=True)
        am = xgb_bundle.get("alert_metrics", {})
        recall = am.get("recall", 0)
        precision = am.get("precision", 0)
        f1 = am.get("f1", 0)
        far = am.get("false_alarm_rate", 0)

        recall_color = "#00FF88" if recall >= 0.8 else ("#FFD700" if recall >= 0.6 else "#FF3131")
        st.markdown(f"""<div class="kpi-card" style="text-align:left;">
            <div style="line-height:2; font-size:0.78rem;">
                <b style="color:#e0e0e0;">Recall:</b> <span style="color:{recall_color}; font-weight:bold; font-size:1rem;">{recall:.4f}</span><br>
                <b style="color:#e0e0e0;">Precision:</b> <span style="color:#FFD700;">{precision:.4f}</span><br>
                <b style="color:#e0e0e0;">F1 Score:</b> <span style="color:#FFD700;">{f1:.4f}</span><br>
                <b style="color:#e0e0e0;">False Alarm Rate:</b> <span style="color:#FF3131;">{far:.2f}%</span>
            </div>
        </div>""", unsafe_allow_html=True)

    with op_col2:
        st.markdown("<div style='color:#00F2FF; font-weight:bold; font-size:0.8rem; margin-bottom:8px;'>CONFIDENCE BANDS (XGBoost)</div>", unsafe_allow_html=True)
        cb = xgb_bundle.get("confidence_band", {})
        coverage = cb.get("coverage_rate", 0)
        band_width = cb.get("avg_band_width", 0)
        q90 = cb.get("abs_err_q90", 0)

        cov_color = "#00FF88" if coverage >= 0.85 else ("#FFD700" if coverage >= 0.7 else "#FF3131")
        st.markdown(f"""<div class="kpi-card" style="text-align:left;">
            <div style="line-height:2; font-size:0.78rem;">
                <b style="color:#e0e0e0;">Coverage Rate:</b> <span style="color:{cov_color}; font-weight:bold; font-size:1rem;">{coverage:.3f}</span> <span style="color:#555;">(target: 0.90)</span><br>
                <b style="color:#e0e0e0;">Avg Band Width:</b> <span style="color:#FFD700;">{band_width:.2f}</span><br>
                <b style="color:#e0e0e0;">90th %ile Error:</b> <span style="color:#FFD700;">{q90:.2f}</span>
            </div>
        </div>""", unsafe_allow_html=True)

    with op_col3:
        st.markdown("<div style='color:#00F2FF; font-weight:bold; font-size:0.8rem; margin-bottom:8px;'>VS NAIVE BASELINE</div>", unsafe_allow_html=True)
        naive_mae = xgb_bundle.get("naive_mae", 0)
        xgb_mae = xgb_bundle.get("metrics", {}).get("mae", 0)
        improvement = (1 - xgb_mae / naive_mae) * 100 if naive_mae > 0 else 0
        imp_color = "#00FF88" if improvement > 0 else "#FF3131"
        winner = "XGBoost wins" if improvement > 0 else "Naive wins"

        st.markdown(f"""<div class="kpi-card" style="text-align:left;">
            <div style="line-height:2; font-size:0.78rem;">
                <b style="color:#e0e0e0;">Naive MAE (lag-1):</b> <span style="color:#FFD700;">{naive_mae:.4f}</span><br>
                <b style="color:#e0e0e0;">XGBoost MAE:</b> <span style="color:#FF3131; font-weight:bold;">{xgb_mae:.4f}</span><br>
                <b style="color:#e0e0e0;">Improvement:</b> <span style="color:{imp_color}; font-weight:bold; font-size:1rem;">{improvement:+.1f}%</span><br>
                <span style="color:#9e9e9e; font-size:0.7rem;">({winner})</span>
            </div>
        </div>""", unsafe_allow_html=True)

    # ── SECTION 6: FEATURE IMPORTANCE TOP 15 ──
    st.markdown("<hr style='border-color:rgba(0,242,255,0.15); margin:15px 0;'>", unsafe_allow_html=True)
    st.markdown("#### ⚙️ TOP 15 FEATURE DRIVERS (XGBoost)")

    model_obj = xgb_bundle["model"]
    fc = xgb_bundle["feature_columns"]
    importances = model_obj.feature_importances_
    idx = np.argsort(importances)[-15:]
    top_fc = [fc[i] for i in idx]
    top_imp = importances[idx]

    fig4, ax4 = plt.subplots(figsize=(10, 5))
    fig4.patch.set_facecolor('#0c0e12')
    ax4.set_facecolor('#0c0e12')
    bars4 = ax4.barh(top_fc, top_imp, color='#FF3131', edgecolor='#00F2FF', linewidth=0.4)
    for bar, v in zip(bars4, top_imp):
        ax4.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                 f"{v:.4f}", va='center', color='#9e9e9e', fontsize=7)
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.spines['bottom'].set_color('#00F2FF')
    ax4.spines['left'].set_color('#00F2FF')
    ax4.tick_params(colors='#e0e0e0', labelsize=7.5)
    ax4.set_title("FEATURE IMPORTANCE (GAIN)", color='#00F2FF', pad=8, fontsize=10)
    plt.tight_layout()
    st.pyplot(fig4, transparent=True)

@st.cache_data
def get_all_predictions(horizon_wks):
    model = xgb_bundle["model"]
    fc = xgb_bundle["feature_columns"]
    predictions_all = []
    for disease, grp in df.groupby("disease_illness_name"):
        grp = grp.sort_values(["year", "week"]).reset_index(drop=True)
        if len(grp) >= horizon_wks:
            X_mat = _feature_matrix(grp, feature_cols=fc)
            X_pred = X_mat.fillna(0).tail(horizon_wks).values
            raw_preds = np.clip(model.predict(X_pred), 0, None)
            preds = np.clip(np.expm1(raw_preds), 0, None)
            total_pred = int(np.sum(preds))
            if total_pred > 0:
                peak_idx = int(np.argmax(preds))
                predictions_all.append({"Disease": disease, "Predicted_Outbreaks": total_pred, "Peak_Week_Offset": peak_idx})
    pdf = pd.DataFrame(predictions_all)
    if not pdf.empty:
        pdf = pdf.sort_values("Predicted_Outbreaks", ascending=False).reset_index(drop=True)
    return pdf

# =============================================================================
# COMPUTE ALL DATA
# =============================================================================
pred_df = get_all_predictions(horizon_weeks)
total_threats = pred_df["Predicted_Outbreaks"].sum() if not pred_df.empty else 0

# State-wise disease predictions
state_disease_preds = []
if not state_df.empty and not pred_df.empty:
    max_yr = state_df["year"].max()
    recent_s_df = state_df[state_df["year"] == max_yr]
    if recent_s_df.empty: recent_s_df = state_df
    for _, row in pred_df.iterrows():
        d_name, d_outbreaks = row["Disease"], row["Predicted_Outbreaks"]
        s_df = recent_s_df[recent_s_df["disease"] == d_name]
        if not s_df.empty:
            st_totals = s_df.groupby("state")["outbreak_count"].sum()
            t_hist = st_totals.sum()
            if t_hist > 0:
                for st_name, val in st_totals.items():
                    prob_outbreaks = int(d_outbreaks * (val / t_hist))
                    if prob_outbreaks > 0:
                        state_disease_preds.append({
                            "State": st_name, "Disease": d_name,
                            "Outbreaks": prob_outbreaks, "Peak_Week_Offset": row.get("Peak_Week_Offset", 0)
                        })
state_preds_df = pd.DataFrame(state_disease_preds)

# ── VIEW ROUTING ──
if st.session_state.view == "explainability":
    from src.explainability_page import render as render_explainability
    render_explainability(df, xgb_bundle, state_preds_df)
    st.stop()

if st.session_state.view == "models":
    _render_models_page(xgb_bundle, model_meta)
    st.stop()

# Derive PRIMARY EPICENTER from actual state-level predictions (not hardcoded)
if not state_preds_df.empty:
    state_totals_all = state_preds_df.groupby("State")["Outbreaks"].sum()
    top_state = state_totals_all.idxmax()
    # CRITICAL THREAT = top disease FOR the epicenter state
    epicenter_diseases = state_preds_df[state_preds_df["State"] == top_state].sort_values("Outbreaks", ascending=False)
    top_disease = epicenter_diseases.iloc[0]["Disease"]
    top_outbreaks = int(epicenter_diseases.iloc[0]["Outbreaks"])
else:
    top_state = "UNKNOWN"
    top_disease = pred_df.iloc[0]["Disease"] if not pred_df.empty else "NONE"
    top_outbreaks = pred_df.iloc[0]["Predicted_Outbreaks"] if not pred_df.empty else 0

# State-level data for map
if not state_preds_df.empty:
    state_plot_df = state_preds_df.groupby("State")["Outbreaks"].sum().reset_index()
    state_plot_df.columns = ["st_nm", "predicted_cases"]
else:
    state_plot_df = pd.DataFrame(columns=["st_nm", "predicted_cases"])

# =============================================================================
# ROW 2: KPI CARDS
# =============================================================================
kpi1, kpi2, kpi3 = st.columns(3)
with kpi1:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-label">CRITICAL THREAT</div>
        <div class="kpi-value-critical">{top_disease}</div>
        <div class="kpi-sub">Projected: <span class="red-text">{top_outbreaks:,}</span> outbreaks in {top_state}</div>
    </div>""", unsafe_allow_html=True)
with kpi2:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-label">PRIMARY EPICENTER</div>
        <div class="kpi-value-warn">{top_state.upper()}</div>
        <div class="kpi-sub">Highest Outbreak Concentration</div>
    </div>""", unsafe_allow_html=True)
with kpi3:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-label">NATIONAL SURGE</div>
        <div class="kpi-value-info">{total_threats:,}</div>
        <div class="kpi-sub">All Vectors Combined</div>
    </div>""", unsafe_allow_html=True)

# =============================================================================
# ROW 3: 30/70 CINEMATIC GRID — STATE INTEL (LEFT) + MAP (RIGHT)
# =============================================================================
col_left, col_right = st.columns([3, 7])

# ── LEFT: STATE VECTOR INTEL + MODEL COMPARISON ──
with col_left:
    st.markdown("#### 🎯 STATE VECTOR INTEL")

    if not state_preds_df.empty:
        # Sorting: by earliest peak date, then outbreaks desc, then alphabetical
        state_risk = state_preds_df.groupby("State").agg(
            Outbreaks=("Outbreaks", "sum"),
            Earliest_Peak=("Peak_Week_Offset", "min")
        ).reset_index().sort_values(
            ["Earliest_Peak", "Outbreaks", "State"],
            ascending=[True, False, True]
        ).reset_index(drop=True)

        log_html = "<div style='max-height:450px; overflow-y:auto; font-family:Courier New; font-size:0.78rem; padding:10px; background:rgba(0,242,255,0.03); border:1px solid rgba(0,242,255,0.25); border-radius:6px;'>"
        for rank, (_, row) in enumerate(state_risk.iterrows(), start=1):
            st_name = row["State"].upper()
            total_st_outbreaks = int(row["Outbreaks"])
            rc = "red-text" if total_st_outbreaks > 1000 else ("amber-text" if total_st_outbreaks > 200 else "cyan-text")

            # Diseases for this state sorted by peak date, then outbreaks, then name
            st_df = state_preds_df[state_preds_df["State"] == row["State"]].sort_values(
                ["Peak_Week_Offset", "Outbreaks", "Disease"],
                ascending=[True, False, True]
            )

            log_html += f"<div style='margin-bottom:10px; border-bottom:1px solid rgba(0,242,255,0.12); padding-bottom:6px;'>"
            log_html += f"<span class='{rc}'>#{rank} {st_name} [{total_st_outbreaks:,} TOTAL OUTBREAKS]</span><br>"

            for _, d_row in st_df.iterrows():
                d_name = d_row['Disease'].upper()
                d_outbreaks = int(d_row['Outbreaks'])
                p_offset = int(d_row['Peak_Week_Offset'])

                start_date = simulated_today + datetime.timedelta(days=p_offset * 7)
                end_date = start_date + datetime.timedelta(days=7)
                w_start = start_date.strftime('%d %b')
                w_end = end_date.strftime('%d %b %Y')

                log_html += f"<span style='color:#555'>&nbsp;&nbsp;↳</span> <span class='cyan-text'>{d_name}</span> <span style='color:#9e9e9e'>({d_outbreaks:,})</span>"
                log_html += f" <span style='color:#555'>|</span> <span class='amber-text' style='font-size:0.7rem;'>PEAK: {w_start} – {w_end}</span><br>"

            log_html += "</div>"
        log_html += "</div>"
        st.markdown(log_html, unsafe_allow_html=True)
    else:
        st.markdown("<span class='cyan-text'>[INFO] NO STATE DATA.</span>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 🔬 MODEL COMPARISON")

    # Extract model scores — keys are lowercase to match model_metadata.json
    xgb_meta = model_meta.get("xgboost", {})
    lstm_meta = model_meta.get("lstm", {})
    gru_meta = model_meta.get("gru", {})

    xgb_r2  = xgb_meta.get("r2", 0.0);  xgb_mae  = xgb_meta.get("mae", 0.0)
    lstm_r2 = lstm_meta.get("r2", 0.0);  lstm_mae = lstm_meta.get("mae", 0.0)
    gru_r2  = gru_meta.get("r2", 0.0);   gru_mae  = gru_meta.get("mae", 0.0)

    # Determine best
    all_r2 = {"xgb": xgb_r2, "lstm": lstm_r2, "gru": gru_r2}
    all_mae = {"xgb": xgb_mae, "lstm": lstm_mae, "gru": gru_mae}
    best_r2 = max(all_r2, key=all_r2.get)
    best_mae = min(all_mae, key=all_mae.get)

    def fmt(val, key, best_key):
        cls = " class='cmp-best'" if key == best_key else ""
        return f"<td{cls}>{val:.4f}</td>"

    table_html = f"""
    <table class="cmp-table">
        <tr><th>MODEL</th><th>R² SCORE ↑</th><th>MAE ↓</th></tr>
        <tr><td style="color:#FF3131; font-weight:bold;">⚡ XGBOOST</td>{fmt(xgb_r2,'xgb',best_r2)}{fmt(xgb_mae,'xgb',best_mae)}</tr>
        <tr><td style="color:#00F2FF;">🧠 LSTM</td>{fmt(lstm_r2,'lstm',best_r2)}{fmt(lstm_mae,'lstm',best_mae)}</tr>
        <tr><td style="color:#00F2FF;">🧠 GRU</td>{fmt(gru_r2,'gru',best_r2)}{fmt(gru_mae,'gru',best_mae)}</tr>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)

# ── RIGHT: GEOSPATIAL THREAT MAP ──
with col_right:
    st.markdown("#### 🗺️ GEOSPATIAL THREAT MATRIX")

    GEOJSON_URL = "https://raw.githubusercontent.com/geohacker/india/master/state/india_telengana.geojson"
    LOCAL_GEOJSON = os.path.join("data", "india_states.geojson")

    # Download once if not exists, skip python JSON parsing completely
    if not os.path.exists(LOCAL_GEOJSON):
        import urllib.request
        urllib.request.urlretrieve(GEOJSON_URL, LOCAL_GEOJSON)

    @st.cache_data
    def build_map_html(plot_data, horizon_label):
        """Build map and return raw HTML string (cached by data)."""
        m = folium.Map(
            location=[22.0, 79.0], zoom_start=4.2,
            tiles="CartoDB dark_matter",
            zoom_control=False, scrollWheelZoom=False, dragging=False
        )
        folium.Choropleth(
            geo_data=LOCAL_GEOJSON, name="choropleth",
            data=pd.DataFrame(plot_data), columns=["st_nm", "predicted_cases"],
            key_on="feature.properties.NAME_1",
            fill_color="YlOrRd", fill_opacity=0.75, line_opacity=0.4,
            line_color="#00F2FF",
            legend_name=f"Threat Level ({horizon_label})"
        ).add_to(m)
        html = m._repr_html_()
        return f"""<div style="border:1px solid rgba(0,242,255,0.3); border-radius:8px; overflow:hidden;
                    box-shadow:0 4px 15px rgba(0,242,255,0.1);">{html}</div>"""

    try:
        plot_data = state_plot_df.to_dict('list')
        wrapped = build_map_html(plot_data, horizon_selection)
        components.html(wrapped, height=650)
    except Exception:
        st.warning("[WARNING] MAP OFFLINE. TABULAR FALLBACK.")
        st.dataframe(state_plot_df.sort_values("predicted_cases", ascending=False).reset_index(drop=True), use_container_width=True)

# =============================================================================
# ROW 4: XGBOOST EXPLAINABILITY (FULL WIDTH — EPI-CURVE REMOVED)
# =============================================================================
st.markdown("<hr style='border-color:rgba(0,242,255,0.2); margin:15px 0 10px 0;'>", unsafe_allow_html=True)

st.markdown("#### ⚙️ XGBOOST FEATURE DRIVERS")

if xgb_bundle is not None:
    col_chart, col_metrics = st.columns([7, 3])

    with col_chart:
        model = xgb_bundle["model"]
        fc = xgb_bundle["feature_columns"]
        importances = model.feature_importances_
        idx = np.argsort(importances)[-8:]
        top_fc = [fc[i] for i in idx]
        top_imp = importances[idx]

        plt.style.use('dark_background')
        fig2, ax2 = plt.subplots(figsize=(9, 3.2))
        fig2.patch.set_facecolor('#0c0e12')
        ax2.set_facecolor('#0c0e12')
        ax2.barh(top_fc, top_imp, color='#FF3131', edgecolor='#00F2FF', linewidth=0.4)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['bottom'].set_color('#00F2FF')
        ax2.spines['left'].set_color('#00F2FF')
        ax2.tick_params(colors='#e0e0e0', labelsize=7)
        ax2.set_title("TOP FEATURE DRIVERS", color="#00F2FF", pad=6, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig2, transparent=True)

    with col_metrics:
        # XGBoost Metrics — read from live metadata
        xgb_metrics = model_meta.get("xgboost", {})
        mae = xgb_metrics.get("mae", 0.0)
        r2 = xgb_metrics.get("r2", 0.0)

        st.metric(label="XGB MAE", value=f"{mae:.4f}")
        st.metric(label="XGB R²", value=f"{r2:.4f}")
