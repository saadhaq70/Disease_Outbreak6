
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from src.models import _feature_matrix

# ── Feature Explanation Dictionary ──
FEAT = {
    "outbreak_count_lag_1":  ("Last week had active outbreaks — disease is currently spreading",                  "1-week lagged outbreak count"),
    "outbreak_count_lag_2":  ("Outbreaks were reported 2 weeks ago — transmission chain is active",              "2-week lagged outbreak count"),
    "outbreak_count_lag_3":  ("Outbreak activity 3 weeks ago is still influencing the trend",                    "3-week lagged outbreak count"),
    "outbreak_count_lag_4":  ("Past month's outbreak level is a key driver",                                     "4-week lagged outbreak count"),
    "outbreak_count_lag_8":  ("Outbreak pattern from 2 months ago is repeating",                                 "8-week lagged outbreak count"),
    "outbreak_count_lag_12": ("3-month historical outbreak pattern detected",                                    "12-week lagged outbreak count"),
    "outbreak_count_lag_26": ("6-month seasonal cycle — biannual peak pattern detected",                         "26-week (half-year) lagged count"),
    "outbreak_count_lag_52": ("Same time last year had similar outbreak activity",                                "52-week (annual) lagged count"),
    "cases_lag_1":           ("High number of cases last week indicates active transmission",                    "1-week lagged case count"),
    "cases_lag_2":           ("Elevated case count 2 weeks ago shows sustained spread",                          "2-week lagged case count"),
    "cases_lag_4":           ("Case count from past month driving the forecast",                                 "4-week lagged case count"),
    "cases_lag_8":           ("2-month case pattern shows ongoing burden",                                       "8-week lagged case count"),
    "cases_lag_12":          ("3-month case trend feeding the prediction",                                       "12-week lagged case count"),
    "cases_lag_26":          ("Half-year case history shows seasonal burden",                                    "26-week lagged case count"),
    "cases_lag_52":          ("Same period last year had high case load",                                        "52-week lagged case count"),
    "deaths_lag_1":          ("Deaths reported last week — indicates severe outbreak",                           "1-week lagged death count"),
    "deaths_lag_4":          ("Deaths in the past month signal disease severity",                                "4-week lagged death count"),
    "rolling_mean_4":        ("Recent 4-week average shows elevated activity",                                   "4-week backward rolling mean"),
    "rolling_mean_8":        ("2-month average indicates sustained outbreak level",                               "8-week backward rolling mean"),
    "rolling_mean_12":       ("3-month trend shows persistent activity",                                         "12-week backward rolling mean"),
    "rolling_std_4":         ("High variability in recent weeks — outbreak is volatile",                          "4-week rolling standard deviation"),
    "rolling_std_8":         ("2-month variability is elevated",                                                  "8-week rolling standard deviation"),
    "rolling_std_12":        ("3-month variability shows instability",                                            "12-week rolling standard deviation"),
    "rolling_max_4":         ("Recent peak in past 4 weeks was high",                                            "4-week rolling max"),
    "rolling_max_8":         ("Peak in past 2 months was significant",                                           "8-week rolling max"),
    "rolling_max_12":        ("Peak in past 3 months was notable",                                               "12-week rolling max"),
    "rolling_min_4":         ("Even the minimum in past 4 weeks was notable",                                    "4-week rolling min"),
    "rolling_sum_4":         ("Total outbreak burden over past month is significant",                             "4-week rolling sum"),
    "rolling_sum_8":         ("2-month cumulative outbreak burden is high",                                       "8-week rolling sum"),
    "rolling_sum_12":        ("3-month cumulative burden is substantial",                                         "12-week rolling sum"),
    "ewma_mean_4":           ("Exponentially-weighted recent trend shows rising activity",                        "4-span EWMA (recent-biased avg)"),
    "ewma_mean_8":           ("Medium-term weighted trend is elevated",                                           "8-span EWMA"),
    "week_sin":              ("Current week of year matches known seasonal peak timing",                          "Sine encoding of ISO week (annual cycle)"),
    "week_cos":              ("Seasonal calendar position aligns with outbreak pattern",                          "Cosine encoding of ISO week"),
    "week_sin2":             ("Second-harmonic seasonality — biannual peak detected",                             "2nd Fourier harmonic (sine)"),
    "week_cos2":             ("Biannual seasonal component active",                                               "2nd Fourier harmonic (cosine)"),
    "week_sin3":             ("Third-harmonic sub-seasonal pattern",                                              "3rd Fourier harmonic (sine)"),
    "week_cos3":             ("Sub-seasonal oscillation pattern",                                                  "3rd Fourier harmonic (cosine)"),
    "month":                 ("Current month has historically high disease activity",                              "Derived month (1-12) from ISO week"),
    "quarter":               ("This quarter is seasonally active for outbreaks",                                   "Calendar quarter (1-4)"),
    "is_monsoon":            ("Monsoon season — ideal conditions for waterborne/vector disease spread",            "Binary flag: ISO weeks 22-38"),
    "is_post_monsoon":       ("Post-monsoon period — residual breeding sites and stagnant water",                  "Binary flag: ISO weeks 39-47"),
    "years_from_start":      ("Long-term trend: disease burden changing over years",                               "Year offset from 2009"),
    "is_covid_era":          ("COVID era (2020-21) disrupted normal surveillance patterns",                        "Binary flag: year in {2020, 2021}"),
    "week_over_week_change": ("Week-over-week change shows rapid shift in activity",                              "(lag1 - lag2) / (lag2 + ε)"),
    "momentum_4":            ("Short-term momentum exceeds medium-term — acceleration signal",                     "rolling_mean_4 / rolling_mean_8"),
    "trend_slope_4":         ("4-week linear trend is rising — outbreak building up",                              "OLS slope over lag 1-4"),
    "trend_slope_8":         ("8-week linear trend direction is significant",                                      "OLS slope over lag 1-8"),
    "hist_mean_same_week":   ("This week historically sees outbreaks for this disease",                            "Expanding-window mean for same ISO week (past years only)"),
    "hist_std_same_week":    ("Historical variability for this week is high",                                      "Expanding-window std for same ISO week"),
    "hist_max_same_week":    ("Historical peak for this week was significant",                                     "Expanding-window max for same ISO week"),
    "z_score_vs_hist":       ("Current level is well above historical normal for this week",                       "(lag1 - hist_mean) / (hist_std + ε)"),
    "ratio_vs_hist":         ("Current activity vs. historical average ratio is elevated",                         "lag1 / (hist_mean + ε)"),
    "consecutive_rising_weeks": ("Outbreaks have been rising for multiple consecutive weeks",                      "Count of consecutive lag-over-lag increases (max 3)"),
    "yoy_growth_rate":       ("Year-over-year growth — this year is worse than last year at this time",            "(lag1 - lag52) / (lag52 + ε), clipped"),
    "epidemic_acceleration": ("Outbreak is accelerating — short-term exceeds medium-term average",                 "rolling_mean_4 - rolling_mean_8"),
    "coeff_of_variation":    ("High variability relative to mean — explosive outbreak pattern",                    "rolling_std_4 / (rolling_mean_4 + ε)"),
    "lag_ratio_1_4":         ("Last week was much higher than the monthly average — spike detected",               "lag1 / (lag4 + ε)"),
    "lag_ratio_1_26":        ("Current activity far exceeds 6-month-ago level",                                    "lag1 / (lag26 + ε)"),
    "lag_ratio_1_52":        ("Current activity exceeds same period last year",                                    "lag1 / (lag52 + ε)"),
    "zero_weeks_count_4":    ("Disease was dormant recently — sudden emergence is concerning",                     "Count of zero-outbreak weeks in lag 1-4"),
    "monsoon_x_trend":       ("Rising trend during monsoon amplifies risk for this disease",                       "is_monsoon × trend_slope_4"),
    "monsoon_x_rolling":     ("Monsoon-season activity level is elevated",                                         "is_monsoon × rolling_mean_4"),
    "is_hist_peak_season":   ("This is historically peak season for this disease",                                 "hist_mean ≥ 75th percentile flag"),
    "cum_outbreaks_ytd":     ("Year-to-date outbreak burden is already high",                                      "Cumulative outbreaks this year (shift-1 safe)"),
    "hist_avg_ytd":          ("Historical YTD average provides baseline context",                                  "Expanding mean of cum_outbreaks_ytd for same week"),
    "ytd_vs_historical_avg": ("This year's YTD burden exceeds historical average",                                 "(cum_ytd - hist_avg_ytd) / (hist_avg_ytd + ε)"),
    "cases_per_outbreak_lag1": ("Each outbreak last week had high case count — severe transmission",               "cases_lag1 / (outbreak_lag1 + ε)"),
    "rising_phase_flag":     ("Both trend and acceleration are positive — classic epidemic growth phase",           "trend_slope_4 > 0 AND epidemic_acceleration > 0"),
    "epidemic_doubling_ratio": ("Short-term average is doubling relative to medium-term — exponential growth",     "rolling_mean_4 / (rolling_mean_8 + ε)"),
    "above_hist_avg_lag1":   ("Last week exceeded the historical average for this period",                          "Binary: lag1 > hist_mean_same_week"),
    "above_2x_hist_lag1":    ("Last week was DOUBLE the historical average — major anomaly",                        "Binary: lag1 > 2 × hist_mean_same_week"),
    "global_outbreaks_lag1": ("Multiple diseases surging simultaneously across the country",                       "Sum of lag1 outbreaks across ALL diseases"),
    "volatility_z_score":    ("Recent outbreak deviates sharply from the short-term average",                       "(lag1 - rolling_mean_4) / (rolling_std_4 + ε)"),
    "lag_interaction":       ("Combined signal from last two weeks is strong",                                      "lag1 × lag2 interaction term"),
    "recent_trajectory":     ("Short-term trend significantly differs from 3-month average",                        "rolling_mean_4 / (rolling_mean_12 + ε)"),
    "year":                  ("The current year's overall disease landscape",                                       "Calendar year"),
    "week":                  ("Current ISO week number",                                                             "ISO week of year"),
}


def _get_explanation(feat_name):
    """Look up explanation; handle disease_* dummies and unknown features."""
    if feat_name in FEAT:
        return FEAT[feat_name]
    if feat_name.startswith("disease_"):
        disease_name = feat_name.replace("disease_", "").replace("_", " ")
        return (
            f"This disease type ({disease_name}) has a characteristic outbreak baseline",
            f"One-hot indicator for {disease_name}",
        )
    clean = feat_name.replace("_", " ")
    return (f"Feature '{clean}' is influencing the prediction", feat_name)


def render(df, xgb_bundle, state_preds_df):
    """Render the full explainability view. Called from app.py."""

    # ── Extra CSS for this view ──
    st.markdown("""<style>
        .disease-card {
            background:rgba(0,242,255,0.04); border:1px solid rgba(0,242,255,0.25);
            border-radius:8px; padding:18px 20px; margin-bottom:18px;
            box-shadow:0 0 15px rgba(0,242,255,0.06);
        }
        .state-header {
            color:#FFD700; font-size:1rem; font-weight:bold; margin:20px 0 8px 0;
            padding:8px 12px; border-left:3px solid #FFD700;
            background:rgba(255,215,0,0.05);
        }
        .reason-table { width:100%; border-collapse:collapse; font-size:0.8rem; margin-top:10px; }
        .reason-table th {
            background:rgba(0,242,255,0.1); color:#00F2FF; padding:8px 10px;
            text-align:left; border:1px solid rgba(0,242,255,0.25); font-size:0.72rem; letter-spacing:0.8px;
        }
        .reason-table td {
            padding:8px 10px; border:1px solid rgba(0,242,255,0.12); color:#e0e0e0;
            vertical-align:top; line-height:1.4;
        }
        .reason-table tr:hover { background:rgba(0,242,255,0.04); }
        .impact-up { color:#FF3131; font-weight:bold; }
        .impact-down { color:#00FF88; font-weight:bold; }
    </style>""", unsafe_allow_html=True)

    # ── Back button ──
    if st.button("◀ BACK TO WAR ROOM", type="primary"):
        st.session_state.view = "dashboard"
        st.rerun()

    # ── Header ──
    st.markdown("""<div style="border-bottom:1px solid rgba(0,242,255,0.4); padding-bottom:8px; margin-bottom:15px;">
        <span style="color:#00F2FF; font-size:1.2rem; font-weight:bold;">🔍 EXPLAINABILITY INTEL</span>
        &nbsp;&nbsp;
        <span style="color:#9e9e9e; font-size:0.85rem;">PER-DISEASE OUTBREAK REASONING — SAME ORDER AS STATE INTEL</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("""<div style="color:#9e9e9e; font-size:0.8rem; margin-bottom:15px; padding:10px; border:1px solid rgba(0,242,255,0.15); border-radius:6px; background:rgba(0,242,255,0.03);">
        For each disease, the model's <span class="cyan-text">top prediction drivers</span> are extracted using
        XGBoost's tree-path decomposition (equivalent to TreeSHAP). The <span class="amber-text">simple explanation</span>
        tells you WHY in plain English, while the <span style="color:#9e9e9e;">technical column</span> shows the exact
        feature and its contribution value.
        <br><span style="color:#FF3131;">▲ Red = pushing outbreaks UP</span> &nbsp;|&nbsp;
        <span style="color:#00FF88;">▼ Green = suppressing outbreaks</span>
    </div>""", unsafe_allow_html=True)

    if state_preds_df is None or state_preds_df.empty:
        st.warning("[NO STATE PREDICTIONS] No data to explain.")
        return

    # ── Setup model ──
    model = xgb_bundle["model"]
    fc = xgb_bundle["feature_columns"]
    booster = model.get_booster()
    non_dummy_indices = [i for i, name in enumerate(fc) if not name.startswith("disease_")]

    # ── Precompute contributions for ALL diseases in state_preds_df ──
    # This lets us compute the AVERAGE and then find what's UNIQUE per disease
    unique_diseases = state_preds_df["Disease"].unique().tolist()
    disease_contribs = {}  # disease -> full contrib vector (non-dummy only)
    disease_features = {}  # disease -> feature matrix row

    for disease in unique_diseases:
        grp = df[df["disease_illness_name"] == disease].sort_values(["year", "week"])
        if len(grp) < 2:
            continue
        latest = grp.tail(1)
        X = _feature_matrix(latest, feature_cols=fc)
        dmatrix = xgb.DMatrix(X.values, feature_names=list(X.columns))
        contribs = booster.predict(dmatrix, pred_contribs=True)
        contrib_values = contribs[0][:-1]
        disease_contribs[disease] = np.array([contrib_values[i] for i in non_dummy_indices])
        disease_features[disease] = X

    if not disease_contribs:
        st.warning("[NO CONTRIBUTIONS] Could not compute feature drivers.")
        return

    # Mean contribution across all diseases (baseline)
    all_contribs = np.stack(list(disease_contribs.values()))
    mean_contribs = all_contribs.mean(axis=0)

    # ── Order: same as State Intel (date → outbreaks → alpha) ──
    state_order = state_preds_df.groupby("State").agg(
        Outbreaks=("Outbreaks", "sum"),
        Earliest_Peak=("Peak_Week_Offset", "min")
    ).reset_index().sort_values(
        ["Earliest_Peak", "Outbreaks", "State"],
        ascending=[True, False, True]
    )["State"].tolist()

    # ── Display grouped by state ──
    for state in state_order:
        state_rows = state_preds_df[state_preds_df["State"] == state].sort_values(
            ["Peak_Week_Offset", "Outbreaks", "Disease"],
            ascending=[True, False, True]
        )

        st.markdown(f'<div class="state-header">📍 {state.upper()}</div>', unsafe_allow_html=True)

        for _, row in state_rows.iterrows():
            disease = row["Disease"]
            outbreaks = int(row["Outbreaks"])

            if disease not in disease_contribs:
                continue

            contribs_nd = disease_contribs[disease]
            X = disease_features[disease]

            # DEVIATION from average = what's UNIQUE to this disease
            deviation = contribs_nd - mean_contribs

            # Top 6 features by absolute deviation (what makes THIS disease different)
            dev_ranked = sorted(range(len(deviation)), key=lambda i: abs(deviation[i]), reverse=True)[:6]

            card_html = f"""<div class="disease-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <span style="color:#FF3131; font-size:1.05rem; font-weight:bold;">🦠 {disease.upper()}</span>
                <span style="color:#FFD700; font-size:0.85rem; font-weight:bold;">
                    {outbreaks:,} OUTBREAKS PREDICTED
                </span>
            </div>
            <table class="reason-table">
                <tr>
                    <th style="width:5%;">#</th>
                    <th style="width:3%;">⬍</th>
                    <th style="width:48%;">SIMPLE EXPLANATION</th>
                    <th style="width:44%;">TECHNICAL DRIVER</th>
                </tr>"""

            for rank, local_idx in enumerate(dev_ranked, 1):
                feat_idx = non_dummy_indices[local_idx]
                feat_name = fc[feat_idx]
                feat_value = float(X.iloc[0, feat_idx]) if feat_idx < X.shape[1] else 0.0
                contribution = float(contribs_nd[local_idx])
                dev_val = float(deviation[local_idx])
                simple, technical = _get_explanation(feat_name)

                if contribution > 0:
                    arrow = "<span class='impact-up'>▲</span>"
                    direction_note = "drives outbreaks up"
                else:
                    arrow = "<span class='impact-down'>▼</span>"
                    direction_note = "suppresses outbreaks"

                # Show whether this is unusually high or low vs other diseases
                if dev_val > 0.01:
                    unique_tag = "<span style='color:#FF3131; font-size:0.65rem;'> [UNUSUALLY HIGH vs others]</span>"
                elif dev_val < -0.01:
                    unique_tag = "<span style='color:#00FF88; font-size:0.65rem;'> [UNUSUALLY LOW vs others]</span>"
                else:
                    unique_tag = ""

                card_html += f"""
                <tr>
                    <td style="color:#00F2FF; font-weight:bold;">{rank}</td>
                    <td>{arrow}</td>
                    <td style="color:#e0e0e0;">{simple}{unique_tag}</td>
                    <td>
                        <span style="color:#00F2FF; font-size:0.72rem;">{feat_name}</span>
                        <span style="color:#555;"> = </span>
                        <span style="color:#FFD700;">{feat_value:.2f}</span>
                        <br>
                        <span style="color:#9e9e9e; font-size:0.68rem;">
                            {technical} | contribution: {contribution:+.3f} ({direction_note})
                        </span>
                    </td>
                </tr>"""

            card_html += "</table></div>"
            st.markdown(card_html, unsafe_allow_html=True)

