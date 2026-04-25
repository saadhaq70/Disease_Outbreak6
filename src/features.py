
import os
import json
import logging
import argparse
from typing import List, Tuple
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from src import MIN_YEAR, MAX_YEAR, HOLDOUT_YEAR

np.random.seed(42)

# ─── Logging ──────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join("logs", "pipeline.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
MONSOON_WEEKS:           Tuple[int, int] = (22, 38)
POST_MONSOON_WEEKS:      Tuple[int, int] = (39, 47)
MIN_EVENTS_FOR_MODELING: int             = 100

# N1: Added 26 (6-month lag) — captures biannual seasonal peaks for
# dengue/malaria which peak during AND just after the two monsoon seasons
LAG_WINDOWS:     List[int] = [1, 2, 3, 4, 8, 12, 26, 52]
ROLLING_WINDOWS: List[int] = [4, 8, 12]
EPSILON:         float      = 1e-3

_DROP = frozenset({
    "disease_illness_name", "year", "week",
    "outbreak_count", "cases", "deaths", "date",
})


# ─── Private helpers ──────────────────────────────────────────────────────────

def _iso_date(year: int, week: int) -> str:
    try:
        return datetime.fromisocalendar(int(year), int(week), 1).date().isoformat()
    except (ValueError, AttributeError):
        return (
            datetime(int(year), 1, 1) + timedelta(weeks=max(0, int(week) - 1))
        ).date().isoformat()


def _vectorized_ols_slope(y_mat: np.ndarray, x: np.ndarray) -> np.ndarray:
    y    = np.nan_to_num(y_mat.astype(float), nan=0.0)
    xc   = x - x.mean()
    ss_x = float((xc ** 2).sum())
    if ss_x < 1e-12:
        return np.zeros(y.shape[0])
    return (y * xc).sum(axis=1) / ss_x


# ─── Aggregation ──────────────────────────────────────────────────────────────

def build_national_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    assert df is not None and not df.empty, "Input DataFrame is empty"

    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    cases_col   = "cases_clean"        if "cases_clean"        in df.columns else "cases"
    deaths_col  = "deaths_clean"       if "deaths_clean"       in df.columns else "deaths"

    agg = (
        df.groupby(["year", "week", disease_col], as_index=False)
        .agg(
            outbreak_count=("year",      "count"),
            total_cases   =(cases_col,   "sum"),
            total_deaths  =(deaths_col,  "sum"),
        )
        .rename(columns={disease_col: "disease"})
    )
    agg = agg[(agg["year"] >= MIN_YEAR) & (agg["year"] <= MAX_YEAR)].copy()
    logger.info(
        "National series: %d rows | %d diseases | years %d–%d",
        len(agg), agg["disease"].nunique(),
        int(agg["year"].min()), int(agg["year"].max()),
    )
    return agg


def build_state_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    assert df is not None and not df.empty, "Input DataFrame is empty"

    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    state_col   = "state_normalized"   if "state_normalized"   in df.columns else "state"
    cases_col   = "cases_clean"        if "cases_clean"        in df.columns else "cases"
    deaths_col  = "deaths_clean"       if "deaths_clean"       in df.columns else "deaths"

    agg = (
        df.groupby(["year", "week", state_col, disease_col], as_index=False)
        .agg(
            outbreak_count=("year",     "count"),
            total_cases   =(cases_col,  "sum"),
            total_deaths  =(deaths_col, "sum"),
        )
        .rename(columns={disease_col: "disease", state_col: "state"})
    )
    agg = agg[(agg["year"] >= MIN_YEAR) & (agg["year"] <= MAX_YEAR)].copy()
    logger.info("State series: %d rows", len(agg))
    return agg


def build_complete_index(series_df: pd.DataFrame) -> pd.DataFrame:
    if series_df.empty:
        return series_df

    diseases = series_df["disease"].unique()
    min_year = int(series_df["year"].min())
    max_year = int(series_df["year"].max())

    year_week_pairs = []
    for y in range(min_year, max_year + 1):
        # December 28th is always guaranteed to fall in the last ISO week of the year
        max_week = datetime(y, 12, 28).isocalendar()[1]
        start_week = 25 if y == 2009 else 1
        for w in range(start_week, max_week + 1):
            year_week_pairs.append((y, w))

    full_idx_tuples = [
        (d, y, w) for d in diseases for (y, w) in year_week_pairs
    ]
    full_idx = pd.MultiIndex.from_tuples(
        full_idx_tuples, names=["disease", "year", "week"]
    )
    full_df = pd.DataFrame(index=full_idx).reset_index()
    merged  = full_df.merge(series_df, on=["disease", "year", "week"], how="left")

    for col in ["outbreak_count", "total_cases", "total_deaths"]:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)

    merged["date"] = [
        _iso_date(int(y), int(w))
        for y, w in zip(merged["year"], merged["week"])
    ]
    logger.info("After completing index: %d rows", len(merged))
    return merged


# ─── Feature engineering steps ────────────────────────────────────────────────

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    assert "year" in df.columns and "week" in df.columns
    df = df.copy()
    df["week_sin"]         = np.sin(2 * math.pi * df["week"] / 52)
    df["week_cos"]         = np.cos(2 * math.pi * df["week"] / 52)
    df["month"]            = ((df["week"] - 1) // 4 + 1).clip(1, 12)
    df["quarter"]          = ((df["month"] - 1) // 3 + 1)
    df["is_monsoon"]       = df["week"].between(*MONSOON_WEEKS).astype(int)
    df["is_post_monsoon"]  = df["week"].between(*POST_MONSOON_WEEKS).astype(int)
    df["years_from_start"] = df["year"] - MIN_YEAR
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lag features via groupby().shift(N) within each disease group.
    shift(N) at position T gives the value at T-N — no leakage possible.

    NOTE: LAG_WINDOWS now includes 26, so outbreak_count_lag_26 and
    cases_lag_26 are automatically generated here.
    """
    df = (
        df.copy()
        .sort_values(["disease", "year", "week"])
        .reset_index(drop=True)
    )
    g = df.groupby("disease", sort=False)

    for lag in LAG_WINDOWS:
        df[f"outbreak_count_lag_{lag}"] = g["outbreak_count"].shift(lag)
        df[f"cases_lag_{lag}"]          = g["total_cases"].shift(lag)

    df["deaths_lag_1"] = g["total_deaths"].shift(1)
    df["deaths_lag_4"] = g["total_deaths"].shift(4)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rolling window statistics over PAST data only.
    shift(1) before rolling ensures the current week is never in the window.
    """
    df = (
        df.copy()
        .sort_values(["disease", "year", "week"])
        .reset_index(drop=True)
    )
    shifted = df.groupby("disease", sort=False)["outbreak_count"].shift(1)

    for window in ROLLING_WINDOWS:
        rolling = (
            shifted
            .groupby(df["disease"], sort=False)
            .rolling(window, min_periods=1)
        )
        df[f"rolling_mean_{window}"] = rolling.mean().reset_index(level=0, drop=True)
        df[f"rolling_std_{window}"]  = rolling.std().fillna(0).reset_index(level=0, drop=True)
        df[f"rolling_max_{window}"]  = rolling.max().reset_index(level=0, drop=True)
        df[f"rolling_min_{window}"]  = rolling.min().reset_index(level=0, drop=True)
        df[f"rolling_sum_{window}"]  = rolling.sum().reset_index(level=0, drop=True)

    return df


def add_ewma_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Exponentially Weighted Moving Average over PAST data only.
    Captures recent jumps better than simple rolling mean.
    """
    df = (
        df.copy()
        .sort_values(["disease", "year", "week"])
        .reset_index(drop=True)
    )
    shifted = df.groupby("disease", sort=False)["outbreak_count"].shift(1)

    for span in [4, 8]:
        ewma = (
            shifted
            .groupby(df["disease"], sort=False)
            .ewm(span=span, adjust=False)
        )
        # We need to fillna since the very first shifted row will be NaN
        df[f"ewma_mean_{span}"] = ewma.mean().fillna(0.0).reset_index(level=0, drop=True)

    return df


def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = (
        df.copy()
        .sort_values(["disease", "year", "week"])
        .reset_index(drop=True)
    )

    lag1 = df["outbreak_count_lag_1"].fillna(0)
    lag2 = df["outbreak_count_lag_2"].fillna(0)
    df["week_over_week_change"] = (lag1 - lag2) / (lag2 + EPSILON)

    if {"rolling_mean_4", "rolling_mean_8"}.issubset(df.columns):
        df["momentum_4"] = df["rolling_mean_4"] / (df["rolling_mean_8"] + EPSILON)
    else:
        df["momentum_4"] = 0.0

    cols_4 = [f"outbreak_count_lag_{i}" for i in [4, 3, 2, 1]]
    cols_8 = [f"outbreak_count_lag_{i}" for i in [8, 4, 3, 2, 1]]

    if all(c in df.columns for c in cols_4):
        df["trend_slope_4"] = _vectorized_ols_slope(
            df[cols_4].values, np.arange(len(cols_4), dtype=float)
        )
    else:
        df["trend_slope_4"] = 0.0

    if all(c in df.columns for c in cols_8):
        df["trend_slope_8"] = _vectorized_ols_slope(
            df[cols_8].values, np.arange(len(cols_8), dtype=float)
        )
    else:
        df["trend_slope_8"] = 0.0

    return df


def add_historical_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare current week against same-week patterns from all prior years.
    LEAKAGE PREVENTION: for (disease, year=Y, week=W), only years < Y contribute.
    """
    _hist_cols = [
        "hist_mean_same_week", "hist_std_same_week", "hist_max_same_week",
        "z_score_vs_hist", "ratio_vs_hist",
    ]
    df = df.copy()
    df = df.drop(columns=[c for c in _hist_cols if c in df.columns])
    df = df.sort_values(["disease", "year", "week"]).reset_index(drop=True)

    yearly = (
        df.groupby(["disease", "year", "week"], as_index=False)["outbreak_count"]
        .mean()
        .sort_values(["disease", "week", "year"])
        .reset_index(drop=True)
    )

    yearly["hist_mean_same_week"] = (
        yearly.groupby(["disease", "week"])["outbreak_count"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )
    yearly["hist_std_same_week"] = (
        yearly.groupby(["disease", "week"])["outbreak_count"]
        .transform(lambda s: s.shift(1).expanding().std().fillna(0))
    )
    yearly["hist_max_same_week"] = (
        yearly.groupby(["disease", "week"])["outbreak_count"]
        .transform(lambda s: s.shift(1).expanding().max())
    )

    hist_df = yearly[[
        "disease", "year", "week",
        "hist_mean_same_week", "hist_std_same_week", "hist_max_same_week",
    ]]

    df = df.merge(hist_df, on=["disease", "year", "week"], how="left")

    lag1      = df.get("outbreak_count_lag_1", pd.Series(0.0, index=df.index)).fillna(0)
    hist_mean = df["hist_mean_same_week"].fillna(0)
    hist_std  = df["hist_std_same_week"].fillna(EPSILON)

    df["z_score_vs_hist"] = (lag1 - hist_mean) / (hist_std + EPSILON)
    df["ratio_vs_hist"]   = lag1 / (hist_mean + EPSILON)

    return df


def add_consecutive_rising_weeks(df: pd.DataFrame) -> pd.DataFrame:
    df = (
        df.copy()
        .sort_values(["disease", "year", "week"])
        .reset_index(drop=True)
    )

    required = [f"outbreak_count_lag_{i}" for i in [1, 2, 3, 4]]
    if not all(c in df.columns for c in required):
        df["consecutive_rising_weeks"] = 0
        return df

    def _gt(hi: str, lo: str) -> pd.Series:
        return df[hi].notna() & df[lo].notna() & (df[hi] > df[lo])

    r1 = _gt("outbreak_count_lag_3", "outbreak_count_lag_4")
    r2 = _gt("outbreak_count_lag_2", "outbreak_count_lag_3")
    r3 = _gt("outbreak_count_lag_1", "outbreak_count_lag_2")

    df["consecutive_rising_weeks"] = (
        r1.astype(int)
        + (r1 & r2).astype(int)
        + (r1 & r2 & r3).astype(int)
    )
    return df


def add_advanced_epidemiological_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    18 new epidemiological signal features. All built from lagged/shifted
    data — zero leakage. Must run AFTER all other feature steps.

    Why each feature matters
    ────────────────────────
    week_sin2/cos2, week_sin3/cos3
        XGBoost/LightGBM are piecewise-constant and cannot extrapolate
        sinusoidal seasonality. Explicit 2nd/3rd Fourier harmonics let the
        model capture biannual (dengue: 2 peaks/yr) and triannual patterns.

    yoy_growth_rate = (lag_1 − lag_52) / (lag_52 + ε)
        Is this week worse than the same week last year? Clipped to [−5, +10]
        to prevent extreme values in early years.

    epidemic_acceleration = rolling_mean_4 − rolling_mean_8
        "Second derivative" of the epidemic curve. Positive → outbreak is
        accelerating. This is the key early-warning signal used by WHO.

    coeff_of_variation = rolling_std_4 / (rolling_mean_4 + ε)
        High CV → explosive/unstable outbreak. Low CV → background noise.
        Distinguishes epidemic from endemic.

    lag_ratio_1_4, _1_26, _1_52
        Momentum ratios at 3 timescales. The 1:26 ratio is crucial for
        biannual diseases (dengue, malaria).

    zero_weeks_count_4
        Dormancy indicator. 4 quiet weeks + 1 outbreak = true emergence.

    monsoon_x_trend, monsoon_x_rolling
        Interaction terms. Dengue/malaria signal is almost entirely in these.
        Trees can only capture interactions through splits; explicit terms
        give them a free pass.

    is_hist_peak_season
        Binary flag: historically top-quartile activity week for this disease.
        Reduces false alarms in off-season periods.

    cum_outbreaks_ytd
        Year-to-date cumulative outbreaks up to the previous week. Captures
        "how much has already happened this year". Uses shift(1).expanding()
        so no current-week information leaks.

    cases_per_outbreak_lag1
        Cases per outbreak event last week. Proxy for disease severity and
        transmission rate.

    rising_phase_flag
        Binary: (trend_slope_4 > 0) AND (epidemic_acceleration > 0). Both
        must be true to avoid triggering on noisy single-week spikes.

    epidemic_doubling_ratio = rolling_mean_4 / (rolling_mean_8 + ε)
        > 1.0 means short-term average exceeds medium-term — characteristic
        of the exponential growth phase.

    above_hist_avg_lag1, above_2x_hist_lag1
        Explicit threshold crossings give tree models clean split boundaries
        that would otherwise require many recursive splits.
    """
    # Handle column naming before/after build_features() rename
    disease_col = (
        "disease_illness_name" if "disease_illness_name" in df.columns else "disease"
    )

    df = (
        df.copy()
        .sort_values([disease_col, "year", "week"])
        .reset_index(drop=True)
    )

    # 1–4: Higher-order Fourier harmonics
    df["week_sin2"] = np.sin(4 * math.pi * df["week"] / 52)
    df["week_cos2"] = np.cos(4 * math.pi * df["week"] / 52)
    df["week_sin3"] = np.sin(6 * math.pi * df["week"] / 52)
    df["week_cos3"] = np.cos(6 * math.pi * df["week"] / 52)

    # 5: Year-over-year growth rate
    lag1  = df.get("outbreak_count_lag_1",  pd.Series(0.0, index=df.index)).fillna(0)
    lag52 = df.get("outbreak_count_lag_52", pd.Series(0.0, index=df.index)).fillna(0)
    df["yoy_growth_rate"] = ((lag1 - lag52) / (lag52 + EPSILON)).clip(-5.0, 10.0)

    # 6: Epidemic acceleration
    rm4 = df.get("rolling_mean_4", pd.Series(0.0, index=df.index))
    rm8 = df.get("rolling_mean_8", pd.Series(0.0, index=df.index))
    df["epidemic_acceleration"] = rm4 - rm8

    # 7: Coefficient of variation
    rs4 = df.get("rolling_std_4", pd.Series(0.0, index=df.index))
    df["coeff_of_variation"] = (rs4 / (rm4 + EPSILON)).clip(0.0, 10.0)

    # 8–10: Lag ratios
    lag4  = df.get("outbreak_count_lag_4",  pd.Series(EPSILON, index=df.index)).fillna(EPSILON)
    lag26 = df.get("outbreak_count_lag_26", pd.Series(EPSILON, index=df.index)).fillna(EPSILON)
    df["lag_ratio_1_4"]  = (lag1 / (lag4  + EPSILON)).clip(0.0, 10.0)
    df["lag_ratio_1_26"] = (lag1 / (lag26 + EPSILON)).clip(0.0, 10.0)
    df["lag_ratio_1_52"] = (lag1 / (lag52 + EPSILON)).clip(0.0, 10.0)

    # 11: Dormancy indicator
    zero_cols = [f"outbreak_count_lag_{i}" for i in [1, 2, 3, 4]]
    if all(c in df.columns for c in zero_cols):
        df["zero_weeks_count_4"] = sum(
            (df[c].fillna(0) == 0).astype(int) for c in zero_cols
        )
    else:
        df["zero_weeks_count_4"] = 0

    # 12–13: Monsoon interaction features
    is_monsoon = df.get("is_monsoon", pd.Series(0, index=df.index))
    ts4 = df.get("trend_slope_4", pd.Series(0.0, index=df.index))
    df["monsoon_x_trend"]   = is_monsoon * ts4
    df["monsoon_x_rolling"] = is_monsoon * rm4

    # 14: Historical peak season flag
    if "hist_mean_same_week" in df.columns:
        df["is_hist_peak_season"] = (
            df.groupby(disease_col)["hist_mean_same_week"]
            .transform(lambda s: (s >= s.quantile(0.75)).astype(int))
        ).astype(int)
    else:
        df["is_hist_peak_season"] = 0

    # 15: Within-year cumulative outbreaks (no leakage: shift(1))
    df["cum_outbreaks_ytd"] = (
        df.groupby([disease_col, "year"])["outbreak_count"]
        .transform(lambda s: s.shift(1).expanding().sum().fillna(0))
    )
    
    # 15b: YTD vs Historical Average (Current year's YTD / Historical avg YTD for same week)
    df["hist_avg_ytd"] = (
        df.groupby([disease_col, "week"])["cum_outbreaks_ytd"]
        .transform(lambda s: s.shift(1).expanding().mean().fillna(0))
    )
    df["ytd_vs_historical_avg"] = (df["cum_outbreaks_ytd"] - df["hist_avg_ytd"]) / (df["hist_avg_ytd"] + EPSILON)

    # 16: Disease severity proxy
    cases1 = df.get("cases_lag_1", pd.Series(0.0, index=df.index)).fillna(0)
    df["cases_per_outbreak_lag1"] = (cases1 / (lag1 + EPSILON)).clip(0.0, 5_000.0)

    # 17: Rising phase flag
    df["rising_phase_flag"] = (
        (ts4 > 0) & (df["epidemic_acceleration"] > 0)
    ).astype(int)

    # 18: Epidemic doubling ratio
    df["epidemic_doubling_ratio"] = (rm4 / (rm8 + EPSILON)).clip(0.0, 5.0)

    # 19–20: Above-historical-average binary flags
    if "hist_mean_same_week" in df.columns:
        hist_m = df["hist_mean_same_week"].fillna(0)
        df["above_hist_avg_lag1"] = (lag1 > hist_m).astype(int)
        df["above_2x_hist_lag1"]  = (lag1 > 2 * hist_m).astype(int)
    else:
        df["above_hist_avg_lag1"] = 0
        df["above_2x_hist_lag1"]  = 0

    # 21: Global Systemic Outbreak Signal
    # Total outbreaks across ALL diseases last week.
    global_lag1 = (
        df.groupby(["year", "week"])["outbreak_count_lag_1"]
        .transform("sum").fillna(0)
    )
    df["global_outbreaks_lag1"] = global_lag1

    logger.info(
        "Advanced epidemiological features added. Shape: %d × %d",
        len(df), len(df.columns),
    )
    return df


def add_kaggle_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Feature A (Volatility Z-Score)
    df["volatility_z_score"] = (df["outbreak_count_lag_1"] - df["rolling_mean_4"]) / (df["rolling_std_4"] + EPSILON)
    # Feature B (Lag Interaction)
    df["lag_interaction"] = df["outbreak_count_lag_1"] * df["outbreak_count_lag_2"]
    # Feature C (Recent Trajectory)
    df["recent_trajectory"] = df["rolling_mean_4"] / (df["rolling_mean_12"] + EPSILON)
    return df


# ─── Main pipeline ────────────────────────────────────────────────────────────

def build_features(
    input_path:        str = os.path.join("data", "cleaned",   "idsp_clean.csv"),
    output_path:       str = os.path.join("data", "processed", "features.csv"),
    state_output_path: str = os.path.join("data", "processed", "state_features.csv"),
) -> pd.DataFrame:
    """
    Full pipeline: load → aggregate → complete grid → engineer → save.
    """
    for path in (output_path, state_output_path):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)

    if not os.path.exists(input_path):
        logger.error("Input file not found: %s", input_path)
        raise FileNotFoundError(f"Run the cleaning pipeline first: {input_path}")

    try:
        df = pd.read_csv(input_path)
        logger.info("Loaded %d rows from %s", len(df), input_path)
    except Exception as exc:
        logger.error("Failed to load %s: %s", input_path, exc)
        raise

    if df.empty:
        logger.warning("Input DataFrame is empty — skipping feature engineering")
        return pd.DataFrame()

    if "year" in df.columns:
        before = len(df)
        df = df[df["year"] <= MAX_YEAR].copy()
        dropped = before - len(df)
        if dropped:
            logger.warning("Enforced MAX_YEAR=%d: dropped %d rows", MAX_YEAR, dropped)

    try:
        state_df = build_state_weekly_series(df)
        state_df.to_csv(state_output_path, index=False)
        logger.info("State series saved to %s", state_output_path)
    except Exception as exc:
        logger.warning("Failed to build state series (non-fatal): %s", exc)

    nat_df = build_national_weekly_series(df)
    nat_df = build_complete_index(nat_df)

    disease_counts   = nat_df.groupby("disease")["outbreak_count"].sum()
    modeled_diseases = disease_counts[
        disease_counts >= MIN_EVENTS_FOR_MODELING
    ].index.tolist()
    logger.info(
        "Diseases with ≥%d events (will be modeled): %d → %s",
        MIN_EVENTS_FOR_MODELING, len(modeled_diseases), modeled_diseases,
    )

    eligibility_path = os.path.join("data", "processed", "disease_eligibility.json")
    os.makedirs(os.path.dirname(eligibility_path), exist_ok=True)
    with open(eligibility_path, "w") as f:
        json.dump(
            {d: bool(c >= MIN_EVENTS_FOR_MODELING) for d, c in disease_counts.items()},
            f, indent=2,
        )

    # Feature engineering pipeline
    # add_advanced_epidemiological_features runs last so all prerequisite
    # columns (lags, rolling, trend, historical baseline) are available.
    _steps = [
        ("temporal features",          add_temporal_features),
        ("lag features",               add_lag_features),
        ("rolling statistics",         add_rolling_features),
        ("ewma features",              add_ewma_features),
        ("trend features",             add_trend_features),
        ("historical baselines",       add_historical_baseline_features),
        ("consecutive rising",         add_consecutive_rising_weeks),
        ("advanced epidemiological",   add_advanced_epidemiological_features),  # NEW
        ("kaggle features",            add_kaggle_features),  # NEW
    ]
    for step_name, step_fn in _steps:
        logger.info("Adding %s...", step_name)
        nat_df = step_fn(nat_df)

    lag_cols = [c for c in nat_df.columns if c.startswith("outbreak_count_lag_")]
    before   = len(nat_df)
    nat_df   = nat_df.dropna(subset=lag_cols, how="all").copy()
    logger.info("Dropped %d warm-up rows (all lag features NaN)", before - len(nat_df))

    nat_df = nat_df.rename(columns={
        "disease":      "disease_illness_name",
        "total_cases":  "cases",
        "total_deaths": "deaths",
    })

    nat_df = nat_df.sort_values(
        ["disease_illness_name", "year", "week"]
    ).reset_index(drop=True)

    try:
        nat_df.to_csv(output_path, index=False)
        logger.info(
            "Feature matrix saved to %s  (shape: %d × %d)",
            output_path, *nat_df.shape,
        )
    except Exception as exc:
        logger.error("Failed to save feature matrix: %s", exc)
        raise

    feat_cols = [c for c in nat_df.columns if c not in _DROP]
    logger.info("=" * 60)
    logger.info("FEATURE ENGINEERING SUMMARY")
    logger.info("  Rows            : %d", len(nat_df))
    logger.info("  Feature count   : %d", len(feat_cols))
    logger.info("  Diseases        : %d", nat_df["disease_illness_name"].nunique())
    logger.info(
        "  Year range      : %d–%d",
        int(nat_df["year"].min()), int(nat_df["year"].max()),
    )
    logger.info("  Lag windows     : %s", LAG_WINDOWS)
    logger.info("=" * 60)

    return nat_df


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build feature matrix from cleaned IDSP data"
    )
    parser.add_argument(
        "--input",  "-i", type=str,
        default=os.path.join("data", "cleaned",   "idsp_clean.csv"),
    )
    parser.add_argument(
        "--output", "-o", type=str,
        default=os.path.join("data", "processed", "features.csv"),
    )
    args = parser.parse_args()

    try:
        feat_df = build_features(args.input, args.output)
        if feat_df.empty:
            print("No features generated — check the input file.")
            return 1
        print(f"\nFeature matrix shape : {feat_df.shape}")
        print(f"Diseases modeled     : {feat_df['disease_illness_name'].nunique()}")
        print(f"Year range           : {int(feat_df['year'].min())}–{int(feat_df['year'].max())}")
        print(f"Saved to             : {args.output}")
        return 0
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:
        logger.error("Feature engineering failed: %s", exc)
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
