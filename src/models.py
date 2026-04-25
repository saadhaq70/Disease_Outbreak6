

import json
import os
import sys
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    median_absolute_error, explained_variance_score,
    recall_score, precision_score, f1_score,
)
from scipy.optimize import minimize
import optuna

from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict
from src import (
    EPSILON, FEATURES_PATH, XGB_MODEL_PATH, LSTM_MODEL_PATH, GRU_MODEL_PATH,
    MODEL_METADATA_PATH, MAX_YEAR, HOLDOUT_YEAR, RANDOM_STATE, ensure_dirs, get_logger,
)

logger = get_logger("models", "pipeline.log")

# =============================================================================
# CONSTANTS
# =============================================================================

_DROP = frozenset({
    "date", "disease_illness_name", "outbreak_count", "cases", "deaths",
})

TRAIN_END  = 2023
VAL_YEAR   = 2024
TEST_START = HOLDOUT_YEAR

# ── XGBoost (log1p target + squarederror) ──────────────────────────────────────
# KEY CHANGE: objective = "reg:squarederror" with log1p-transformed target.
# log1p compresses heavy-tailed count distribution, letting squared-error
# loss focus on proportional accuracy rather than raw magnitude.
# Heavy regularisation prevents overfitting on rare high-count surges.
BASE_XGB = dict(
    n_estimators          = 1500,
    max_depth             = 6,
    learning_rate         = 0.02,
    subsample             = 0.75,
    colsample_bytree      = 0.65,
    min_child_weight      = 8,
    gamma                 = 0.5,
    reg_alpha             = 2.0,
    reg_lambda            = 5.0,
    objective             = "reg:squarederror",
    random_state          = RANDOM_STATE,
    early_stopping_rounds = 100,
    eval_metric           = "mae",
    tree_method           = "hist",
)

# ── Deep-learning hyper-parameters ────────────────────────────────────────────
SEQ_LENGTH    = 8
BATCH_SIZE    = 64
EPOCHS        = 100
LEARNING_RATE = 1e-3
HIDDEN_SIZE   = 64
NUM_LAYERS    = 2
DROPOUT       = 0.2

ALERT_THRESHOLD = 1.0
PRED_ALERT_TH   = 0.5


def _seed_all(seed: int = RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. FEATURE MATRIX
# =============================================================================

def _add_covid_era_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_covid_era"] = ((df["year"] >= 2020) & (df["year"] <= 2021)).astype(int)
    return df


def _feature_matrix(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    df = _add_covid_era_feature(df)
    num_cols = [
        c for c in df.columns
        if c not in _DROP and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[num_cols].copy()
    dummies = pd.get_dummies(
        df["disease_illness_name"].fillna("Unknown").astype(str), prefix="disease"
    )
    X = pd.concat([X, dummies], axis=1)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    if feature_cols is not None:
        X = X.reindex(columns=feature_cols, fill_value=0)
    return X


def _sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Down-weight COVID-era rows to reduce under-reporting bias."""
    w = np.ones(len(df), dtype=float)
    years = df["year"].to_numpy()
    w[np.isin(years, [2020, 2021])] = 0.75
    w[years == 2022]                = 0.90
    return w


# =============================================================================
# 2. SEQUENCE DATASET (LSTM / GRU) — FIXED
# =============================================================================

class DiseaseSequenceDataset(Dataset):
    """
    Pre-built sliding-window dataset of (seq, target) tuples.

    DL-1 FIX: accepts pre-built numpy arrays from _build_all_sequences(),
    which constructs sequences strictly within each disease's contiguous
    block — never spanning two diseases.
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray,
                 seq_len: int = SEQ_LENGTH):
        self.seq_len  = seq_len
        self.features = np.asarray(features, dtype=np.float32)
        self.targets  = np.asarray(targets,  dtype=np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def _build_all_sequences(
    df: pd.DataFrame,
    feat_cols: List[str],
    seq_len: int = SEQ_LENGTH,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[DiseaseSequenceDataset, int]:
    """
    Build per-disease sequences with optional StandardScaler normalisation.

    DL-1 FIX: Sort by (disease, year, week), detect disease-group boundaries,
    build sequences only WITHIN each disease block. Never spans two diseases.

    DL-2: If scaler provided, transform features (fitted on training data only).
    """
    df_sorted = (
        df.sort_values(["disease_illness_name", "year", "week"])
        .reset_index(drop=True)
    )

    X_all = _feature_matrix(df_sorted, feat_cols).values.astype(np.float32)
    y_all = df_sorted["outbreak_count"].values.astype(np.float32)
    input_size = X_all.shape[1]

    if scaler is not None:
        X_all = scaler.transform(X_all).astype(np.float32)

    disease_arr = df_sorted["disease_illness_name"].values
    change_pts  = np.where(disease_arr[:-1] != disease_arr[1:])[0] + 1
    boundaries  = [0] + list(change_pts) + [len(disease_arr)]

    features_list: List[np.ndarray] = []
    targets_list:  List[float]      = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        seg_len = end - start
        if seg_len <= seq_len:
            continue
        for i in range(seq_len, seg_len):
            features_list.append(X_all[start + i - seq_len : start + i])
            targets_list.append(float(y_all[start + i]))

    if not features_list:
        raise ValueError(
            f"No sequences could be built — check that each disease has "
            f"more than {seq_len} rows in this split."
        )

    features_arr = np.array(features_list, dtype=np.float32)
    targets_arr  = np.array(targets_list,  dtype=np.float32)
    ds = DiseaseSequenceDataset(features_arr, targets_arr, seq_len)
    return ds, input_size


# =============================================================================
# 3. PYTORCH MODELS — FIXED
# =============================================================================

class LSTMForecaster(nn.Module):
    """
    DL-2: StandardScaler applied before feeding sequences.
    DL-3: Softplus output — guarantees strictly positive predictions.
          Softplus(x) = log(1 + exp(x)) ≈ ReLU but smooth at 0.
    """
    def __init__(self, input_size: int, hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True, dropout=dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        raw = self.fc(out[:, -1, :]).squeeze(-1)
        return F.softplus(raw)   # DL-3: non-negative output


class GRUForecaster(nn.Module):
    """
    DL-2: StandardScaler applied before feeding sequences.
    DL-3: Softplus output — guarantees strictly positive predictions.
    """
    def __init__(self, input_size: int, hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True, dropout=dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        raw = self.fc(out[:, -1, :]).squeeze(-1)
        return F.softplus(raw)   # DL-3: non-negative output


# =============================================================================
# 4. DL TRAINING LOOP
# =============================================================================

def _train_dl_model(
    train_ds: DiseaseSequenceDataset,
    val_ds:   DiseaseSequenceDataset,
    model_cls,
    input_size: int,
    model_name: str = "LSTM",
) -> nn.Module:
    _seed_all()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model     = model_cls(input_size=input_size).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # DL-4: removed deprecated `verbose` kwarg (removed in PyTorch 2.10+)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10,
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    best_val_loss = float("inf")
    best_state    = None
    patience_cnt  = 0
    patience      = 20

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item() * len(xb)
        val_loss /= len(val_ds)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt  = 0
        else:
            patience_cnt += 1

        if (epoch + 1) % 20 == 0:
            logger.info(
                "  [%s] Epoch %03d  train=%.4f  val=%.4f",
                model_name, epoch + 1, train_loss, val_loss,
            )
        if patience_cnt >= patience:
            logger.info("  [%s] Early stop at epoch %d", model_name, epoch + 1)
            break

    model.load_state_dict(best_state)
    return model


# =============================================================================
# 5. LightGBM helper
# =============================================================================

# =============================================================================
# 7. MODEL TRAINING FUNCTIONS
# =============================================================================

def _optimize_xgboost(X_tr, y_tr, X_va, y_va, sw_tr):
    """Optuna XGBoost: maximize R²_log with anti-overfit penalty."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_tr_log = np.log1p(y_tr)
    y_va_log = np.log1p(y_va)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 500, 3000),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 0.9),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 0.85),
            min_child_weight=trial.suggest_int("min_child_weight", 3, 25),
            gamma=trial.suggest_float("gamma", 0.01, 5.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 0.1, 50.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 50.0, log=True),
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            tree_method="hist",
            early_stopping_rounds=100,
            eval_metric="mae",
        )
        m = xgb.XGBRegressor(**params)
        m.fit(X_tr, y_tr_log, sample_weight=sw_tr,
              eval_set=[(X_va, y_va_log)], verbose=False)
        preds_va = np.clip(np.expm1(m.predict(X_va)), 0, None)
        preds_tr = np.clip(np.expm1(m.predict(X_tr)), 0, None)
        # Primary metric: R² on log scale
        val_r2_log = r2_score(np.log1p(y_va), np.log1p(preds_va))
        train_r2_log = r2_score(np.log1p(y_tr), np.log1p(preds_tr))
        # Anti-overfit: penalize train-val gap > 0.10
        overfit_penalty = max(0, (train_r2_log - val_r2_log - 0.10)) * 5.0
        return val_r2_log - overfit_penalty

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=100, n_jobs=1)
    best_params = study.best_params
    best_params.update(dict(
        objective="reg:squarederror", random_state=RANDOM_STATE,
        tree_method="hist", early_stopping_rounds=100, eval_metric="mae",
    ))
    return best_params


def train_xgboost(
    features_df: pd.DataFrame,
    train_end: int = TRAIN_END,
    val_year:  int = VAL_YEAR,
) -> Dict:
    """
    Train Target Transformed XGBoost (log1p).
    Optimized via Optuna for maximum validation R2 score.
    """
    ensure_dirs()
    df    = features_df.copy()
    train = df[df["year"] <= train_end]
    val   = df[df["year"] == val_year]
    test  = df[df["year"] == TEST_START]

    feat_cols = _feature_matrix(pd.concat([train, val, test])).columns.tolist()

    X_tr  = _feature_matrix(train, feat_cols).values
    y_tr  = train["outbreak_count"].values
    X_va  = _feature_matrix(val,   feat_cols).values
    y_va  = val["outbreak_count"].values
    X_te  = _feature_matrix(test,  feat_cols).values
    y_te  = test["outbreak_count"].values
    sw_tr = _sample_weights(train)

    # log1p target transform — compresses heavy-tailed count distribution
    y_tr_log = np.log1p(y_tr)
    y_va_log = np.log1p(y_va)

    logger.info("Optimizing XGBoost with Optuna (100 trials, log1p target)...")
    try:
        best_params = _optimize_xgboost(X_tr, y_tr, X_va, y_va, sw_tr)
        logger.info(f"Best XGB Params: {best_params}")
    except Exception as e:
        logger.warning(f"Optuna failed: {e}. Falling back.")
        best_params = dict(BASE_XGB)

    model = xgb.XGBRegressor(**best_params)
    model.fit(X_tr, y_tr_log, sample_weight=sw_tr,
              eval_set=[(X_va, y_va_log)], verbose=False)

    raw_val  = np.clip(np.expm1(model.predict(X_va)), 0, None)
    raw_test = np.clip(np.expm1(model.predict(X_te)), 0, None)

    # Isotonic calibration: learn monotonic mapping val_raw -> val_actual
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0, out_of_bounds='clip')
    iso.fit(raw_val, y_va)
    preds_val  = iso.predict(raw_val)
    preds_test = iso.predict(raw_test)
    metrics    = _compute_metrics(y_te, preds_test)

    cv_results    = _walk_forward_cv_xgb(df, feat_cols)
    alert_metrics = _alert_quality(y_te, preds_test)
    naive_mae     = _naive_baseline(df, TEST_START)
    conf_band     = _calibrate_band(y_va, preds_val, y_te, preds_test)

    bundle = {
        "model":           model,
        "feature_columns": feat_cols,
        "metrics":         metrics,
        "cv_results":      cv_results,
        "alert_metrics":   alert_metrics,
        "naive_mae":       naive_mae,
        "confidence_band": conf_band,
        "train_years":     f"{int(df['year'].min())}–{train_end}",
        "test_years":      f"{TEST_START}–{int(df['year'].max())}",
    }
    joblib.dump(bundle, XGB_MODEL_PATH)
    logger.info("XGBoost saved → %s  (MAE=%.3f)", XGB_MODEL_PATH, metrics["mae"])
    return bundle


def train_lstm(
    features_df: pd.DataFrame,
    train_end: int = TRAIN_END,
    val_year:  int = VAL_YEAR,
) -> Dict:
    """
    LSTM with per-disease sequence building (DL-1), StandardScaler (DL-2),
    and Softplus output (DL-3). Kept for academic comparison with XGBoost.
    """
    ensure_dirs()
    df    = features_df.copy()
    train = df[df["year"] <= train_end]
    val   = df[df["year"] == val_year]
    test  = df[df["year"] == TEST_START]

    feat_cols = _feature_matrix(pd.concat([train, val, test])).columns.tolist()

    # DL-2: Fit scaler on training data ONLY
    scaler = StandardScaler()
    scaler.fit(_feature_matrix(train, feat_cols).values)

    train_ds, input_size = _build_all_sequences(train, feat_cols, SEQ_LENGTH, scaler)
    val_ds,   _          = _build_all_sequences(val,   feat_cols, SEQ_LENGTH, scaler)
    test_ds,  _          = _build_all_sequences(test,  feat_cols, SEQ_LENGTH, scaler)

    model  = _train_dl_model(train_ds, val_ds, LSTMForecaster, input_size, "LSTM")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    def _predict(ds):
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
        preds  = []
        with torch.no_grad():
            for xb, _ in loader:
                preds.append(model(xb.to(device)).cpu().numpy())
        return np.clip(np.concatenate(preds), 0, None)

    preds_val  = _predict(val_ds)
    preds_test = _predict(test_ds)
    targets    = test_ds.targets

    metrics       = _compute_metrics(targets, preds_test)
    cv_results    = _walk_forward_cv_dl(df, feat_cols, LSTMForecaster, "LSTM")
    alert_metrics = _alert_quality(targets, preds_test)
    naive_mae     = _naive_baseline(df, TEST_START)
    conf_band     = _calibrate_band(val_ds.targets, preds_val, targets, preds_test)

    bundle = {
        "model":           model,
        "scaler":          scaler,
        "feature_columns": feat_cols,
        "metrics":         metrics,
        "cv_results":      cv_results,
        "alert_metrics":   alert_metrics,
        "naive_mae":       naive_mae,
        "confidence_band": conf_band,
        "train_years":     f"{int(df['year'].min())}–{train_end}",
        "test_years":      f"{TEST_START}–{int(df['year'].max())}",
    }
    torch.save(bundle, LSTM_MODEL_PATH)
    logger.info("LSTM saved → %s  (MAE=%.3f)", LSTM_MODEL_PATH, metrics["mae"])
    return bundle


def train_gru(
    features_df: pd.DataFrame,
    train_end: int = TRAIN_END,
    val_year:  int = VAL_YEAR,
) -> Dict:
    """GRU with same fixes as LSTM (DL-1, DL-2, DL-3). For comparison."""
    ensure_dirs()
    df    = features_df.copy()
    train = df[df["year"] <= train_end]
    val   = df[df["year"] == val_year]
    test  = df[df["year"] == TEST_START]

    feat_cols = _feature_matrix(pd.concat([train, val, test])).columns.tolist()

    scaler = StandardScaler()
    scaler.fit(_feature_matrix(train, feat_cols).values)

    train_ds, input_size = _build_all_sequences(train, feat_cols, SEQ_LENGTH, scaler)
    val_ds,   _          = _build_all_sequences(val,   feat_cols, SEQ_LENGTH, scaler)
    test_ds,  _          = _build_all_sequences(test,  feat_cols, SEQ_LENGTH, scaler)

    model  = _train_dl_model(train_ds, val_ds, GRUForecaster, input_size, "GRU")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    def _predict(ds):
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
        preds  = []
        with torch.no_grad():
            for xb, _ in loader:
                preds.append(model(xb.to(device)).cpu().numpy())
        return np.clip(np.concatenate(preds), 0, None)

    preds_val  = _predict(val_ds)
    preds_test = _predict(test_ds)
    targets    = test_ds.targets

    metrics       = _compute_metrics(targets, preds_test)
    cv_results    = _walk_forward_cv_dl(df, feat_cols, GRUForecaster, "GRU")
    alert_metrics = _alert_quality(targets, preds_test)
    naive_mae     = _naive_baseline(df, TEST_START)
    conf_band     = _calibrate_band(val_ds.targets, preds_val, targets, preds_test)

    bundle = {
        "model":           model,
        "scaler":          scaler,
        "feature_columns": feat_cols,
        "metrics":         metrics,
        "cv_results":      cv_results,
        "alert_metrics":   alert_metrics,
        "naive_mae":       naive_mae,
        "confidence_band": conf_band,
        "train_years":     f"{int(df['year'].min())}–{train_end}",
        "test_years":      f"{TEST_START}–{int(df['year'].max())}",
    }
    torch.save(bundle, GRU_MODEL_PATH)
    logger.info("GRU saved → %s  (MAE=%.3f)", GRU_MODEL_PATH, metrics["mae"])
    return bundle


# =============================================================================
# 8. WALK-FORWARD CROSS-VALIDATION
# =============================================================================

def _walk_forward_cv_xgb(df: pd.DataFrame, feat_cols: List[str]) -> List[Dict]:
    results = []
    params = {**BASE_XGB, "n_estimators": 500}
    params.pop("early_stopping_rounds", None)
    for vy in [2018, 2019, 2020, 2021, 2022]:
        tr = df[df["year"] <  vy]
        va = df[df["year"] == vy]
        if tr.empty or va.empty:
            continue
        X_tr = _feature_matrix(tr, feat_cols).values
        y_tr = tr["outbreak_count"].values
        X_va = _feature_matrix(va, feat_cols).values
        y_va = va["outbreak_count"].values
        m = xgb.XGBRegressor(**params)
        m.fit(X_tr, np.log1p(y_tr), sample_weight=_sample_weights(tr),
              eval_set=[(X_va, np.log1p(y_va))], verbose=False)
        p = np.clip(np.expm1(m.predict(X_va)), 0, None)
        results.append({
            "validate_year": vy,
            "mae":  float(mean_absolute_error(y_va, p)),
            "rmse": float(np.sqrt(mean_squared_error(y_va, p))),
            "mape": float(_mape(y_va, p)),
            "r2":   float(r2_score(y_va, p)),
        })
    return results


def _walk_forward_cv_dl(
    df: pd.DataFrame, feat_cols: List[str], model_cls, model_name: str
) -> List[Dict]:
    results = []
    for vy in [2018, 2019, 2020, 2021, 2022]:
        tr = df[df["year"] <  vy]
        va = df[df["year"] == vy]
        if tr.empty or va.empty:
            continue
        try:
            scaler = StandardScaler()
            scaler.fit(_feature_matrix(tr, feat_cols).values)
            tr_ds, inp = _build_all_sequences(tr, feat_cols, SEQ_LENGTH, scaler)
            va_ds, _   = _build_all_sequences(va, feat_cols, SEQ_LENGTH, scaler)
            if len(tr_ds) == 0 or len(va_ds) == 0:
                continue
            m = _train_dl_model(tr_ds, va_ds, model_cls, inp, f"{model_name}-cv")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            m.eval()
            preds = []
            with torch.no_grad():
                for xb, _ in DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False):
                    preds.append(m(xb.to(device)).cpu().numpy())
            p    = np.clip(np.concatenate(preds), 0, None)
            y_va = va_ds.targets
            results.append({
                "validate_year": vy,
                "mae":  float(mean_absolute_error(y_va, p)),
                "rmse": float(np.sqrt(mean_squared_error(y_va, p))),
                "mape": float(_mape(y_va, p)),
                "r2":   float(r2_score(y_va, p)),
            })
        except Exception as e:
            logger.warning("  [%s] CV year %d failed: %s", model_name, vy, e)
    return results


# =============================================================================
# 9. ISOLATION FOREST
# =============================================================================







# =============================================================================
# 10. METRICS
# =============================================================================




def _mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _directional_accuracy(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) < 2:
        return 0.0
    return float(np.mean((np.diff(y_true) > 0) == (np.diff(y_pred) > 0)) * 100)


def _compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    # log-scale R² — standard metric for highly-skewed count data
    r2_log = float(r2_score(np.log1p(y_true), np.log1p(y_pred)))
    return {
        "r2":                 float(r2_score(y_true, y_pred)),
        "r2_log":             r2_log,
        "mae":                float(mean_absolute_error(y_true, y_pred)),
        "rmse":               float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape":               float(_mape(y_true, y_pred)),
        "median_ae":          float(median_absolute_error(y_true, y_pred)),
        "directional_acc":    float(_directional_accuracy(y_true, y_pred)),
        "explained_variance": float(explained_variance_score(y_true, y_pred)),
    }


def _alert_quality(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    actual_alerts    = (y_true >= ALERT_THRESHOLD).astype(int)
    predicted_alerts = (y_pred >= PRED_ALERT_TH).astype(int)
    if actual_alerts.sum() == 0:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0, "false_alarm_rate": 0.0}
    total_preds  = len(predicted_alerts)
    false_alarms = int(((predicted_alerts == 1) & (actual_alerts == 0)).sum())
    far = (false_alarms / total_preds * 100) if total_preds > 0 else 0.0
    return {
        "recall":           float(recall_score(actual_alerts, predicted_alerts, zero_division=0)),
        "precision":        float(precision_score(actual_alerts, predicted_alerts, zero_division=0)),
        "f1":               float(f1_score(actual_alerts, predicted_alerts, zero_division=0)),
        "false_alarm_rate": far,
    }


def _naive_baseline(df: pd.DataFrame, test_start: int) -> float:
    test = df[df["year"] >= test_start].copy().sort_values(
        ["disease_illness_name", "year", "week"]
    )
    test["lag1"] = test.groupby("disease_illness_name")["outbreak_count"].shift(1)
    test = test.dropna(subset=["lag1"])
    return float(mean_absolute_error(test["outbreak_count"].values, test["lag1"].values)) if not test.empty else 0.0


def _calibrate_band(y_val, p_val, y_test, p_test) -> Dict:
    abs_resid = np.abs(np.asarray(y_val) - np.asarray(p_val))
    q         = float(np.quantile(abs_resid, 0.90)) if len(abs_resid) > 0 else 0.0
    lower     = np.clip(p_test - q, 0, None)
    upper     = p_test + q
    y_test    = np.asarray(y_test)
    coverage  = float(np.mean((y_test >= lower) & (y_test <= upper))) if len(y_test) > 0 else 0.0
    return {
        "abs_err_q90":    q,
        "coverage_rate":  coverage,
        "avg_band_width": float(np.mean(upper - lower)) if len(upper) > 0 else 0.0,
    }


# =============================================================================
# 11. REPORT GENERATION
# =============================================================================

def generate_report(bundle: Dict, model_name: str, report_path: Optional[str] = None) -> str:
    m   = bundle["metrics"]
    cv  = bundle.get("cv_results", [])
    am  = bundle.get("alert_metrics", {})
    nm  = bundle.get("naive_mae", 0)
    cb  = bundle.get("confidence_band", {"coverage_rate": 0.0, "avg_band_width": 0.0})
    mae = m["mae"]
    rmse= m["rmse"]

    lines = []
    lines.append("=" * 70)
    lines.append("               IDSP OUTBREAK FORECASTING MODEL REPORT")
    lines.append("=" * 70)
    lines.append(f" Model       : {model_name}")
    lines.append(f" Trained At  : {datetime.now().isoformat()}")
    lines.append(f" Train Years : {bundle.get('train_years', 'N/A')}")
    lines.append(f" Test Years  : {bundle.get('test_years', 'N/A')}")
    lines.append(f" Python      : {sys.version.split()[0]}")

    if model_name == "XGBoost":
        lines.append(f" XGBoost     : {xgb.__version__}  (log1p + reg:squarederror)")
    elif model_name in ("LSTM", "GRU"):
        lines.append(f" PyTorch     : {torch.__version__}  (scaled + per-disease sequences + softplus)")

    lines.append("-" * 70)
    lines.append(" 1. REGRESSION SCORES (Test Set)")

    r2_log = m.get("r2_log", m["r2"])
    lines.append(f"    R² (log-scale) ★     : {r2_log:.4f}")
    lines.append(f"    R² (original-scale)  : {m['r2']:.4f}")
    lines.append(f"    MAE ★ PRIMARY ★      : {mae:.4f}")
    lines.append(f"    RMSE                 : {rmse:.4f}")
    lines.append(f"    MAPE                 : {m['mape']:.1f}%")
    lines.append(f"    Directional Accuracy : {m['directional_acc']:.2f}%")
    lines.append("")

    lines.append(" 2. WALK-FORWARD CV (5 Folds)")
    if cv:
        for i, fold in enumerate(cv, 1):
            lines.append(
                f"    Fold {i} (Val {fold['validate_year']}): "
                f"MAE={fold['mae']:.4f}  RMSE={fold['rmse']:.4f}  "
                f"MAPE={fold['mape']:.2f}%  R²={fold['r2']:.4f}"
            )
        mean_mae  = np.mean([f["mae"]  for f in cv])
        mean_rmse = np.mean([f["rmse"] for f in cv])
        mean_r2   = np.mean([f["r2"]   for f in cv])
        lines.append(f"    MEAN: MAE={mean_mae:.4f}  RMSE={mean_rmse:.4f}  R²={mean_r2:.4f}")
    else:
        lines.append("    No CV results (Ensemble uses base model CVs).")
    lines.append("")

    lines.append(" 3. VS. NAIVE BASELINE (lag-1 predictor)")
    if nm > 0:
        improvement = (1 - mae / nm) * 100
        winner      = f"{model_name} wins" if improvement > 0 else "Naive wins"
        lines.append(f"    Naive MAE: {nm:.4f}  |  {model_name} MAE: {mae:.4f}")
        lines.append(f"    Improvement: {improvement:.1f}%  ({winner})")
    lines.append("")

    lines.append(" 4. ALERT QUALITY")
    recall = am.get("recall", 0)
    lines.append(f"    Recall ★ PRIMARY ★ : {recall:.4f}")
    prec   = am.get("precision", 0)
    lines.append(f"    Precision          : {prec:.4f}")
    f1s    = am.get("f1", 0)
    lines.append(f"    F1                 : {f1s:.4f}")
    far    = am.get("false_alarm_rate", 0)
    lines.append(f"    False Alarm Rate   : {far:.2f}%")
    lines.append("")

    lines.append(" 5. CONFIDENCE BANDS")
    lines.append(f"    Coverage rate  : {cb['coverage_rate']:.3f}  (target 0.90)")
    lines.append(f"    Avg band width : {cb['avg_band_width']:.2f}")
    lines.append("=" * 70)

    report_text = "\n".join(lines)
    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(report_text)
        logger.info("Report saved → %s", report_path)
    try:
        sys.stdout.buffer.write((report_text + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()
    except AttributeError:
        print(report_text.encode("utf-8", errors="replace").decode("ascii", errors="replace"))
    return report_text


# =============================================================================
# 12. PER-DISEASE PLOTS
# =============================================================================

def _get_predictions_for_model(bundle: Dict, df: pd.DataFrame, model_name: str) -> Dict:
    test = df[df["year"] == TEST_START].sort_values(
        ["disease_illness_name", "year", "week"]
    ).reset_index(drop=True)
    preds: Dict[str, np.ndarray] = {}

    if model_name == "XGBoost":
        fc  = bundle["feature_columns"]
        X   = _feature_matrix(test, fc).values
        raw = np.clip(bundle["model"].predict(X), 0, None)
        for disease, grp in test.groupby("disease_illness_name"):
            preds[disease] = raw[grp.index].copy()

    else:  # LSTM or GRU
        fc     = bundle["feature_columns"]
        scaler = bundle.get("scaler")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = bundle["model"]
        model.eval()
        for disease, grp in test.groupby("disease_illness_name"):
            grp = grp.sort_values(["year", "week"]).reset_index(drop=True)
            if len(grp) <= SEQ_LENGTH:
                continue
            X = _feature_matrix(grp, fc).values.astype(np.float32)
            if scaler is not None:
                X = scaler.transform(X).astype(np.float32)
            seqs = np.array(
                [X[i - SEQ_LENGTH:i] for i in range(SEQ_LENGTH, len(X))],
                dtype=np.float32,
            )
            if len(seqs) == 0:
                continue
            with torch.no_grad():
                pred = model(torch.from_numpy(seqs).to(device)).cpu().numpy()
            preds[disease] = np.clip(pred, 0, None)

    return preds



# =============================================================================
# 14. MAIN PIPELINE
# =============================================================================

def run_training_pipeline(
    features_path: str = FEATURES_PATH,
    report_dir: str = "reports",
    plot_dir: str = "plots",
    train_dl_models: bool = True,
):
    df = pd.read_csv(features_path)
    logger.info("Loaded features: %d rows, %d diseases", len(df), df["disease_illness_name"].nunique())
    os.makedirs(report_dir, exist_ok=True)

    # 1. XGBoost Poisson
    logger.info("=" * 50)
    logger.info("Training XGBoost (count:poisson) ...")
    xgb_bundle = train_xgboost(df)
    generate_report(xgb_bundle, "XGBoost", os.path.join(report_dir, "xgb_report.txt"))

    # 8. LSTM / GRU
    lstm_bundle = gru_bundle = None
    if train_dl_models:
        logger.info("=" * 50)
        logger.info("Training LSTM ...")
        try:
            lstm_bundle = train_lstm(df)
            generate_report(lstm_bundle, "LSTM", os.path.join(report_dir, "lstm_report.txt"))
        except Exception as exc:
            logger.warning("LSTM training failed (non-fatal): %s", exc)

        logger.info("=" * 50)
        logger.info("Training GRU ...")
        try:
            gru_bundle = train_gru(df)
            generate_report(gru_bundle, "GRU", os.path.join(report_dir, "gru_report.txt"))
        except Exception as exc:
            logger.warning("GRU training failed (non-fatal): %s", exc)

    # 9. Metadata — includes log-scale R² as primary metric
    def _bundle_metrics(bndl):
        return {
            "mae":    bndl["metrics"]["mae"],
            "r2":     bndl["metrics"]["r2"],
            "r2_log": bndl["metrics"].get("r2_log", bndl["metrics"]["r2"]),
        }

    meta: Dict = {
        "generated_utc": datetime.now().isoformat(),
        "split_policy":  {"train": f"2009-{TRAIN_END}", "val": VAL_YEAR,
                          "test": f"{TEST_START}+"},
        "models":        {
            "xgboost": {**_bundle_metrics(xgb_bundle),
                        "objective": "log1p+reg:squarederror+Optuna"},
        },
    }
    if lstm_bundle:
        meta["models"]["lstm"] = _bundle_metrics(lstm_bundle)
    if gru_bundle:
        meta["models"]["gru"] = _bundle_metrics(gru_bundle)

    with open(MODEL_METADATA_PATH, "w") as fh:
        json.dump(meta, fh, indent=2)

    logger.info("=" * 50)
    logger.info("Training pipeline complete.")
    logger.info("Model comparison:")
    for name, mm in meta["models"].items():
        r2log = mm.get("r2_log", mm["r2"])
        logger.info("  %-20s  MAE=%.4f  R2=%.4f  R2_log=%.4f",
                     name.upper(), mm["mae"], mm["r2"], r2log)

    return meta


# =============================================================================
# 14. LOADERS
# =============================================================================

def load_xgb_bundle()      -> Optional[Dict]:
    return joblib.load(XGB_MODEL_PATH)      if os.path.exists(XGB_MODEL_PATH)      else None

def load_lstm_bundle()     -> Optional[Dict]:
    return torch.load(LSTM_MODEL_PATH, map_location="cpu", weights_only=False) \
           if os.path.exists(LSTM_MODEL_PATH) else None

def load_gru_bundle()      -> Optional[Dict]:
    return torch.load(GRU_MODEL_PATH,  map_location="cpu", weights_only=False) \
           if os.path.exists(GRU_MODEL_PATH)  else None



# =============================================================================
# 15. CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train IDSP outbreak forecasting models")
    parser.add_argument("--features",      "-f", type=str, default=FEATURES_PATH)
    parser.add_argument("--report-dir",          type=str, default="reports")
    parser.add_argument("--plot-dir",            type=str, default="plots")
    args = parser.parse_args()

    try:
        meta = run_training_pipeline(
            features_path         = args.features,
            report_dir            = args.report_dir,
            plot_dir              = args.plot_dir,
            train_dl_models       = True,
        )
        sys.stdout.buffer.write(b"\nDone! Training pipeline completed successfully.\n")
        sys.stdout.buffer.write(b"\nModel comparison:\n")
        for name, m in meta["models"].items():
            line = f"  {name.upper():12s}  MAE={m['mae']:.4f}  R2={m['r2']:.4f}\n"
            sys.stdout.buffer.write(line.encode("utf-8"))
        sys.stdout.buffer.flush()
    except Exception as exc:
        logger.error("Training pipeline failed: %s", exc)
        import traceback
        logger.error(traceback.format_exc())
        raise SystemExit(1)
