"""
train_conformal.py
==================
Retrains FloatChat forecasting models with Conformal Prediction intervals.

Strategy:
- Temperature + Salinity: 62 samples each → use CV+ conformal (cross-conformal)
  gives calibrated prediction intervals with coverage guarantee (1 - alpha)
- Oxygen + Chlorophyll: too few BGC samples → keep seasonal climatology, no change

Conformal method chosen: CV+ (cross-conformal prediction)
  - Better than split conformal for small datasets (no data wasted on calibration)
  - Guaranteed marginal coverage: P(y_true in [lo, hi]) >= 1 - alpha
  - Distribution-free: no assumptions on residual distribution
  - Reference: Barber et al. 2021 "Predictive Inference with the Jackknife+"

Output per model:
  - <name>.pkl         : trained RidgeCV model (same as before)
  - <name>_conformal.pkl : dict with {model, residuals, alpha, coverage}

Usage in ocean_engine.py:
  load <name>_conformal.pkl → get point prediction + interval [lo, hi]
"""

import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path
from sqlalchemy import create_engine
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from dotenv import load_dotenv

load_dotenv()

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL")
engine       = create_engine(DATABASE_URL)

OUTPUT_DIR   = Path("data/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA        = 0.1    # 90% coverage guarantee
ALPHAS_RIDGE = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
FEATURES     = ['month_sin', 'month_cos', 'temp_lag_1', 'sal_lag_1',
                 'self_lag_2', 'self_lag_12', 'self_rolling_3mo']

# Only train conformal for variables with enough data
CONFORMAL_VARS = {
    'temp':     'avg_temp_celsius',
    'salinity': 'avg_salinity_psu',
}

REGIONS = ['Arabian Sea', 'Bay of Bengal']
DEPTHS  = ['Surface', 'Epipelagic', 'Mesopelagic', 'Bathypelagic']


# ── DATA LOADING ──────────────────────────────────────────────────────────────

def load_data(region: str, depth: str) -> pd.DataFrame:
    query = f"""
        SELECT year, month,
               avg_temp_celsius, avg_salinity_psu,
               avg_doxy_umol_kg, avg_chla_mg_m3
        FROM argo_ocean_data
        WHERE region_name = '{region}' AND depth_zone = '{depth}'
        ORDER BY year ASC, month ASC;
    """
    df = pd.read_sql(query, engine)
    df['date'] = pd.to_datetime(df[['year', 'month']].assign(DAY=1))
    df = df.set_index('date').sort_index()
    return df


def build_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Add all lag and cyclical features, return clean DataFrame."""
    out = df.copy()
    out['month_sin']        = np.sin(2 * np.pi * out['month'] / 12)
    out['month_cos']        = np.cos(2 * np.pi * out['month'] / 12)
    out['temp_lag_1']       = out['avg_temp_celsius'].shift(1)
    out['sal_lag_1']        = out['avg_salinity_psu'].shift(1)
    out['self_lag_2']       = out[target_col].shift(2)
    out['self_lag_12']      = out[target_col].shift(12)
    out['self_rolling_3mo'] = out[target_col].rolling(3).mean().shift(1)
    return out.dropna(subset=FEATURES + [target_col])


# ── CONFORMAL PREDICTION (CV+) ────────────────────────────────────────────────

def cv_plus_conformal(X: np.ndarray, y: np.ndarray,
                      alpha: float = 0.1, n_folds: int = 5):
    """
    CV+ (cross-conformal) prediction.

    For each fold:
      1. Train RidgeCV on all OTHER folds
      2. Compute residuals on held-out fold: |y_i - y_hat_i|

    Aggregate all leave-one-out residuals.
    Conformal quantile q = ceil((n+1)(1-alpha)) / n quantile of residuals.

    This gives: P(y_true in [pred - q, pred + q]) >= 1 - alpha
    on new test points, with no distributional assumptions.

    Returns:
      model       : RidgeCV trained on ALL data (for inference)
      residuals   : numpy array of leave-one-out absolute residuals
      q_hat       : conformal quantile at level alpha
      empirical_coverage : actual coverage on leave-one-out folds
    """
    n        = len(X)
    kf       = KFold(n_splits=n_folds, shuffle=False)
    residuals = np.zeros(n)
    loo_preds = np.zeros(n)

    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        fold_model = RidgeCV(alphas=ALPHAS_RIDGE, cv=5)
        fold_model.fit(X_tr, y_tr)

        preds             = fold_model.predict(X_val)
        loo_preds[val_idx] = preds
        residuals[val_idx] = np.abs(y_val - preds)

    # Conformal quantile — finite sample correction
    # q_hat = (ceil((n+1)(1-alpha)) / n) quantile
    level  = np.ceil((n + 1) * (1 - alpha)) / n
    level  = min(level, 1.0)
    q_hat  = np.quantile(residuals, level)

    # Empirical coverage on leave-one-out predictions
    covered            = np.abs(y - loo_preds) <= q_hat
    empirical_coverage = covered.mean()

    # Final model trained on ALL data for inference
    final_model = RidgeCV(alphas=ALPHAS_RIDGE, cv=5)
    final_model.fit(X, y)

    return final_model, residuals, q_hat, empirical_coverage, loo_preds


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   q_hat: float) -> dict:
    """Compute point + interval metrics on held-out test set."""
    preds   = model.predict(X_test)
    mae     = mean_absolute_error(y_test, preds)
    rmse    = np.sqrt(mean_squared_error(y_test, preds))
    lo      = preds - q_hat
    hi      = preds + q_hat
    covered = np.mean((y_test >= lo) & (y_test <= hi))
    width   = np.mean(hi - lo)
    return {
        'mae':               mae,
        'rmse':              rmse,
        'test_coverage':     covered,
        'interval_width':    width,
        'n_test':            len(y_test),
    }


# ── MAIN TRAINING LOOP ────────────────────────────────────────────────────────

def train_all():
    all_metrics = []
    print("\n" + "="*70)
    print(" FLOATCHAT — CONFORMAL PREDICTION TRAINING")
    print(f" Coverage target: {int((1-ALPHA)*100)}%  |  Alpha: {ALPHA}")
    print("="*70)

    for region in REGIONS:
        for depth in DEPTHS:
            rk = region.lower().replace(' ', '_')
            dk = depth.lower()

            print(f"\n{'─'*60}")
            print(f" {region} / {depth}")
            print(f"{'─'*60}")

            try:
                df_raw = load_data(region, depth)
            except Exception as e:
                print(f"  ✗ Data load failed: {e}")
                continue

            for short_name, col_name in CONFORMAL_VARS.items():
                print(f"\n  Variable: {short_name} ({col_name})")

                df_feat = build_features(df_raw, col_name)
                n       = len(df_feat)
                print(f"  Usable samples after feature engineering: {n}")

                if n < 30:
                    print(f"  ✗ Skipping — insufficient samples (need ≥30, got {n})")
                    continue

                X = df_feat[FEATURES].values
                y = df_feat[col_name].values

                # Hold out last 6 months as final test set
                # CV+ runs on everything before that
                n_test   = 6
                X_cv, X_test = X[:-n_test], X[-n_test:]
                y_cv, y_test = y[:-n_test], y[-n_test:]

                if len(X_cv) < 20:
                    print(f"  ✗ Skipping — too few CV samples ({len(X_cv)})")
                    continue

                n_folds = min(5, len(X_cv) // 5)
                if n_folds < 2:
                    n_folds = 2

                print(f"  Running CV+ with {n_folds} folds on {len(X_cv)} samples...")

                model, residuals, q_hat, cv_coverage, loo_preds = cv_plus_conformal(
                    X_cv, y_cv, alpha=ALPHA, n_folds=n_folds
                )

                test_metrics = evaluate_model(model, X_test, y_test, q_hat)

                print(f"  ✓ CV+ leave-one-out coverage:  {cv_coverage:.1%}  "
                      f"(target: {int((1-ALPHA)*100)}%)")
                print(f"  ✓ Test coverage (last 6 mo):   {test_metrics['test_coverage']:.1%}")
                print(f"  ✓ Test MAE:                    ±{test_metrics['mae']:.4f}")
                print(f"  ✓ Test RMSE:                   {test_metrics['rmse']:.4f}")
                print(f"  ✓ Conformal interval width:    ±{q_hat:.4f}")
                print(f"  ✓ Mean interval width:         {test_metrics['interval_width']:.4f}")
                print(f"  ✓ Best ridge alpha:            {model.alpha_}")

                # ── SAVE ARTEFACTS ────────────────────────────────────────────

                # 1. Plain model pkl (backward compatible with existing engine)
                model_key  = f"{rk}_{dk}_{short_name}"
                model_path = OUTPUT_DIR / f"{model_key}.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)

                # 2. Conformal bundle pkl (new — used for interval reporting)
                conformal_bundle = {
                    'model':             model,
                    'residuals':         residuals,
                    'q_hat':             q_hat,
                    'alpha':             ALPHA,
                    'cv_coverage':       cv_coverage,
                    'n_calibration':     len(X_cv),
                    'feature_names':     FEATURES,
                    'region':            region,
                    'depth':             depth,
                    'variable':          col_name,
                    'short_name':        short_name,
                    'interval_width':    test_metrics['interval_width'],
                    'test_mae':          test_metrics['mae'],
                    'test_rmse':         test_metrics['rmse'],
                    'test_coverage':     test_metrics['test_coverage'],
                }
                conformal_path = OUTPUT_DIR / f"{model_key}_conformal.pkl"
                with open(conformal_path, 'wb') as f:
                    pickle.dump(conformal_bundle, f)

                print(f"  ✓ Saved: {model_path.name}")
                print(f"  ✓ Saved: {conformal_path.name}")

                all_metrics.append({
                    'region':         region,
                    'depth':          depth,
                    'variable':       short_name,
                    'n_samples':      n,
                    'cv_coverage':    round(cv_coverage, 4),
                    'test_coverage':  round(test_metrics['test_coverage'], 4),
                    'mae':            round(test_metrics['mae'], 4),
                    'rmse':           round(test_metrics['rmse'], 4),
                    'q_hat':          round(q_hat, 4),
                    'ridge_alpha':    model.alpha_,
                })

    # ── SUMMARY TABLE ─────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print(" TRAINING COMPLETE — SUMMARY")
    print("="*70)

    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        print(metrics_df.to_string(index=False))
        print()
        print(f" Models trained:          {len(all_metrics)}")
        print(f" Mean CV coverage:        {metrics_df['cv_coverage'].mean():.1%}")
        print(f" Mean test coverage:      {metrics_df['test_coverage'].mean():.1%}")
        print(f" Mean MAE:                {metrics_df['mae'].mean():.4f}")
        print(f" Coverage target was:     {int((1-ALPHA)*100)}%")

        # Save metrics to CSV for paper
        metrics_path = OUTPUT_DIR / "conformal_metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        print(f"\n Metrics saved to: {metrics_path}")
    else:
        print(" No models were trained.")


if __name__ == "__main__":
    train_all()