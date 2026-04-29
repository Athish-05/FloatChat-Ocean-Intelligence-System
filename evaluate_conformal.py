"""
evaluate_conformal.py
=====================
Generates all evaluation metrics and plots for the research paper.

Produces:
  1. Coverage table — empirical vs theoretical across all models
  2. Interval width table — efficiency of conformal vs naive ±2σ baseline
  3. Coverage vs alpha curve — shows robustness of guarantee
  4. conformal_eval_results.csv — full results table for paper

Run after train_conformal.py has saved _conformal.pkl files.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
import os

load_dotenv()
engine    = create_engine(os.getenv("DATABASE_URL"))
MODEL_DIR = Path("data/models")

FEATURES = ['month_sin', 'month_cos', 'temp_lag_1', 'sal_lag_1',
            'self_lag_2', 'self_lag_12', 'self_rolling_3mo']


def load_region_depth(region, depth):
    query = f"""
        SELECT year, month, avg_temp_celsius, avg_salinity_psu
        FROM argo_ocean_data
        WHERE region_name = '{region}' AND depth_zone = '{depth}'
        ORDER BY year ASC, month ASC;
    """
    df = pd.read_sql(query, engine)
    df['date'] = pd.to_datetime(df[['year','month']].assign(DAY=1))
    return df.set_index('date').sort_index()


def build_features(df, col):
    out = df.copy()
    out['month_sin']        = np.sin(2 * np.pi * out['month'] / 12)
    out['month_cos']        = np.cos(2 * np.pi * out['month'] / 12)
    out['temp_lag_1']       = out['avg_temp_celsius'].shift(1)
    out['sal_lag_1']        = out['avg_salinity_psu'].shift(1)
    out['self_lag_2']       = out[col].shift(2)
    out['self_lag_12']      = out[col].shift(12)
    out['self_rolling_3mo'] = out[col].rolling(3).mean().shift(1)
    return out.dropna(subset=FEATURES + [col])


# ── 1. LOAD ALL CONFORMAL BUNDLES ─────────────────────────────────────────────

bundles = {}
for fname in MODEL_DIR.glob("*_conformal.pkl"):
    with open(fname, 'rb') as f:
        b = pickle.load(f)
    key = fname.stem.replace('_conformal', '')
    bundles[key] = b

print(f"Loaded {len(bundles)} conformal bundles\n")

if not bundles:
    print("No conformal bundles found. Run train_conformal.py first.")
    exit()


# ── 2. RESULTS TABLE ──────────────────────────────────────────────────────────

rows = []
for key, b in bundles.items():
    rows.append({
        'Model':           key,
        'Region':          b['region'],
        'Depth':           b['depth'],
        'Variable':        b['short_name'],
        'N_calib':         b['n_calibration'],
        'Target_cov':      f"{int((1-b['alpha'])*100)}%",
        'CV_cov':          f"{b['cv_coverage']:.1%}",
        'Test_cov':        f"{b['test_coverage']:.1%}",
        'MAE':             round(b['test_mae'], 4),
        'RMSE':            round(b['test_rmse'], 4),
        'Q_hat':           round(b['q_hat'], 4),
        'Width':           round(b['interval_width'], 4),
    })

results_df = pd.DataFrame(rows)
print("=== COVERAGE TABLE ===")
print(results_df.to_string(index=False))
results_df.to_csv(MODEL_DIR / "conformal_eval_results.csv", index=False)
print(f"\nSaved: {MODEL_DIR}/conformal_eval_results.csv")


# ── 3. COVERAGE VS ALPHA CURVE ────────────────────────────────────────────────

alphas = np.arange(0.05, 0.50, 0.05)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, var_filter in zip(axes, ['temp', 'salinity']):
    target_coverages   = []
    empirical_coverages = []

    for alpha in alphas:
        coverages_at_alpha = []
        col = 'avg_temp_celsius' if var_filter == 'temp' else 'avg_salinity_psu'

        for key, b in bundles.items():
            if b['short_name'] != var_filter:
                continue
            residuals = b['residuals']
            n         = len(residuals)
            level     = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
            q         = np.quantile(residuals, level)

            try:
                df  = load_region_depth(b['region'], b['depth'])
                df2 = build_features(df, col)
                y   = df2[col].values
                preds   = b['model'].predict(df2[FEATURES].values)
                covered = np.mean(np.abs(y - preds) <= q)
                coverages_at_alpha.append(covered)
            except Exception:
                continue

        if coverages_at_alpha:
            target_coverages.append(1 - alpha)
            empirical_coverages.append(np.mean(coverages_at_alpha))

    ax.plot(target_coverages, target_coverages,
            'k--', linewidth=1.5, label='Perfect calibration', alpha=0.7)
    ax.plot(target_coverages, empirical_coverages,
            'o-', color='#0EA5E9', linewidth=2.5, markersize=8,
            label='CV+ conformal (empirical)')
    ax.fill_between(target_coverages,
                    [max(t - 0.05, 0) for t in target_coverages],
                    [min(t + 0.05, 1.0) for t in target_coverages],
                    alpha=0.12, color='gray', label='±5% tolerance')
    ax.set_xlabel('Target coverage (1 - α)', fontsize=12)
    ax.set_ylabel('Empirical coverage', fontsize=12)
    ax.set_title(f'Coverage calibration — {var_filter.capitalize()}', fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.05)
    ax.grid(True, alpha=0.3)

plt.suptitle('Conformal Prediction Coverage Guarantee\n'
             'Arabian Sea & Bay of Bengal — All Depth Zones',
             fontsize=14)
plt.tight_layout()
plt.savefig(MODEL_DIR / "coverage_calibration_plot.png",
            dpi=150, bbox_inches='tight')
print("Saved: coverage_calibration_plot.png")
plt.show()


# ── 4. INTERVAL WIDTH vs NAIVE BASELINE ───────────────────────────────────────

fig, ax = plt.subplots(figsize=(12, 5))
labels, conformal_widths, naive_widths = [], [], []

for key, b in sorted(bundles.items()):
    label = (f"{b['region'][:2]}\n{b['depth'][:4]}\n{b['short_name'][:4]}")
    labels.append(label)
    conformal_widths.append(b['q_hat'] * 2)
    naive_widths.append(np.std(b['residuals']) * 4)

x = np.arange(len(labels))
w = 0.38
ax.bar(x - w/2, conformal_widths, w,
       label='CV+ Conformal (90% guarantee)', color='#0EA5E9', alpha=0.85)
ax.bar(x + w/2, naive_widths, w,
       label='Naive ±2σ (no guarantee)', color='#E24B4A', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel('Total prediction interval width', fontsize=12)
ax.set_title('Conformal Intervals vs Naive ±2σ Baseline', fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(MODEL_DIR / "interval_width_comparison.png",
            dpi=150, bbox_inches='tight')
print("Saved: interval_width_comparison.png")
plt.show()


# ── 5. LATEX TABLE ────────────────────────────────────────────────────────────

print("\n=== LATEX TABLE ===\n")
print(r"\begin{table}[h]")
print(r"\centering")
print(r"\caption{Conformal Prediction Evaluation — 90\% Coverage Target}")
print(r"\label{tab:conformal}")
print(r"\begin{tabular}{llllrrrrrr}")
print(r"\hline")
print(r"Region & Depth & Var & N & CV Cov & Test Cov & MAE & RMSE & Width \\")
print(r"\hline")
for _, row in results_df.iterrows():
    r = row['Region'].replace('Bay of Bengal','BoB').replace('Arabian Sea','AS')
    print(f"{r} & {row['Depth'][:4]} & {row['Variable']} & {row['N_calib']} & "
          f"{row['CV_cov']} & {row['Test_cov']} & "
          f"{row['MAE']} & {row['RMSE']} & {row['Width']} \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")