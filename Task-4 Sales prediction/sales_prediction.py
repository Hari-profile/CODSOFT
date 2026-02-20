# ============================================================
# SALES PREDICTION USING PYTHON
# CodSoft Machine Learning Internship - Task 4
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE DATA
# ─────────────────────────────────────────────

df = pd.read_csv("advertising.csv")
df.columns = [c.strip() for c in df.columns]          # tidy whitespace

print("=" * 55)
print("  SALES PREDICTION – Advertising Dataset")
print("=" * 55)

print(f"\n── Dataset Shape ──")
print(f"  Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

print(f"\n── First 5 Rows ──")
print(df.head().to_string(index=False))

print(f"\n── Descriptive Statistics ──")
print(df.describe().round(2).to_string())

print(f"\n── Missing Values ──")
print(df.isnull().sum().to_string())

feature_cols = ["TV", "Radio", "Newspaper"]

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────

palette  = {"TV": "#4C72B0", "Radio": "#DD8452", "Newspaper": "#55A868", "Sales": "#C44E52"}
col_list = list(palette.keys())

# 2a. Distribution histograms
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle("Feature & Target Distributions", fontsize=14, fontweight="bold")

for ax, col in zip(axes, col_list):
    ax.hist(df[col], bins=18, color=palette[col], edgecolor="white", alpha=0.88)
    ax.axvline(df[col].mean(),   color="black",  linestyle="--", linewidth=1.3,
               label=f"Mean: {df[col].mean():.1f}")
    ax.axvline(df[col].median(), color="dimgray", linestyle=":",  linewidth=1.3,
               label=f"Median: {df[col].median():.1f}")
    ax.set_title(col, fontsize=11, fontweight="bold")
    ax.set_xlabel("Value ($000s)" if col != "Sales" else "Sales (units)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=7.5)

plt.tight_layout()
plt.savefig("sales_distributions.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_distributions.png")

# 2b. Scatter plots: each channel vs Sales with regression line
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Advertising Spend vs Sales", fontsize=14, fontweight="bold")

for ax, col in zip(axes, feature_cols):
    ax.scatter(df[col], df["Sales"], alpha=0.55, color=palette[col],
               s=35, edgecolors="white", linewidths=0.4)
    m, b  = np.polyfit(df[col], df["Sales"], 1)
    xline = np.linspace(df[col].min(), df[col].max(), 300)
    corr  = df[col].corr(df["Sales"])
    ax.plot(xline, m * xline + b, color="black", linewidth=1.8,
            linestyle="--", label=f"r = {corr:.3f}")
    ax.set_xlabel(f"{col} Budget ($000s)", fontsize=10)
    ax.set_ylabel("Sales (units)", fontsize=10)
    ax.set_title(f"{col} vs Sales", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("sales_scatter_plots.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_scatter_plots.png")

# 2c. Correlation heatmap
plt.figure(figsize=(6, 5))
corr  = df.corr()
mask  = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdYlGn",
            mask=mask, linewidths=0.6, square=True,
            annot_kws={"size": 12})
plt.title("Correlation Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("sales_correlation_heatmap.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_correlation_heatmap.png")

# 2d. Boxplots – spread per channel (normalised 0-1 for side-by-side)
plt.figure(figsize=(7, 5))
norm_df = (df[feature_cols] - df[feature_cols].min()) / \
          (df[feature_cols].max() - df[feature_cols].min())
bplot = plt.boxplot(
    [norm_df[c] for c in feature_cols],
    labels=feature_cols, patch_artist=True, notch=True,
    medianprops={"color": "black", "linewidth": 2}
)
for patch, col in zip(bplot["boxes"], feature_cols):
    patch.set_facecolor(palette[col])
    patch.set_alpha(0.75)
plt.ylabel("Normalised Spend (0–1)", fontsize=10)
plt.title("Advertising Budget Spread by Channel", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("sales_boxplots.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_boxplots.png")

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────

df["TV_Radio_Interaction"] = df["TV"] * df["Radio"]
df["Total_Spend"]          = df["TV"] + df["Radio"] + df["Newspaper"]
df["TV_Share"]             = df["TV"]    / (df["Total_Spend"] + 1e-9)
df["Radio_Share"]          = df["Radio"] / (df["Total_Spend"] + 1e-9)

engineered = ["TV", "Radio", "Newspaper",
              "TV_Radio_Interaction", "Total_Spend",
              "TV_Share", "Radio_Share"]

print(f"\n[✓] Feature engineering done — {len(engineered)} features total")

# ─────────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────────

X = df[engineered].values
y = df["Sales"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"[✓] Train: {len(X_train)} rows  |  Test: {len(X_test)} rows")

# ─────────────────────────────────────────────
# 5. TRAIN & COMPARE MULTIPLE MODELS
# ─────────────────────────────────────────────

models = {
    "Linear Regression"    : LinearRegression(),
    "Ridge Regression"     : Ridge(alpha=1.0),
    "Lasso Regression"     : Lasso(alpha=0.05),
    "Decision Tree"        : DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest"        : RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting"    : GradientBoostingRegressor(n_estimators=100, random_state=42),
}

def get_metrics(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return {
        "MAE"  : mean_absolute_error(yte, pred),
        "RMSE" : np.sqrt(mean_squared_error(yte, pred)),
        "R²"   : r2_score(yte, pred),
    }

print(f"\n── Test-Set Results ──")
print(f"  {'Model':<24}  {'MAE':>7}  {'RMSE':>7}  {'R²':>7}")
print("  " + "─" * 52)

results = {}
for name, mdl in models.items():
    m = get_metrics(mdl, X_train_sc, y_train, X_test_sc, y_test)
    results[name] = m
    print(f"  {name:<24}  {m['MAE']:>7.3f}  {m['RMSE']:>7.3f}  {m['R²']:>7.4f}")

# Cross-validation R²
print(f"\n── 5-Fold Cross-Validation R² ──")
cv_scores = {}
for name, mdl in models.items():
    sc = cross_val_score(mdl, X_train_sc, y_train, cv=5, scoring="r2")
    cv_scores[name] = sc
    print(f"  {name:<24}  Mean: {sc.mean():.4f}  Std: {sc.std():.4f}")

# Model comparison bar chart
short  = ["Lin.Reg", "Ridge", "Lasso", "Dec.Tree", "Rnd.Forest", "Grad.Boost"]
colors = ["#4C72B0", "#6A8FBF", "#DD8452", "#C44E52", "#55A868", "#8172B2"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Model Comparison – Test Set", fontsize=14, fontweight="bold")

for ax, metric in zip(axes, ["MAE", "RMSE", "R²"]):
    vals = [results[m][metric] for m in models]
    bars = ax.bar(short, vals, color=colors, edgecolor="white", width=0.55)
    ax.set_title(metric, fontsize=12, fontweight="bold")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004 * (max(vals) - min(vals) + 1e-9),
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("sales_model_comparison.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_model_comparison.png")

# ─────────────────────────────────────────────
# 6. HYPERPARAMETER TUNING – GRADIENT BOOSTING
# ─────────────────────────────────────────────

print("\n── Tuning Gradient Boosting ──")
param_grid = {
    "n_estimators"  : [100, 200],
    "max_depth"     : [3, 4, 5],
    "learning_rate" : [0.05, 0.1, 0.15],
    "subsample"     : [0.8, 1.0],
}
gs = GridSearchCV(
    GradientBoostingRegressor(random_state=42),
    param_grid, cv=5, scoring="r2", n_jobs=-1
)
gs.fit(X_train_sc, y_train)

best_model = gs.best_estimator_
y_pred     = best_model.predict(X_test_sc)

final_mae  = mean_absolute_error(y_test, y_pred)
final_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
final_r2   = r2_score(y_test, y_pred)

print(f"  Best Params   : {gs.best_params_}")
print(f"  Best CV R²    : {gs.best_score_:.4f}")
print(f"\n── Final Test Metrics (Tuned Gradient Boosting) ──")
print(f"  MAE  : {final_mae:.4f}")
print(f"  RMSE : {final_rmse:.4f}")
print(f"  R²   : {final_r2:.4f}")

# ─────────────────────────────────────────────
# 7. ACTUAL vs PREDICTED + RESIDUALS
# ─────────────────────────────────────────────

residuals = y_test - y_pred
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Tuned Gradient Boosting – Prediction Diagnostics",
             fontsize=14, fontweight="bold")

# Actual vs Predicted
ax1 = axes[0]
ax1.scatter(y_test, y_pred, alpha=0.65, color="#4C72B0",
            s=45, edgecolors="white", linewidths=0.4)
lo = min(y_test.min(), y_pred.min()) - 0.5
hi = max(y_test.max(), y_pred.max()) + 0.5
ax1.plot([lo, hi], [lo, hi], "k--", linewidth=1.8, label="Perfect fit")
ax1.set_xlabel("Actual Sales", fontsize=11)
ax1.set_ylabel("Predicted Sales", fontsize=11)
ax1.set_title(f"Actual vs Predicted  (R² = {final_r2:.4f})", fontsize=11, fontweight="bold")
ax1.legend(fontsize=9)

# Residuals
ax2 = axes[1]
ax2.scatter(y_pred, residuals, alpha=0.65, color="#DD8452",
            s=45, edgecolors="white", linewidths=0.4)
ax2.axhline(0, color="black", linestyle="--", linewidth=1.8)
ax2.set_xlabel("Predicted Sales", fontsize=11)
ax2.set_ylabel("Residuals", fontsize=11)
ax2.set_title("Residuals Plot", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("sales_actual_vs_predicted.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_actual_vs_predicted.png")

# Residuals distribution
plt.figure(figsize=(7, 4))
plt.hist(residuals, bins=18, color="#8172B2", edgecolor="white", alpha=0.85)
plt.axvline(0, color="black", linestyle="--", linewidth=1.5)
plt.xlabel("Residual Value", fontsize=11)
plt.ylabel("Frequency", fontsize=11)
plt.title("Residuals Distribution", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("sales_residuals_distribution.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_residuals_distribution.png")

# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCE
# ─────────────────────────────────────────────

importances = best_model.feature_importances_
sorted_idx  = np.argsort(importances)

plt.figure(figsize=(8, 5))
bar_colors = [palette.get(engineered[i], "#4C72B0") for i in sorted_idx]
bars = plt.barh(
    [engineered[i] for i in sorted_idx],
    importances[sorted_idx],
    color=bar_colors, edgecolor="white"
)
plt.xlabel("Importance Score", fontsize=11)
plt.title("Feature Importance – Gradient Boosting", fontsize=13, fontweight="bold")
for bar, v in zip(bars, importances[sorted_idx]):
    plt.text(v + 0.002, bar.get_y() + bar.get_height() / 2,
             f"{v:.4f}", va="center", fontsize=8.5)
plt.tight_layout()
plt.savefig("sales_feature_importance.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_feature_importance.png")

# ─────────────────────────────────────────────
# 9. SALES PREDICTION SIMULATOR
# ─────────────────────────────────────────────

def predict_sales(tv, radio, newspaper):
    tv_radio    = tv * radio
    total       = tv + radio + newspaper
    tv_share    = tv    / (total + 1e-9)
    radio_share = radio / (total + 1e-9)
    feats       = np.array([[tv, radio, newspaper,
                              tv_radio, total, tv_share, radio_share]])
    feats_sc    = scaler.transform(feats)
    return round(best_model.predict(feats_sc)[0], 2)

scenarios = [
    ("Low Budget",      20,   5,  10),
    ("TV Heavy",       230,  38,  69),   # mirrors row 1 of dataset
    ("Balanced Mix",   120,  30,  40),
    ("Radio Focused",   50,  45,   5),
    ("High Budget",    250,  45,  60),
]

print("\n── Sales Prediction Simulator ──")
print(f"  {'Scenario':<18}  {'TV':>5}  {'Radio':>6}  {'News':>5}  {'Predicted Sales':>16}")
print("  " + "─" * 58)
for label, tv, radio, news in scenarios:
    pred = predict_sales(tv, radio, news)
    print(f"  {label:<18}  {tv:>5.0f}  {radio:>6.0f}  {news:>5.0f}  {pred:>16.2f}")

# ─────────────────────────────────────────────
# 10. SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────

med_tv    = df["TV"].median()
med_radio = df["Radio"].median()
med_news  = df["Newspaper"].median()

tv_range    = np.linspace(0.7,  296.4, 100)
radio_range = np.linspace(0.0,   49.6, 100)
news_range  = np.linspace(0.3,  114.0, 100)

tv_preds    = [predict_sales(t,       med_radio, med_news) for t in tv_range]
radio_preds = [predict_sales(med_tv,  r,         med_news) for r in radio_range]
news_preds  = [predict_sales(med_tv,  med_radio, n       ) for n in news_range]

plt.figure(figsize=(10, 5))
plt.plot(tv_range / tv_range.max(),
         tv_preds,    color="#4C72B0", linewidth=2.2, label="TV spend")
plt.plot(radio_range / radio_range.max(),
         radio_preds, color="#DD8452", linewidth=2.2, label="Radio spend")
plt.plot(news_range / news_range.max(),
         news_preds,  color="#55A868", linewidth=2.2, label="Newspaper spend")
plt.xlabel("Spend (normalised 0→max)", fontsize=11)
plt.ylabel("Predicted Sales (units)", fontsize=11)
plt.title("Sensitivity Analysis – Sales vs Channel Spend\n"
          "(Other channels held at median)", fontsize=12, fontweight="bold")
plt.legend(fontsize=10)
plt.grid(True, alpha=0.25, linestyle="--")
plt.tight_layout()
plt.savefig("sales_sensitivity_analysis.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: sales_sensitivity_analysis.png")

# ─────────────────────────────────────────────
# 11. FINAL SUMMARY
# ─────────────────────────────────────────────

top_feat = engineered[np.argmax(importances)]
print("\n" + "=" * 57)
print("  SALES PREDICTION – FINAL SUMMARY")
print("=" * 57)
print(f"  Dataset       : {len(df)} records  |  3 ad channels + Sales")
print(f"  Features Used : {len(engineered)} (3 raw + 4 engineered)")
print(f"  Best Model    : Tuned Gradient Boosting Regressor")
print(f"  Best CV R²    : {gs.best_score_:.4f}")
print(f"  Test MAE      : {final_mae:.4f}")
print(f"  Test RMSE     : {final_rmse:.4f}")
print(f"  Test R²       : {final_r2:.4f}")
print(f"  Top Feature   : {top_feat}")
print("=" * 57)
print("\n[✓] Pipeline complete. All charts saved.\n")
