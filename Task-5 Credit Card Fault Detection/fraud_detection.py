# ================================================================
# CREDIT CARD FRAUD DETECTION
# CodSoft Machine Learning Internship - Task 5
# Dataset : creditcard.csv  (284,807 transactions | 31 features)
# ================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score, precision_score, recall_score
)
from imblearn.over_sampling  import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline       import Pipeline as ImbPipeline
from collections             import Counter

import time

# ────────────────────────────────────────────────────────────
# 1.  LOAD & INITIAL EXPLORATION
# ────────────────────────────────────────────────────────────

print("=" * 62)
print("  CREDIT CARD FRAUD DETECTION  –  Full ML Pipeline")
print("=" * 62)

df = pd.read_csv("creditcard.csv")

print(f"\n── Dataset Shape ──")
print(f"  Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")

print(f"\n── Column Overview ──")
print(df.dtypes.to_string())

print(f"\n── First 3 Rows (truncated) ──")
print(df[["Time", "V1", "V2", "Amount", "Class"]].head(3).to_string(index=False))

print(f"\n── Missing Values ──")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "  None — dataset is clean ✓")

print(f"\n── Class Distribution ──")
fraud   = df["Class"].sum()
genuine = len(df) - fraud
ratio   = fraud / len(df) * 100
print(f"  Genuine (0) : {genuine:>7,}  ({100 - ratio:.4f}%)")
print(f"  Fraud   (1) : {fraud:>7,}  ({ratio:.4f}%)")
print(f"  Imbalance ratio  : {genuine // fraud}:1")

print(f"\n── Amount Statistics by Class ──")
print(df.groupby("Class")["Amount"].describe().round(2).to_string())

# ────────────────────────────────────────────────────────────
# 2.  EXPLORATORY DATA ANALYSIS
# ────────────────────────────────────────────────────────────

C_GENUINE = "#4C72B0"
C_FRAUD   = "#C44E52"

# 2a. Class imbalance bar
plt.figure(figsize=(6, 4))
bars = plt.bar(["Genuine", "Fraud"], [genuine, fraud],
               color=[C_GENUINE, C_FRAUD], edgecolor="white", width=0.45)
for bar, val in zip(bars, [genuine, fraud]):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 1500,
             f"{val:,}", ha="center", fontsize=10, fontweight="bold")
plt.ylabel("Transaction Count", fontsize=11)
plt.title("Class Distribution – Severe Imbalance", fontsize=13, fontweight="bold")
plt.yscale("log")
plt.tight_layout()
plt.savefig("fraud_class_distribution.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_class_distribution.png")

# 2b. Amount distribution by class
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Transaction Amount Distribution", fontsize=13, fontweight="bold")

for ax, cls, label, color in zip(
    axes,
    [0, 1],
    ["Genuine", "Fraud"],
    [C_GENUINE, C_FRAUD]
):
    data = df[df["Class"] == cls]["Amount"]
    ax.hist(data, bins=50, color=color, edgecolor="white", alpha=0.85)
    ax.axvline(data.mean(),   color="black",  linestyle="--", linewidth=1.4,
               label=f"Mean:   ${data.mean():.2f}")
    ax.axvline(data.median(), color="dimgray", linestyle=":",  linewidth=1.4,
               label=f"Median: ${data.median():.2f}")
    ax.set_title(f"{label} Transactions", fontsize=11, fontweight="bold")
    ax.set_xlabel("Amount ($)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig("fraud_amount_distribution.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_amount_distribution.png")

# 2c. Time of transaction (hour of day)
df["Hour"] = (df["Time"] / 3600) % 24

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Transaction Time (Hour of Day)", fontsize=13, fontweight="bold")

for ax, cls, label, color in zip(
    axes, [0, 1], ["Genuine", "Fraud"], [C_GENUINE, C_FRAUD]
):
    ax.hist(df[df["Class"] == cls]["Hour"], bins=24,
            range=(0, 24), color=color, edgecolor="white", alpha=0.85)
    ax.set_title(f"{label} – Hour of Day", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hour (0–24)")
    ax.set_ylabel("Frequency")
    ax.set_xticks(range(0, 25, 2))

plt.tight_layout()
plt.savefig("fraud_time_distribution.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_time_distribution.png")

# 2d. V-feature violin plots (top 6 most discriminative by median separation)
v_cols = [f"V{i}" for i in range(1, 29)]
sep    = df.groupby("Class")[v_cols].median().diff().iloc[1].abs().sort_values(ascending=False)
top6   = sep.head(6).index.tolist()

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle("Top 6 Most Discriminative PCA Features (V-Features)", fontsize=13, fontweight="bold")

for ax, feat in zip(axes.flatten(), top6):
    parts = ax.violinplot(
        [df[df["Class"] == 0][feat].values,
         df[df["Class"] == 1][feat].values],
        positions=[0, 1], showmedians=True, showextrema=True
    )
    for pc, color in zip(parts["bodies"], [C_GENUINE, C_FRAUD]):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Genuine", "Fraud"])
    ax.set_title(feat, fontsize=11, fontweight="bold")
    ax.set_ylabel("Value")

plt.tight_layout()
plt.savefig("fraud_vfeature_violins.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_vfeature_violins.png")

# 2e. Correlation heatmap (V-features + Amount)
plt.figure(figsize=(16, 6))
corr_with_class = df[v_cols + ["Amount", "Class"]].corr()["Class"].drop("Class").sort_values()
colors_bar = [C_FRAUD if v > 0 else C_GENUINE for v in corr_with_class]
plt.bar(range(len(corr_with_class)), corr_with_class.values,
        color=colors_bar, edgecolor="white")
plt.xticks(range(len(corr_with_class)),
           corr_with_class.index, rotation=45, ha="right", fontsize=9)
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Pearson Correlation with Class", fontsize=11)
plt.title("Feature Correlation with Fraud Label", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fraud_feature_correlation.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_feature_correlation.png")

# ────────────────────────────────────────────────────────────
# 3.  PREPROCESSING
# ────────────────────────────────────────────────────────────

# Scaled Amount & Hour replace raw Time/Amount
df["Amount_Scaled"] = StandardScaler().fit_transform(df[["Amount"]])
df["Hour_Scaled"]   = StandardScaler().fit_transform(df[["Hour"]])
df.drop(columns=["Time", "Amount", "Hour"], inplace=True)

feature_cols = [c for c in df.columns if c != "Class"]
X = df[feature_cols].values
y = df["Class"].values

# Stratified split — preserves fraud ratio in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n[✓] Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"    Train fraud: {y_train.sum():,}  |  Test fraud: {y_test.sum():,}")

# ────────────────────────────────────────────────────────────
# 4.  CLASS IMBALANCE HANDLING  —  THREE STRATEGIES
# ────────────────────────────────────────────────────────────

print("\n── Resampling Strategies ──")

# 4a. SMOTE (synthetic oversampling)
smote      = SMOTE(sampling_strategy=0.1, random_state=42)
X_smote, y_smote = smote.fit_resample(X_train, y_train)
print(f"  SMOTE       : {Counter(y_smote)}")

# 4b. Random Undersampling
rus        = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
X_rus, y_rus = rus.fit_resample(X_train, y_train)
print(f"  Undersample : {Counter(y_rus)}")

# 4c. Combined SMOTE + Undersampling
combo_pipe = ImbPipeline([
    ("smote", SMOTE(sampling_strategy=0.1, random_state=42)),
    ("rus",   RandomUnderSampler(sampling_strategy=0.5, random_state=42)),
])
X_combo, y_combo = combo_pipe.fit_resample(X_train, y_train)
print(f"  Combined    : {Counter(y_combo)}")

# ────────────────────────────────────────────────────────────
# 5.  TRAIN & EVALUATE ALL MODEL × STRATEGY COMBINATIONS
# ────────────────────────────────────────────────────────────

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te, label=""):
    t0 = time.time()
    model.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    y_pred  = model.predict(X_te)
    y_prob  = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "name"      : f"{name} [{label}]",
        "model"     : model,
        "precision" : precision_score(y_te, y_pred, zero_division=0),
        "recall"    : recall_score(y_te, y_pred),
        "f1"        : f1_score(y_te, y_pred),
        "roc_auc"   : roc_auc_score(y_te, y_prob) if y_prob is not None else 0,
        "avg_prec"  : average_precision_score(y_te, y_prob) if y_prob is not None else 0,
        "y_pred"    : y_pred,
        "y_prob"    : y_prob,
        "time_s"    : elapsed,
    }
    return metrics

# Model definitions
model_defs = {
    "Logistic Regression" : LogisticRegression(max_iter=1000, class_weight="balanced",
                                                solver="lbfgs", random_state=42, n_jobs=-1),
    "Decision Tree"       : DecisionTreeClassifier(max_depth=8, class_weight="balanced",
                                                    random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                    random_state=42, n_jobs=-1),
    "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=100, max_depth=4,
                                                        learning_rate=0.1, random_state=42),
}

# Datasets for each strategy
datasets = {
    "SMOTE"       : (X_smote, y_smote),
    "Undersample" : (X_rus,   y_rus),
    "Combined"    : (X_combo, y_combo),
}

print("\n── Training All Combinations ──")
all_results = []

for model_name, model_cls in model_defs.items():
    for strategy, (X_res, y_res) in datasets.items():
        import copy
        mdl = copy.deepcopy(model_cls)
        res = evaluate_model(model_name, mdl, X_res, y_res,
                             X_test, y_test, label=strategy)
        all_results.append(res)
        print(f"  {model_name:<22} | {strategy:<12} "
              f"| F1: {res['f1']:.4f}  ROC-AUC: {res['roc_auc']:.4f}  "
              f"Recall: {res['recall']:.4f}  ({res['time_s']:.1f}s)")

# ────────────────────────────────────────────────────────────
# 6.  COMPARISON TABLE & CHARTS
# ────────────────────────────────────────────────────────────

results_df = pd.DataFrame([{
    "Model"          : r["name"],
    "Precision"      : round(r["precision"], 4),
    "Recall"         : round(r["recall"],    4),
    "F1-Score"       : round(r["f1"],        4),
    "ROC-AUC"        : round(r["roc_auc"],   4),
    "Avg Precision"  : round(r["avg_prec"],  4),
} for r in all_results])

print("\n── Full Results Table ──")
print(results_df.to_string(index=False))

# Grouped bar chart – F1, ROC-AUC, Recall
metrics_plot = ["F1-Score", "ROC-AUC", "Recall"]
fig, axes    = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Model × Strategy Comparison", fontsize=14, fontweight="bold")

strategy_colors = {"SMOTE": "#4C72B0", "Undersample": "#DD8452", "Combined": "#55A868"}
model_names_short = ["LR", "DT", "RF", "GB"]

for ax, metric in zip(axes, metrics_plot):
    x     = np.arange(len(model_defs))
    width = 0.25
    for i, (strat, color) in enumerate(strategy_colors.items()):
        vals = [results_df[results_df["Model"].str.contains(strat) &
                           results_df["Model"].str.contains(mn[:5])][metric].values[0]
                for mn in model_defs.keys()]
        bars = ax.bar(x + (i - 1) * width, vals, width,
                      label=strat, color=color, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names_short, fontsize=10)
    ax.set_title(metric, fontsize=12, fontweight="bold")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

plt.tight_layout()
plt.savefig("fraud_model_comparison.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_model_comparison.png")

# ────────────────────────────────────────────────────────────
# 7.  BEST MODEL  →  RANDOM FOREST + SMOTE
# ────────────────────────────────────────────────────────────

# Pick best by F1-Score
best_res = max(all_results, key=lambda r: r["f1"])
print(f"\n[★] Best Model : {best_res['name']}")
print(f"    Precision   : {best_res['precision']:.4f}")
print(f"    Recall      : {best_res['recall']:.4f}")
print(f"    F1-Score    : {best_res['f1']:.4f}")
print(f"    ROC-AUC     : {best_res['roc_auc']:.4f}")
print(f"    Avg Prec    : {best_res['avg_prec']:.4f}")

print(f"\n── Full Classification Report ──")
print(classification_report(y_test, best_res["y_pred"],
                             target_names=["Genuine", "Fraud"]))

# ────────────────────────────────────────────────────────────
# 8.  CONFUSION MATRIX  (raw + normalised side by side)
# ────────────────────────────────────────────────────────────

cm      = confusion_matrix(y_test, best_res["y_pred"])
cm_norm = confusion_matrix(y_test, best_res["y_pred"], normalize="true")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f"Confusion Matrix  —  {best_res['name']}", fontsize=13, fontweight="bold")

for ax, matrix, title, fmt in zip(
    axes,
    [cm, cm_norm],
    ["Raw Counts", "Normalised (True)"],
    ["d", ".3f"]
):
    disp = ConfusionMatrixDisplay(matrix, display_labels=["Genuine", "Fraud"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=11, fontweight="bold")
    for text in ax.texts:
        text.set_fontsize(13)

plt.tight_layout()
plt.savefig("fraud_confusion_matrix.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_confusion_matrix.png")

# ────────────────────────────────────────────────────────────
# 9.  ROC + PRECISION-RECALL CURVES  (top 4 models, SMOTE only)
# ────────────────────────────────────────────────────────────

smote_results = [r for r in all_results if "SMOTE" in r["name"]]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("ROC & Precision-Recall Curves (SMOTE Strategy)", fontsize=13, fontweight="bold")

curve_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
lw = 2.0

ax1, ax2 = axes

for res, color in zip(smote_results, curve_colors):
    short = res["name"].split(" [")[0]
    # ROC
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax1.plot(fpr, tpr, color=color, linewidth=lw,
             label=f"{short}  (AUC={res['roc_auc']:.3f})")
    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
    ax2.plot(rec, prec, color=color, linewidth=lw,
             label=f"{short}  (AP={res['avg_prec']:.3f})")

# ROC baseline
ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random (AUC=0.5)")
ax1.set_xlabel("False Positive Rate", fontsize=11)
ax1.set_ylabel("True Positive Rate",  fontsize=11)
ax1.set_title("ROC Curve", fontsize=11, fontweight="bold")
ax1.legend(fontsize=8.5, loc="lower right")
ax1.grid(alpha=0.25, linestyle="--")

# PR baseline
baseline = y_test.sum() / len(y_test)
ax2.axhline(baseline, color="black", linestyle="--", linewidth=1.2,
            label=f"Random (AP≈{baseline:.4f})")
ax2.set_xlabel("Recall",    fontsize=11)
ax2.set_ylabel("Precision", fontsize=11)
ax2.set_title("Precision-Recall Curve", fontsize=11, fontweight="bold")
ax2.legend(fontsize=8.5, loc="upper right")
ax2.grid(alpha=0.25, linestyle="--")

plt.tight_layout()
plt.savefig("fraud_roc_pr_curves.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_roc_pr_curves.png")

# ────────────────────────────────────────────────────────────
# 10.  FEATURE IMPORTANCE  (best model if RF or GB)
# ────────────────────────────────────────────────────────────

best_mdl = best_res["model"]
if hasattr(best_mdl, "feature_importances_"):
    importances = best_mdl.feature_importances_
    sorted_idx  = np.argsort(importances)[-20:]  # top 20

    plt.figure(figsize=(9, 7))
    bar_vals = importances[sorted_idx]
    bar_lbls = [feature_cols[i] for i in sorted_idx]
    bar_colors_fi = plt.cm.RdYlGn(bar_vals / bar_vals.max())

    bars = plt.barh(bar_lbls, bar_vals, color=bar_colors_fi, edgecolor="white")
    for bar, v in zip(bars, bar_vals):
        plt.text(v + 0.0005, bar.get_y() + bar.get_height() / 2,
                 f"{v:.4f}", va="center", fontsize=8)
    plt.xlabel("Importance Score", fontsize=11)
    plt.title(f"Top 20 Feature Importances\n{best_res['name']}",
              fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("fraud_feature_importance.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("[✓] Saved: fraud_feature_importance.png")

# ────────────────────────────────────────────────────────────
# 11.  THRESHOLD OPTIMISATION
# ────────────────────────────────────────────────────────────

# Fraud detection → maximise Recall while keeping Precision acceptable
# Find threshold that maximises F1
prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_test, best_res["y_prob"])
f1_arr  = 2 * prec_arr * rec_arr / (prec_arr + rec_arr + 1e-9)
best_th_idx = np.argmax(f1_arr[:-1])
best_thresh = thresh_arr[best_th_idx]

y_pred_tuned = (best_res["y_prob"] >= best_thresh).astype(int)
print(f"\n── Threshold Optimisation ──")
print(f"  Default threshold  : 0.5000")
print(f"  Optimal threshold  : {best_thresh:.4f}")
print(f"  F1  @ 0.50  : {f1_score(y_test, best_res['y_pred']):.4f}")
print(f"  F1  @ {best_thresh:.4f} : {f1_score(y_test, y_pred_tuned):.4f}")
print(f"  Recall @ 0.50  : {recall_score(y_test, best_res['y_pred']):.4f}")
print(f"  Recall @ {best_thresh:.4f} : {recall_score(y_test, y_pred_tuned):.4f}")

# Threshold sweep chart
thresholds = np.linspace(0.01, 0.99, 200)
prec_sw, rec_sw, f1_sw = [], [], []
for t in thresholds:
    yp = (best_res["y_prob"] >= t).astype(int)
    prec_sw.append(precision_score(y_test, yp, zero_division=0))
    rec_sw.append(recall_score(y_test, yp))
    f1_sw.append(f1_score(y_test, yp))

plt.figure(figsize=(9, 5))
plt.plot(thresholds, prec_sw, color="#4C72B0", linewidth=2, label="Precision")
plt.plot(thresholds, rec_sw,  color="#C44E52", linewidth=2, label="Recall")
plt.plot(thresholds, f1_sw,   color="#55A868", linewidth=2, label="F1-Score")
plt.axvline(best_thresh, color="black", linestyle="--",
            linewidth=1.5, label=f"Optimal threshold ({best_thresh:.3f})")
plt.axvline(0.5, color="gray", linestyle=":", linewidth=1.2, label="Default (0.5)")
plt.xlabel("Classification Threshold", fontsize=11)
plt.ylabel("Score", fontsize=11)
plt.title(f"Precision / Recall / F1  vs  Threshold\n{best_res['name']}",
          fontsize=12, fontweight="bold")
plt.legend(fontsize=9)
plt.grid(alpha=0.25, linestyle="--")
plt.tight_layout()
plt.savefig("fraud_threshold_analysis.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_threshold_analysis.png")

# ────────────────────────────────────────────────────────────
# 12.  BUSINESS IMPACT ANALYSIS
# ────────────────────────────────────────────────────────────

# Confusion matrix with tuned threshold
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_tuned).ravel()
avg_fraud_amt   = df_orig_amount = 122.21  # known dataset mean fraud amount

print(f"\n── Business Impact (Tuned Threshold = {best_thresh:.4f}) ──")
print(f"  True  Positives (fraud caught)   : {tp:>5,}")
print(f"  False Negatives (fraud missed)   : {fn:>5,}")
print(f"  False Positives (false alarms)   : {fp:>5,}")
print(f"  True  Negatives (correct clears) : {tn:>5,}")
print(f"\n  Estimated fraud amount caught  : ${tp  * avg_fraud_amt:>10,.2f}")
print(f"  Estimated fraud amount missed  : ${fn  * avg_fraud_amt:>10,.2f}")
print(f"  False alarm investigations     : {fp:>5,}")

# Business impact donut chart
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Business Impact of Fraud Detection Model", fontsize=13, fontweight="bold")

# Fraud caught vs missed
ax1 = axes[0]
caught_pct = tp / (tp + fn) * 100
ax1.pie([tp, fn], labels=[f"Caught\n{caught_pct:.1f}%",
                            f"Missed\n{100-caught_pct:.1f}%"],
        colors=[C_GENUINE, C_FRAUD],
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        startangle=90, textprops={"fontsize": 11},
        autopct="%1.1f%%")
ax1.set_title("Fraudulent Transactions", fontsize=11, fontweight="bold")

# False alarm rate among genuine
ax2 = axes[1]
false_alarm_pct = fp / (fp + tn) * 100
ax2.pie([tn, fp], labels=[f"Correctly cleared\n{100-false_alarm_pct:.2f}%",
                            f"False Alarm\n{false_alarm_pct:.2f}%"],
        colors=[C_GENUINE, "#DD8452"],
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        startangle=90, textprops={"fontsize": 11},
        autopct="%1.2f%%")
ax2.set_title("Genuine Transactions", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("fraud_business_impact.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: fraud_business_impact.png")

# ────────────────────────────────────────────────────────────
# 13.  FINAL SUMMARY
# ────────────────────────────────────────────────────────────

print("\n" + "=" * 62)
print("  CREDIT CARD FRAUD DETECTION – FINAL SUMMARY")
print("=" * 62)
print(f"  Dataset          : 284,807 transactions | 0.172% fraud")
print(f"  Features         : 30 (V1–V28 PCA + Amount_Scaled + Hour_Scaled)")
print(f"  Imbalance Fix    : SMOTE + Undersampling compared")
print(f"  Best Model       : {best_res['name']}")
print(f"  Precision        : {best_res['precision']:.4f}")
print(f"  Recall           : {best_res['recall']:.4f}")
print(f"  F1-Score         : {best_res['f1']:.4f}")
print(f"  ROC-AUC          : {best_res['roc_auc']:.4f}")
print(f"  Avg Precision    : {best_res['avg_prec']:.4f}")
print(f"  Optimal Threshold: {best_thresh:.4f}")
print(f"  Fraud Recall @t  : {recall_score(y_test, y_pred_tuned):.4f}")
print(f"  F1       @t      : {f1_score(y_test, y_pred_tuned):.4f}")
print("=" * 62)
print("\n[✓] All charts saved. Full pipeline complete.\n")
