# ============================================================
# IRIS FLOWER CLASSIFICATION
# CodSoft Machine Learning Internship - Task 3
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE DATA
# ─────────────────────────────────────────────

# Try loading from CSV first, fall back to sklearn dataset
try:
    df = pd.read_csv("IRIS.csv")
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    print("[✓] Loaded dataset from IRIS.csv")
except FileNotFoundError:
    iris_raw = load_iris(as_frame=True)
    df = iris_raw.frame.copy()
    df.columns = [c.lower().replace(" (cm)", "").replace(" ", "_") for c in df.columns]
    df.rename(columns={"target": "species"}, inplace=True)
    df["species"] = df["species"].map({0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"})
    print("[✓] Loaded dataset from sklearn (IRIS.csv not found)")

print("\n── Dataset Shape ──")
print(f"  Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

print("\n── First 5 Rows ──")
print(df.head())

print("\n── Class Distribution ──")
print(df["species"].value_counts())

print("\n── Descriptive Statistics ──")
print(df.describe().round(2))

print("\n── Missing Values ──")
print(df.isnull().sum())

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────

feature_cols = [c for c in df.columns if c != "species"]
species_list = df["species"].unique()

palette = {"Iris-setosa": "#4C72B0", "Iris-versicolor": "#DD8452", "Iris-virginica": "#55A868"}

# Feature distribution histograms
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Feature Distributions by Species", fontsize=15, fontweight="bold")

for ax, col in zip(axes.flatten(), feature_cols):
    for sp in species_list:
        subset = df[df["species"] == sp][col]
        ax.hist(subset, bins=14, alpha=0.65, label=sp, color=palette[sp], edgecolor="white")
    ax.set_title(col.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel("Measurement (cm)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("iris_feature_distributions.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: iris_feature_distributions.png")

# Pairwise scatter matrix
fig2, axes2 = plt.subplots(len(feature_cols), len(feature_cols), figsize=(13, 12))
fig2.suptitle("Pairwise Feature Scatter Matrix", fontsize=13, fontweight="bold", y=1.01)

for i, row_feat in enumerate(feature_cols):
    for j, col_feat in enumerate(feature_cols):
        ax = axes2[i][j]
        if i == j:
            for sp in species_list:
                vals = df[df["species"] == sp][row_feat]
                ax.hist(vals, bins=10, alpha=0.6, color=palette[sp])
        else:
            for sp in species_list:
                sub = df[df["species"] == sp]
                ax.scatter(sub[col_feat], sub[row_feat], alpha=0.55,
                           s=18, color=palette[sp], label=sp)
        if i == len(feature_cols) - 1:
            ax.set_xlabel(col_feat.replace("_", "\n"), fontsize=7)
        if j == 0:
            ax.set_ylabel(row_feat.replace("_", "\n"), fontsize=7)
        ax.tick_params(labelsize=6)

handles = [plt.Line2D([0], [0], marker='o', color='w',
           markerfacecolor=c, markersize=8, label=sp)
           for sp, c in palette.items()]
fig2.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.8)
plt.tight_layout()
plt.savefig("iris_scatter_matrix.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: iris_scatter_matrix.png")

# Correlation heatmap
plt.figure(figsize=(7, 5))
corr = df[feature_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, linewidths=0.5, square=True,
            annot_kws={"size": 11})
plt.title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("iris_correlation_heatmap.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: iris_correlation_heatmap.png")

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────

X = df[feature_cols].values
le = LabelEncoder()
y = le.fit_transform(df["species"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[✓] Train size: {len(X_train)}  |  Test size: {len(X_test)}")

# ─────────────────────────────────────────────
# 4. TRAIN MULTIPLE MODELS & COMPARE
# ─────────────────────────────────────────────

models = {
    "K-Nearest Neighbors"    : KNeighborsClassifier(n_neighbors=5),
    "Decision Tree"          : DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest"          : RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine" : SVC(kernel="rbf", C=1.0, random_state=42),
    "Logistic Regression"    : LogisticRegression(max_iter=200, random_state=42),
}

print("\n── Cross-Validation Results (5-fold, scaled data) ──")
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_sc, y_train, cv=5, scoring="accuracy")
    cv_results[name] = scores
    print(f"  {name:<28}  Mean: {scores.mean():.4f}  Std: {scores.std():.4f}")

# Bar chart for CV comparison
plt.figure(figsize=(9, 5))
means  = [cv_results[n].mean() for n in models]
stds   = [cv_results[n].std()  for n in models]
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
bars = plt.barh(list(models.keys()), means, xerr=stds,
                color=colors, edgecolor="white", height=0.55, capsize=4)
plt.xlabel("CV Accuracy", fontsize=11)
plt.title("Model Comparison – 5-Fold Cross-Validation", fontsize=13, fontweight="bold")
plt.xlim(0.85, 1.02)
for bar, val in zip(bars, means):
    plt.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
             f"{val:.4f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("iris_model_comparison.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: iris_model_comparison.png")

# ─────────────────────────────────────────────
# 5. BEST MODEL – RANDOM FOREST TUNING
# ─────────────────────────────────────────────

print("\n── Hyperparameter Tuning: Random Forest ──")

param_grid = {
    "n_estimators"      : [50, 100, 150],
    "max_depth"         : [None, 3, 5],
    "min_samples_split" : [2, 4],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring="accuracy", n_jobs=-1
)
grid_search.fit(X_train_sc, y_train)

best_params = grid_search.best_params_
print(f"  Best Params   : {best_params}")
print(f"  Best CV Score : {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_

# ─────────────────────────────────────────────
# 6. EVALUATE BEST MODEL ON TEST SET
# ─────────────────────────────────────────────

y_pred   = best_model.predict(X_test_sc)
test_acc = accuracy_score(y_test, y_pred)

print(f"\n── Test Set Evaluation (Tuned Random Forest) ──")
print(f"  Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
print("\n── Classification Report ──")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix – Tuned Random Forest\n"
             f"Test Accuracy: {test_acc*100:.2f}%",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("iris_confusion_matrix.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: iris_confusion_matrix.png")

# ─────────────────────────────────────────────
# 7. FEATURE IMPORTANCE
# ─────────────────────────────────────────────

importances = best_model.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

plt.figure(figsize=(7, 4))
plt.bar(range(len(feature_cols)),
        importances[sorted_idx],
        color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"],
        edgecolor="white")
plt.xticks(range(len(feature_cols)),
           [feature_cols[i].replace("_", " ").title() for i in sorted_idx],
           fontsize=10)
plt.ylabel("Importance Score", fontsize=11)
plt.title("Feature Importance – Random Forest", fontsize=13, fontweight="bold")
for i, v in enumerate(importances[sorted_idx]):
    plt.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("iris_feature_importance.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved: iris_feature_importance.png")

# ─────────────────────────────────────────────
# 8. PREDICT NEW SAMPLES
# ─────────────────────────────────────────────

new_samples = np.array([
    [5.1, 3.5, 1.4, 0.2],   # likely setosa
    [6.0, 2.7, 4.1, 1.0],   # likely versicolor
    [6.8, 3.0, 5.5, 2.1],   # likely virginica
])

new_scaled  = scaler.transform(new_samples)
predictions = best_model.predict(new_scaled)
proba       = best_model.predict_proba(new_scaled)

print("\n── Predictions on New Samples ──")
print(f"  {'Sepal L':<10}{'Sepal W':<10}{'Petal L':<10}{'Petal W':<10}{'Prediction':<22}{'Confidence'}")
print("  " + "-" * 72)
for sample, pred, prob in zip(new_samples, predictions, proba):
    label      = le.inverse_transform([pred])[0]
    confidence = prob.max() * 100
    vals       = "".join([f"{v:<10.1f}" for v in sample])
    print(f"  {vals}{label:<22}  {confidence:.1f}%")

# ─────────────────────────────────────────────
# 9. SUMMARY REPORT
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("  IRIS CLASSIFICATION – FINAL SUMMARY")
print("=" * 55)
print(f"  Dataset        : 150 samples, 3 species, 4 features")
print(f"  Best Model     : Tuned Random Forest")
print(f"  Best CV Acc    : {grid_search.best_score_:.4f}")
print(f"  Test Accuracy  : {test_acc:.4f}  ({test_acc*100:.2f}%)")
print(f"  Key Feature    : {feature_cols[sorted_idx[0]].replace('_', ' ').title()}")
print("=" * 55)
print("\n[✓] All charts saved. Pipeline complete.\n")
