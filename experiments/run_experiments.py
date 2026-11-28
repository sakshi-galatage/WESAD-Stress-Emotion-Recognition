"""
Intelligent Sensor Fusion for Human Stress and Emotion Recognition
WESAD Final-Year Project — Phase 2: Experimental Evaluation Suite
Strict Participant-Independent Leave-One-Subject-Out (LOSO) Protocol
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ---------------------------------------------------------
# 1. PATH CONFIGURATION & DATA LOADING
# ---------------------------------------------------------
BASE_DIR = r"D:\WESAD"
DATA_PATH = os.path.join(BASE_DIR, "processed", "WESAD_all_features.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CONF_MAT_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")

for d in [RESULTS_DIR, CONF_MAT_DIR, FIGURES_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

print(f"Loading WESAD features from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

target_names = {1: "Baseline", 2: "Stress", 3: "Amusement"}
class_ids = [1, 2, 3]

metadata_cols = ["subject", "window_start", "label"]
feature_cols = [c for c in df.columns if c not in metadata_cols]

X = df[feature_cols].copy()
y = df["label"].copy()
groups = df["subject"].copy()

chest_cols = [c for c in feature_cols if c.startswith("chest_")]
wrist_cols = [c for c in feature_cols if c.startswith("wrist_")]

print(f"Total Windows: {len(df)}")
print(f"Chest Features: {len(chest_cols)}, Wrist Features: {len(wrist_cols)}, Total: {len(feature_cols)}")
print(f"Participants ({groups.nunique()}): {sorted(groups.unique())}")
print(f"Class Distribution: {y.map(target_names).value_counts().to_dict()}")

logo = LeaveOneGroupOut()
folds = list(logo.split(X, y, groups))
print(f"Initialized LOSO with {len(folds)} folds.")

# Helper to align predicted probabilities to [1, 2, 3]
def align_probs(model, test_X, classes=[1, 2, 3]):
    raw = model.predict_proba(test_X)
    aligned = np.zeros((len(test_X), len(classes)))
    for j, c in enumerate(model.classes_):
        aligned[:, classes.index(c)] = raw[:, j]
    return aligned

# ---------------------------------------------------------
# 2. DEFINITION OF ABLATION ARCHITECTURES & BALANCING
# ---------------------------------------------------------
# Models to evaluate:
# 1. Chest Only (RF-200, balanced)
# 2. Wrist Only (RF-200, balanced)
# 3. Early Fusion (RF-200, balanced)
# 4. Early Fusion (Balanced Subsample)
# 5. Early Fusion (Training-Only Random Oversampling)
# 6. Mid Fusion (PCA 95% Latent Fusion)
# 7. Late Fusion (Decision Averaging)
# 8. Fair Weighted Late Fusion (Training-Prior Calibrated)
# 9. Inner-CV Weighted Late Fusion (Nested-LOSO Weight Tuning)

def oversample_training_data(X_tr, y_tr, random_state=42):
    rng = np.random.RandomState(random_state)
    counts = y_tr.value_counts()
    max_count = counts.max()
    dfs_X, dfs_y = [], []
    for cls in counts.index:
        idx = y_tr[y_tr == cls].index
        sampled_idx = rng.choice(idx, size=max_count, replace=True)
        dfs_X.append(X_tr.loc[sampled_idx])
        dfs_y.append(y_tr.loc[sampled_idx])
    return pd.concat(dfs_X).reset_index(drop=True), pd.concat(dfs_y).reset_index(drop=True)

# ---------------------------------------------------------
# 3. LOSO EXPERIMENTAL EXECUTION LOOP
# ---------------------------------------------------------
experiments = [
    "Chest Only",
    "Wrist Only",
    "Early Fusion",
    "Early Fusion (Balanced Subsample)",
    "Early Fusion (Train-Oversampled)",
    "Mid Fusion (PCA 95%)",
    "Late Fusion",
    "Fair Weighted Late Fusion (Prior-Calibrated)",
    "Inner-CV Weighted Late Fusion"
]

all_fold_records = []
pooled_predictions = {exp: {"true": [], "pred": []} for exp in experiments}
feature_importances_dict = {"Early Fusion": []}

print("\n" + "="*70)
print("EXECUTING RIGOROUS PARTICIPANT-INDEPENDENT LOSO EXPERIMENTS")
print("="*70)

for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):
    sub_test = groups.iloc[test_idx].iloc[0]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    print(f"\nFold {fold_idx:02d}/15 [Test Subject: {sub_test}] (Train: {len(train_idx)}, Test: {len(test_idx)})")

    # 1. Chest Only
    m_chest = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    m_chest.fit(X_train[chest_cols], y_train)
    p_chest = m_chest.predict(X_test[chest_cols])

    # 2. Wrist Only
    m_wrist = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    m_wrist.fit(X_train[wrist_cols], y_train)
    p_wrist = m_wrist.predict(X_test[wrist_cols])

    # 3. Early Fusion (Standard balanced)
    m_early = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    m_early.fit(X_train, y_train)
    p_early = m_early.predict(X_test)
    feature_importances_dict["Early Fusion"].append(m_early.feature_importances_)

    # 4. Early Fusion (Balanced Subsample)
    m_early_sub = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    m_early_sub.fit(X_train, y_train)
    p_early_sub = m_early_sub.predict(X_test)

    # 5. Early Fusion (Training-Only Oversampling)
    X_tr_os, y_tr_os = oversample_training_data(X_train, y_train, random_state=42 + fold_idx)
    m_early_os = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    m_early_os.fit(X_tr_os, y_tr_os)
    p_early_os = m_early_os.predict(X_test)

    # 6. Mid Fusion (PCA 95% on training fold)
    pca_c = make_pipeline(StandardScaler(), PCA(n_components=0.95, svd_solver="full"))
    pca_w = make_pipeline(StandardScaler(), PCA(n_components=0.95, svd_solver="full"))
    
    c_tr = pca_c.fit_transform(X_train[chest_cols])
    c_te = pca_c.transform(X_test[chest_cols])
    w_tr = pca_w.fit_transform(X_train[wrist_cols])
    w_te = pca_w.transform(X_test[wrist_cols])

    mid_tr = np.hstack([c_tr, w_tr])
    mid_te = np.hstack([c_te, w_te])

    m_mid = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    m_mid.fit(mid_tr, y_train)
    p_mid = m_mid.predict(mid_te)

    # 7. Late Fusion (Decision Probability Averaging)
    probs_c = align_probs(m_chest, X_test[chest_cols])
    probs_w = align_probs(m_wrist, X_test[wrist_cols])
    probs_late = (probs_c + probs_w) / 2.0
    p_late = np.array(class_ids)[np.argmax(probs_late, axis=1)]

    # 8. Fair Weighted Late Fusion (Prior-Calibrated on Training Fold Only)
    # Compute inverse class frequencies on y_train
    counts_tr = y_train.value_counts()
    n_samples_tr = len(y_train)
    priors = np.array([counts_tr.get(c, 1) / n_samples_tr for c in class_ids])
    # Inverse prior weights normalized
    prior_weights = (1.0 / priors) / np.sum(1.0 / priors)
    probs_prior = probs_late * prior_weights
    probs_prior /= probs_prior.sum(axis=1, keepdims=True)
    p_weighted_prior = np.array(class_ids)[np.argmax(probs_prior, axis=1)]

    # 9. Inner-CV Weighted Late Fusion (Nested LOSO on the 14 training participants)
    # Evaluate candidate weights w on training participants
    candidate_weights = [1.0, 1.25, 1.5, 1.75, 2.0]
    inner_logo = LeaveOneGroupOut()
    inner_groups = groups.iloc[train_idx]
    
    inner_scores = {w: [] for w in candidate_weights}
    for in_tr_idx, in_val_idx in inner_logo.split(X_train, y_train, inner_groups):
        in_X_tr, in_X_val = X_train.iloc[in_tr_idx], X_train.iloc[in_val_idx]
        in_y_tr, in_y_val = y_train.iloc[in_tr_idx], y_train.iloc[in_val_idx]

        in_mc = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
        in_mw = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
        in_mc.fit(in_X_tr[chest_cols], in_y_tr)
        in_mw.fit(in_X_tr[wrist_cols], in_y_tr)

        in_pc = align_probs(in_mc, in_X_val[chest_cols])
        in_pw = align_probs(in_mw, in_X_val[wrist_cols])
        in_base = (in_pc + in_pw) / 2.0

        for w in candidate_weights:
            in_adj = in_base.copy()
            in_adj[:, class_ids.index(3)] *= w
            in_adj /= in_adj.sum(axis=1, keepdims=True)
            in_pred = np.array(class_ids)[np.argmax(in_adj, axis=1)]
            inner_scores[w].append(f1_score(in_y_val, in_pred, average="macro", zero_division=0))

    best_w = max(candidate_weights, key=lambda w: np.mean(inner_scores[w]))
    probs_inner = probs_late.copy()
    probs_inner[:, class_ids.index(3)] *= best_w
    probs_inner /= probs_inner.sum(axis=1, keepdims=True)
    p_inner_weighted = np.array(class_ids)[np.argmax(probs_inner, axis=1)]

    # Collect predictions for this fold
    fold_preds = {
        "Chest Only": p_chest,
        "Wrist Only": p_wrist,
        "Early Fusion": p_early,
        "Early Fusion (Balanced Subsample)": p_early_sub,
        "Early Fusion (Train-Oversampled)": p_early_os,
        "Mid Fusion (PCA 95%)": p_mid,
        "Late Fusion": p_late,
        "Fair Weighted Late Fusion (Prior-Calibrated)": p_weighted_prior,
        "Inner-CV Weighted Late Fusion": p_inner_weighted
    }

    for exp_name, preds in fold_preds.items():
        pooled_predictions[exp_name]["true"].extend(y_test.tolist())
        pooled_predictions[exp_name]["pred"].extend(preds.tolist())

        rep = classification_report(y_test, preds, labels=class_ids, output_dict=True, zero_division=0)
        
        all_fold_records.append({
            "Experiment": exp_name,
            "Fold": fold_idx,
            "Subject": sub_test,
            "Test_Windows": len(y_test),
            "Accuracy": accuracy_score(y_test, preds),
            "Macro_Precision": precision_score(y_test, preds, average="macro", zero_division=0),
            "Macro_Recall": recall_score(y_test, preds, average="macro", zero_division=0),
            "Macro_F1": f1_score(y_test, preds, average="macro", zero_division=0),
            "Baseline_F1": rep["1"]["f1-score"],
            "Stress_F1": rep["2"]["f1-score"],
            "Amusement_F1": rep["3"]["f1-score"],
            "Amusement_Recall": rep["3"]["recall"],
            "Inner_Best_Weight": best_w if exp_name == "Inner-CV Weighted Late Fusion" else None
        })

df_folds = pd.DataFrame(all_fold_records)
participant_csv_path = os.path.join(RESULTS_DIR, "participant_loso_performance.csv")
df_folds.to_csv(participant_csv_path, index=False)
print(f"\nParticipant-wise fold results saved to: {participant_csv_path}")

# ---------------------------------------------------------
# 4. AGGREGATE SUMMARY: PARTICIPANT-LEVEL & POOLED
# ---------------------------------------------------------
summary_records = []

for exp_name in experiments:
    exp_df = df_folds[df_folds["Experiment"] == exp_name]
    y_true_p = pooled_predictions[exp_name]["true"]
    y_pred_p = pooled_predictions[exp_name]["pred"]

    rep_p = classification_report(y_true_p, y_pred_p, labels=class_ids, output_dict=True, zero_division=0)

    summary_records.append({
        "Model / Architecture": exp_name,
        "Part_Mean_Acc": exp_df["Accuracy"].mean(),
        "Part_Std_Acc": exp_df["Accuracy"].std(),
        "Part_Mean_Macro_F1": exp_df["Macro_F1"].mean(),
        "Part_Std_Macro_F1": exp_df["Macro_F1"].std(),
        "Pooled_Acc": accuracy_score(y_true_p, y_pred_p),
        "Pooled_Macro_Precision": precision_score(y_true_p, y_pred_p, average="macro", zero_division=0),
        "Pooled_Macro_Recall": recall_score(y_true_p, y_pred_p, average="macro", zero_division=0),
        "Pooled_Macro_F1": f1_score(y_true_p, y_pred_p, average="macro", zero_division=0),
        "Amusement_Precision": rep_p["3"]["precision"],
        "Amusement_Recall": rep_p["3"]["recall"],
        "Amusement_F1": rep_p["3"]["f1-score"]
    })

df_summary = pd.DataFrame(summary_records).sort_values("Part_Mean_Macro_F1", ascending=False).reset_index(drop=True)
ablation_summary_path = os.path.join(RESULTS_DIR, "ablation_summary.csv")
df_summary.to_csv(ablation_summary_path, index=False)

print("\n" + "="*80)
print("FINAL STANDARDIZED ABLATION & PARTICIPANT-LEVEL LOSO RESULTS")
print("="*80)
print(df_summary.to_string(index=False))

# ---------------------------------------------------------
# 5. CLASS-WISE PERFORMANCE & CONFUSION MATRICES
# ---------------------------------------------------------
class_metrics = []
for exp_name in experiments:
    y_true_p = pooled_predictions[exp_name]["true"]
    y_pred_p = pooled_predictions[exp_name]["pred"]
    rep = classification_report(y_true_p, y_pred_p, labels=class_ids, output_dict=True, zero_division=0)

    for cid in class_ids:
        class_metrics.append({
            "Model": exp_name,
            "Class": target_names[cid],
            "Precision": rep[str(cid)]["precision"],
            "Recall": rep[str(cid)]["recall"],
            "F1_Score": rep[str(cid)]["f1-score"],
            "Support": rep[str(cid)]["support"]
        })

    # Save Confusion Matrix
    cm = confusion_matrix(y_true_p, y_pred_p, labels=class_ids)
    safe_name = exp_name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").replace("%", "")
    cm_csv_path = os.path.join(CONF_MAT_DIR, f"cm_{safe_name}.csv")
    pd.DataFrame(cm, index=[f"Actual_{target_names[c]}" for c in class_ids],
                    columns=[f"Pred_{target_names[c]}" for c in class_ids]).to_csv(cm_csv_path)

    # Plot and save CM figure
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[target_names[c] for c in class_ids])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix: {exp_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(CONF_MAT_DIR, f"cm_{safe_name}.png"), dpi=300)
    plt.close()

df_class_metrics = pd.DataFrame(class_metrics)
class_metrics_path = os.path.join(RESULTS_DIR, "class_wise_metrics.csv")
df_class_metrics.to_csv(class_metrics_path, index=False)
print(f"\nClass-wise metrics saved to: {class_metrics_path}")

# ---------------------------------------------------------
# 6. FEATURE IMPORTANCE & EXPLAINABILITY
# ---------------------------------------------------------
mean_importances = np.mean(feature_importances_dict["Early Fusion"], axis=0)
feat_imp_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": mean_importances,
    "Modality": ["Chest" if c.startswith("chest_") else "Wrist" for c in feature_cols],
    "Sensor": [c.split("_")[1] for c in feature_cols]
}).sort_values("Importance", ascending=False).reset_index(drop=True)

feat_imp_path = os.path.join(RESULTS_DIR, "feature_importance.csv")
feat_imp_df.to_csv(feat_imp_path, index=False)
print(f"Feature importances saved to: {feat_imp_path}")

# Sensor group aggregated importance
sensor_group_df = feat_imp_df.groupby("Sensor")["Importance"].agg(["sum", "mean", "count"]).reset_index()
sensor_group_df = sensor_group_df.rename(columns={"sum": "Total_Importance", "mean": "Mean_Importance"}).sort_values("Total_Importance", ascending=False)
sensor_group_path = os.path.join(RESULTS_DIR, "sensor_group_importance.csv")
sensor_group_df.to_csv(sensor_group_path, index=False)

modality_group_df = feat_imp_df.groupby("Modality")["Importance"].sum().reset_index()
modality_group_path = os.path.join(RESULTS_DIR, "modality_importance.csv")
modality_group_df.to_csv(modality_group_path, index=False)

print("\nSensor Modality Contribution:")
print(modality_group_df.to_string(index=False))

print("\nSensor Type Aggregated Contribution:")
print(sensor_group_df.to_string(index=False))

# Plot Top 15 Feature Importances
plt.figure(figsize=(10, 6))
top15 = feat_imp_df.head(15).iloc[::-1]
colors = ["#2b5c8f" if m == "Chest" else "#d95f02" for m in top15["Modality"]]
plt.barh(top15["Feature"], top15["Importance"], color=colors)
plt.xlabel("Mean Impurity Decrease (Gini Importance)")
plt.title("Top 15 Most Predictive Physiological Features Across 15 LOSO Folds")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "top15_feature_importance.png"), dpi=300)
plt.close()

# Plot Participant-Wise F1 Distribution Boxplot
plt.figure(figsize=(12, 6))
plot_models = ["Chest Only", "Wrist Only", "Early Fusion", "Mid Fusion (PCA 95%)", "Late Fusion", "Inner-CV Weighted Late Fusion"]
plot_data = [df_folds[df_folds["Experiment"] == m]["Macro_F1"].values for m in plot_models]
try:
    plt.boxplot(plot_data, tick_labels=plot_models)
except TypeError:
    plt.boxplot(plot_data, labels=plot_models)
plt.ylabel("Macro F1-Score Across 15 Subjects")
plt.title("Participant-Wise Generalization Stability Across Fusion Strategies")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "participant_stability_boxplot.png"), dpi=300)
plt.close()

# Plot Comparative Architecture Bar Chart (Mean +- Std)
plt.figure(figsize=(11, 5))
x_pos = np.arange(len(plot_models))
means = [df_summary[df_summary["Model / Architecture"] == m]["Part_Mean_Macro_F1"].values[0] for m in plot_models]
stds = [df_summary[df_summary["Model / Architecture"] == m]["Part_Std_Macro_F1"].values[0] for m in plot_models]
plt.bar(x_pos, means, yerr=stds, capsize=5, color="#1f77b4", alpha=0.85, edgecolor="black")
plt.xticks(x_pos, plot_models, rotation=20, ha="right")
plt.ylabel("Macro F1 (Mean ± Std)")
plt.title("Fair Sensor Ablation Study: Participant-Level Generalization Performance")
plt.ylim(0, 1.0)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "ablation_mean_std_comparison.png"), dpi=300)
plt.close()

# ---------------------------------------------------------
# 7. TRAIN AND SAVE FINAL PRODUCTION MODELS FOR INFERENCE
# ---------------------------------------------------------
print("\nTraining final production models on full dataset for inference and deployment...")
final_early_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
final_early_model.fit(X, y)
joblib.dump(final_early_model, os.path.join(MODELS_DIR, "early_fusion_rf.joblib"))

final_chest_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
final_chest_model.fit(X[chest_cols], y)
joblib.dump(final_chest_model, os.path.join(MODELS_DIR, "chest_rf.joblib"))

final_wrist_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
final_wrist_model.fit(X[wrist_cols], y)
joblib.dump(final_wrist_model, os.path.join(MODELS_DIR, "wrist_rf.joblib"))

# Save column metadata for inference verification
metadata_dict = {
    "feature_columns": feature_cols,
    "chest_columns": chest_cols,
    "wrist_columns": wrist_cols,
    "classes": class_ids,
    "target_names": target_names
}
with open(os.path.join(MODELS_DIR, "pipeline_metadata.json"), "w") as f:
    json.dump(metadata_dict, f, indent=4)

print("All production models and metadata successfully exported to:", MODELS_DIR)
print("\nPHASE 2 COMPLETED SUCCESSFULLY.")
