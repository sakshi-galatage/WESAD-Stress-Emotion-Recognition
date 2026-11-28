import os
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = r"D:\WESAD"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "processed", "WESAD_all_features.csv")

df_folds = pd.read_csv(os.path.join(RESULTS_DIR, "participant_loso_performance.csv"))
df_summary = pd.read_csv(os.path.join(RESULTS_DIR, "ablation_summary.csv"))

# 1. Plot Participant-Wise F1 Distribution Boxplot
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
box_path = os.path.join(FIGURES_DIR, "participant_stability_boxplot.png")
plt.savefig(box_path, dpi=300)
plt.close()
print("Saved boxplot:", box_path)

# 2. Plot Comparative Architecture Bar Chart (Mean +- Std)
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
bar_path = os.path.join(FIGURES_DIR, "ablation_mean_std_comparison.png")
plt.savefig(bar_path, dpi=300)
plt.close()
print("Saved ablation bar chart:", bar_path)

# 3. Train and export final production models
print("Training final production models on full dataset...")
df = pd.read_csv(DATA_PATH)
metadata_cols = ["subject", "window_start", "label"]
feature_cols = [c for c in df.columns if c not in metadata_cols]
chest_cols = [c for c in feature_cols if c.startswith("chest_")]
wrist_cols = [c for c in feature_cols if c.startswith("wrist_")]

X = df[feature_cols]
y = df["label"]

early_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
early_model.fit(X, y)
joblib.dump(early_model, os.path.join(MODELS_DIR, "early_fusion_rf.joblib"))

chest_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
chest_model.fit(X[chest_cols], y)
joblib.dump(chest_model, os.path.join(MODELS_DIR, "chest_rf.joblib"))

wrist_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
wrist_model.fit(X[wrist_cols], y)
joblib.dump(wrist_model, os.path.join(MODELS_DIR, "wrist_rf.joblib"))

metadata_dict = {
    "feature_columns": feature_cols,
    "chest_columns": chest_cols,
    "wrist_columns": wrist_cols,
    "classes": [1, 2, 3],
    "target_names": {"1": "Baseline", "2": "Stress", "3": "Amusement"}
}
with open(os.path.join(MODELS_DIR, "pipeline_metadata.json"), "w") as f:
    json.dump(metadata_dict, f, indent=4)

print("Export completed successfully!")
