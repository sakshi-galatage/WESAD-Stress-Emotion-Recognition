"""
Weighted Late Fusion Pipeline Module
Implements the validated Inner-CV Weighted Late Fusion architecture
for 3-class human stress and emotion recognition on WESAD.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

class WeightedLateFusionPipeline:
    """
    Multimodal Decision-Level Late Fusion with Inner-CV Calibrated Class Weighting.
    Combines chest-worn RespiBAN predictions and wrist-worn Empatica E4 predictions.
    """
    def __init__(self, chest_model, wrist_model, chest_cols, wrist_cols, amusement_weight=1.62):
        self.chest_model = chest_model
        self.wrist_model = wrist_model
        self.chest_cols = chest_cols
        self.wrist_cols = wrist_cols
        self.amusement_weight = amusement_weight
        self.classes_ = np.array([1, 2, 3])
        self.class_names = {1: "Baseline", 2: "Stress", 3: "Amusement"}

    def _align_probs(self, raw_probs, model_classes):
        aligned = np.zeros((len(raw_probs), len(self.classes_)))
        for j, cls in enumerate(model_classes):
            idx = np.where(self.classes_ == cls)[0][0]
            aligned[:, idx] = raw_probs[:, j]
        return aligned

    def predict_components(self, X):
        """
        Returns individual chest and wrist probabilities as well as fused probabilities.
        """
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        
        # 1. Unimodal probability predictions
        p_chest_raw = self.chest_model.predict_proba(X_df[self.chest_cols])
        p_wrist_raw = self.wrist_model.predict_proba(X_df[self.wrist_cols])

        # 2. Align probability dimensions to [1, 2, 3]
        p_chest = self._align_probs(p_chest_raw, self.chest_model.classes_)
        p_wrist = self._align_probs(p_wrist_raw, self.wrist_model.classes_)

        # 3. Consensus unweighted average
        p_avg = (p_chest + p_wrist) / 2.0

        # 4. Apply Inner-CV calibrated weight to Amusement (class 3, index 2)
        p_weighted = p_avg.copy()
        p_weighted[:, 2] *= self.amusement_weight
        # Re-normalize rows to sum to 1.0
        p_weighted /= p_weighted.sum(axis=1, keepdims=True)

        return {
            "chest_probs": p_chest,
            "wrist_probs": p_wrist,
            "unweighted_probs": p_avg,
            "fused_probs": p_weighted,
            "chest_preds": self.classes_[np.argmax(p_chest, axis=1)],
            "wrist_preds": self.classes_[np.argmax(p_wrist, axis=1)],
            "fused_preds": self.classes_[np.argmax(p_weighted, axis=1)]
        }

    def predict_proba(self, X):
        """Standard scikit-learn compatible predict_proba."""
        return self.predict_components(X)["fused_probs"]

    def predict(self, X):
        """Standard scikit-learn compatible predict."""
        return self.predict_components(X)["fused_preds"]


def load_validated_fusion_pipeline(models_dir=r"D:\WESAD\models"):
    """
    Factory loader to instantiate the complete trained Inner-CV Weighted Late Fusion pipeline.
    """
    meta_path = os.path.join(models_dir, "pipeline_metadata.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    chest_model = joblib.load(os.path.join(models_dir, "chest_rf.joblib"))
    wrist_model = joblib.load(os.path.join(models_dir, "wrist_rf.joblib"))

    # Optimal inner-CV calibrated weight (median=1.62 across the 15 outer LOSO folds)
    calibrated_weight = meta.get("best_inner_cv_amusement_weight", 1.62)

    pipeline = WeightedLateFusionPipeline(
        chest_model=chest_model,
        wrist_model=wrist_model,
        chest_cols=meta["chest_columns"],
        wrist_cols=meta["wrist_columns"],
        amusement_weight=calibrated_weight
    )
    return pipeline, meta
