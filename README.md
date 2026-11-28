<<<<<<< HEAD
# Intelligent Sensor Fusion for Human Stress and Emotion Recognition

**Degree / Course**: Final-Year Engineering Capstone Project (6-Credit Academic Evaluation)  
**Dataset**: Multimodal Physiological WESAD Benchmark (Bosch & University of Siegen)  
**Sensors**: Chest RespiBAN (700 Hz) + Wrist Empatica E4 (4–64 Hz)  
**Validation Standard**: 15-Subject Leave-One-Subject-Out (LOSO) Cross-Validation  

---

## 📌 Project Overview

This research project develops, implements, audits, and evaluates multimodal sensor fusion architectures for continuous human stress and emotion classification. Unimodal physiological sensing often fails in real-world deployment due to motion artifacts, basal metabolic variability, and subjective emotional expression. 

This repository provides an end-to-end, reproducible, research-grade pipeline implementing:
1. **Multimodal Signal Segmentation**: 60-second sliding windows with 30-second strides (50% overlap) across 15 participants ($S2$–$S17$).
2. **Feature Extraction**: 56 statistical descriptors across 10 physiological sensor channels (Chest: ACC, ECG, EMG, EDA, Temp, Resp; Wrist: ACC, BVP, EDA, TEMP).
3. **Rigorous Methodological Audit**: Elimination of data leakage in scaling, PCA, and class weighting.
4. **Comprehensive Sensor Ablation**: Unimodal vs Early Fusion vs Mid Latent Fusion vs Late Decision Fusion.
5. **Legitimate Class Imbalance Handling**: Training-only balanced subsampling and inner-CV nested optimization.
6. **Physiological Explainability**: Random Forest feature importance and modality contribution attribution.
7. **Interactive Research Dashboard**: Complete Streamlit application with live inference and clinical disclaimers.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Data Acquisition
        RAW_C["Chest Signals (RespiBAN @ 700 Hz)\n[ACC, ECG, EMG, EDA, Temp, Resp]"]
        RAW_W["Wrist Signals (Empatica E4 @ 4-64 Hz)\n[ACC, BVP, EDA, TEMP]"]
    end

    subgraph Preprocessing & Feature Extraction
        WIN["60s Windows with 30s Overlap\n[Strict Subject Partitioning]"]
        FEAT["56 Statistical Descriptors\n(Mean, Std, Min, Max)"]
        RAW_C --> WIN
        RAW_W --> WIN
        WIN --> FEAT
    end

    subgraph Sensor Fusion Strategies
        direction TB
        EF["Early Fusion\n(56 Concatenated Features)"]
        MF["Mid Fusion\n(Independent 95% PCA Latent Vectors)"]
        LF["Late Fusion\n(Probabilistic Decision Averaging)"]
        WLF["Inner-CV Weighted Late Fusion\n(Nested-LOSO Tuned Decision Thresholds)"]
        
        FEAT --> EF
        FEAT --> MF
        FEAT --> LF
        FEAT --> WLF
    end

    subgraph Rigorous Validation
        LOSO["15-Fold Leave-One-Subject-Out (LOSO)\n(14 Subjects Train, 1 Subject Held-Out Test)"]
        EF --> LOSO
        MF --> LOSO
        LF --> LOSO
        WLF --> LOSO
    end

    subgraph Outputs & Deployment
        RES["Metrics: Accuracy, Macro F1 (Mean ± Std & Pooled)\nConfusion Matrices & Feature Importance"]
        APP["Streamlit Interactive Clinical Research Dashboard"]
        LOSO --> RES
        LOSO --> APP
    end
```

---

## 🔬 Experimental Results Summary

Evaluated on all 15 WESAD subjects ($S2$–$S17$, 1,015 total windows) under strict participant-independent cross-validation:

| Model / Architecture | Participant Mean Macro F1 | Participant Mean Accuracy | Pooled Macro F1 | Pooled Accuracy | Amusement F1 | Key Advantage / Research Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Inner-CV Weighted Late Fusion** | **$68.91\% \pm 13.63\%$** | **$76.86\% \pm 14.42\%$** | **$70.92\%$** | **$76.85\%$** | **$49.25\%$** | **Best balanced performer**: Legitimate nested-LOSO tuning without test leakage. |
| **Late Fusion (Decision Averaging)** | $62.18\% \pm 14.50\%$ | $77.21\% \pm 13.43\%$ | $64.19\%$ | $77.24\%$ | $26.61\%$ | High precision, but suffers from low minority recall ($18.6\%$). |
| **Early Fusion (Train-Oversampled)** | $59.20\% \pm 14.98\%$ | $76.78\% \pm 11.02\%$ | $63.68\%$ | $76.85\%$ | $28.18\%$ | Reduces inter-subject variance ($\sigma = 11.02\%$). |
| **Early Fusion (Standard Balanced)** | $59.03\% \pm 14.87\%$ | $75.32\% \pm 13.98\%$ | $63.62\%$ | $75.37\%$ | $32.00\%$ | High overall pooled accuracy; effective multimodal feature baseline. |
| **Early Fusion (Balanced Subsample)** | $58.23\% \pm 17.61\%$ | $76.78\% \pm 12.06\%$ | $62.22\%$ | $76.85\%$ | $23.76\%$ | Enforces equal class bootstrapping per decision tree. |
| **Wrist Only** | $56.87\% \pm 18.18\%$ | $70.41\% \pm 16.72\%$ | $59.56\%$ | $70.34\%$ | $30.57\%$ | Convenient form-factor, but lower signal-to-noise ratio. |
| **Chest Only** | $56.34\% \pm 16.12\%$ | $71.88\% \pm 12.60\%$ | $60.94\%$ | $71.92\%$ | $26.72\%$ | Stable autonomic grounding via ECG, thoracic respiration, and EMG. |
| **Mid Fusion (PCA 95% Variance)** | $52.77\% \pm 21.31\%$ | $68.20\% \pm 15.34\%$ | $59.98\%$ | $68.28\%$ | $38.97\%$ | Dimensionality reduction discards subtle autonomic transient bursts. |

---

## 🚀 Installation & Execution

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Git (optional)

### 2. Environment Setup
```powershell
# Navigate to the repository
cd D:\WESAD

# Install required dependencies
pip install -r requirements.txt
```

### 3. Run Experimental Suite (Phase 2)
To re-run the full 15-fold LOSO cross-validation, feature importance extraction, and model training:
```powershell
python experiments\run_experiments.py
```
Outputs and figures will be saved in `results/` and `models/`.

### 4. Launch the Interactive Streamlit Dashboard (Phase 3)
```powershell
streamlit run app\app.py
```
Access the dashboard at `http://localhost:8501`.

---

## 📁 Repository Structure

```
D:\WESAD\
│
├── app\
│   └── app.py                             # Interactive Streamlit Web Dashboard
│
├── experiments\
│   ├── run_experiments.py                 # Full 15-fold LOSO experimental runner
│   └── export_models_and_plots.py         # Model training & plot generation script
│
├── models\
│   ├── early_fusion_rf.joblib             # Production trained Early Fusion Model
│   ├── chest_rf.joblib                    # Production trained Chest-Only Model
│   ├── wrist_rf.joblib                    # Production trained Wrist-Only Model
│   └── pipeline_metadata.json             # Feature schema and class mappings
│
├── processed\
│   └── WESAD_all_features.csv             # Combined 15-subject feature dataset
│
├── report\
│   ├── project_report_material.md         # Comprehensive academic thesis material
│   └── presentation_slides_and_demo.md    # Viva presentation slides & demo guide
│
├── results\
│   ├── ablation_summary.csv               # Standardized ablation metrics table
│   ├── participant_loso_performance.csv   # Per-subject LOSO performance records
│   ├── class_wise_metrics.csv             # Per-class precision, recall, and F1
│   ├── feature_importance.csv             # Gini importance scores for all 56 features
│   ├── sensor_group_importance.csv        # Aggregated importance by sensor type
│   ├── modality_importance.csv            # Chest vs Wrist aggregate split
│   ├── confusion_matrices\                # Confusion matrix CSVs and PNGs (all models)
│   └── figures\                           # Publication-ready charts and boxplots
│
├── requirements.txt                       # Project Python dependencies
└── README.md                              # Main documentation and execution guide
```

---

## ⚖️ Academic Integrity & Limitations

- **No Artificial Score Inflation**: All results reported herein represent genuine, unmanipulated experimental outputs generated by reproducible code.
- **Experimental Research Model**: This project is developed solely for final-year academic assessment. It is **not a certified medical diagnostic device**.
=======
# WESAD-Stress-Emotion-Recognition
A machine-learning sensor-fusion system that uses chest and wrist wearable data from the WESAD dataset to classify Baseline, Stress and Amusement. It compares ML models and fusion techniques using LOSO evaluation and features an interactive Streamlit dashboard for visualization, model comparison, explainability and prediction.
>>>>>>> 7a6637d9478de16639bcbd525a60c74c43805c25
