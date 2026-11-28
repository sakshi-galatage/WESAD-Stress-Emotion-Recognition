# FINAL PRESENTATION & DEMONSTRATION GUIDE
## Intelligent Sensor Fusion for Human Stress and Emotion Recognition
**6-Credit Academic Evaluation Presentation Guide & Viva Defense**

---

### PART 1: SLIDE-BY-SLIDE PRESENTATION OUTLINE (10–12 MINUTES)

#### Slide 1: Title & Candidate Information
- **Title**: Intelligent Sensor Fusion for Human Stress and Emotion Recognition
- **Domain**: Multimodal Affective Computing & Wearable Machine Learning
- **Dataset**: Public WESAD Benchmark (Bosch & Univ. of Siegen)
- **Candidate / Project Scope**: 6-Credit Capstone Project

#### Slide 2: The Problem & Clinical Motivation
- Chronic stress is an unmanaged epidemic causing cardiovascular disease and occupational burnout.
- *Why is wearable detection hard?*
  - **Motion artifacts**: Arm movements distort PPG and wrist skin resistance.
  - **Inter-subject variability**: Basal heart rate and sweat rates vary substantially across humans.
  - **Unimodal failure**: A smartwatch alone produces high false positives.

#### Slide 3: Research Objective & Sensor Modalities
- **Core Research Question**: Can multimodal sensor fusion outperform individual sensor placements?
- **Sensors Used**:
  - **Chest (RespiBAN Professional @ 700 Hz)**: ECG, EDA, EMG, Respiration, Skin Temp, 3-Axis ACC.
  - **Wrist (Empatica E4 @ 4–64 Hz)**: BVP, EDA, Skin Temp, 3-Axis ACC.
- **Affect States**: Neutral Baseline, Acute Stress (Trier Social Stress Test), Amusement (Comedy clips).

#### Slide 4: Methodological Integrity & Audit of Past Mistakes
- *Key Academic Distinction*: Avoided common literature pitfalls:
  - **Window Leakage**: 60s windows with 50% overlap were strictly kept within individual subject folds.
  - **Leakage in Scaling & PCA**: Preprocessors fitted strictly on training subjects in every fold.
  - **Remedy for Test Dredging**: Eliminated post-hoc weight tuning on test data; implemented nested 14-fold inner-CV to choose class weights blindly.

#### Slide 5: Sensor Fusion Topologies Tested
- **Early Fusion**: Direct concatenation of 56 chest and wrist features.
- **Mid Fusion (PCA)**: Separate 95% variance latent projections concatenated.
- **Late Fusion**: Modality-specialized models with probabilistic consensus averaging.
- **Inner-CV Weighted Late Fusion**: Nested training-only minority class threshold tuning.

#### Slide 6: Experimental Results & Ablation Study
- *Key Results Table*:
  - **Inner-CV Weighted Late Fusion**: $68.91\% \pm 13.63\%$ Macro F1, $76.86\% \pm 14.42\%$ Accuracy (Best validated model).
  - **Early Fusion**: $59.03\% \pm 14.87\%$ Macro F1, $75.32\%$ Accuracy.
  - **Chest Only**: $56.34\%$ Macro F1, $71.88\%$ Accuracy.
  - **Wrist Only**: $56.87\%$ Macro F1, $70.41\%$ Accuracy.
  - **Mid Fusion (PCA)**: $52.77\%$ Macro F1, $68.20\%$ Accuracy.
- **Key Takeaway**: Fusion reliably beats unimodal chest or wrist sensing.

#### Slide 7: Explainable AI & Physiological Insights
- **Modality Contribution**: Chest ($52.1\%$) vs Wrist ($47.9\%$).
- **Top Predictor**: Thoracic EDA mean and minimum (sympathetic sweat response).
- **Inertial Filtering**: Accelerometers account for ~40% of tree splits by acting as kinetic contextual gates (distinguishing exertion from psychological stress).

#### Slide 8: Interactive Web Application Architecture
- Built with Streamlit and Plotly.
- Real-time offline batch prediction, feature distribution explorer, and confusion matrix diagnostics.

#### Slide 9: Ethical Considerations & Regulatory Disclaimer
- Not a medical device; explicit research disclaimer.
- Discussion on workplace surveillance risks and consent-driven affective computing.

#### Slide 10: Conclusion & Future Scope
- Demonstrated that nested-calibrated late fusion provides the most robust subject-independent affect classification.
- Future work: Raw time-series deep learning (TCNs) and edge micro-controller quantization.

---

### PART 2: LIVE APPLICATION DEMONSTRATION SCRIPT (3–5 MINUTES)

#### Step 1: Launch the Application
Open PowerShell and execute:
```powershell
cd D:\WESAD
streamlit run app\app.py
```
*Examiner Talking Point*: "Our entire pipeline is encapsulated in this production Streamlit dashboard, which runs locally without external cloud dependencies."

#### Step 2: Showcase Page 2 (WESAD Dataset Explorer)
- Click on **Page 2: WESAD Dataset Explorer**.
- Show the 15-participant breakdown table and class distribution (557 Baseline, 302 Stress, 156 Amusement).
- *Talking Point*: "Notice the class imbalance: Amusement represents only 15.4% of the dataset. This acute minority distribution is what causes standard algorithms to fail."

#### Step 3: Showcase Page 4 (Model Performance & Ablations)
- Click on **Page 4: Model Performance**.
- Point to the **LOSO Macro F1 (Mean ± Std)** column.
- Highlight that **Inner-CV Weighted Late Fusion** achieves the highest generalization ($68.91\% \pm 13.63\%$) and successfully resolves Amusement recall ($52.56\%$) without test data leakage.
- Select the confusion matrices to show clean discrimination between Baseline and Stress.

#### Step 4: Showcase Page 5 (Explainable AI)
- Click on **Page 5: Explainable AI**.
- Show the horizontal bar chart of the Top 15 features.
- *Talking Point*: "Our Gini importance analysis reveals that thoracic skin conductance (chest EDA) dominates physiological stress detection, while wrist and chest accelerometers serve as kinetic filters."

#### Step 5: Demonstrate Page 6 (Live Prediction Workflow)
- Click on **Page 6: Live Prediction**.
- Switch to **Batch CSV Upload** and upload the pre-prepared sample file: `D:\WESAD\app\sample_test_features.csv`.
- Show the instant prediction table displaying predicted state and class probabilities. Click **Download Prediction Results** to demonstrate export capability.
- Switch to **Single Window Simulation**, select "Preset: Realistic Acute Stress Window", and demonstrate how moving the **Chest EDA** or **Respiration** sliders dynamically updates the predicted state and confidence gauge!

---

### PART 3: ANTICIPATED EXAMINER QUESTIONS & WINNING DEFENSES

**Q1: Why did you use Leave-One-Subject-Out (LOSO) cross-validation instead of standard 10-fold cross-validation?**
> *Answer*: "Standard 10-fold cross-validation randomly shuffles windows across folds. In physiological data, adjacent windows from the same subject share identical basal autonomic tone, resulting in severe identity leakage and artificially inflated accuracy. LOSO is the rigorous gold standard in affective computing because it evaluates how the model generalizes to completely unseen individuals."

**Q2: In early experiments, an amusement weight of 1.5 produced high Macro F1. Why didn't you keep that hardcoded weight?**
> *Answer*: "Because our Phase 1 audit revealed that the 1.5 weight was chosen after observing test results on all 15 subjects, which constitutes test-set data leakage. In an academic project, scientific correctness takes priority over inflated numbers. We replaced it with an Inner-CV Nested LOSO approach, where the optimal weight is selected strictly on the 14 training participants, preserving absolute test independence."

**Q3: Why did Mid-Fusion with PCA perform worse than Early Fusion?**
> *Answer*: "PCA selects principal axes solely based on maximum variance. In autonomic physiology, critical stress cues—such as brief micro-sweat spikes in EDA or subtle decreases in HRV—often have low raw variance compared to large postural accelerometer shifts. PCA discarded these low-variance yet highly discriminative features."

**Q4: Can this model be deployed directly into an Apple Watch or Fitbit today?**
> *Answer*: "Not directly as a medical diagnostic tool. In-the-wild stressors differ from laboratory TSST stressors, and consumer wristbands suffer from motion artifacts during walking or typing. Our feature importance showed that accelerometers must be integrated to filter kinetic noise, and clinical deployment requires formal medical device clearance."
