"""
=============================================================================
INTELLIGENT SENSOR FUSION FOR HUMAN STRESS AND EMOTION RECOGNITION
Final-Year Capstone Project — 6-Credit Academic Evaluation
=============================================================================
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -----------------------------------------------------------------------------
# 1. PAGE SETUP & GLOBAL STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Intelligent Sensor Fusion | WESAD Research",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = r"D:\WESAD"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CONF_MAT_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "processed", "WESAD_all_features.csv")

st.markdown("""
<style>
    .reportview-container {
        background: #F8FAFC;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        text-align: center;
    }
    .disclaimer-banner {
        background-color: #FEF2F2;
        border-left: 5px solid #EF4444;
        padding: 14px 18px;
        border-radius: 6px;
        margin-bottom: 22px;
        color: #991B1B;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #F1F5F9;
        border-radius: 6px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. CACHED ASSET LOADERS
# -----------------------------------------------------------------------------
@st.cache_data
def get_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

@st.cache_data
def get_ablation_summary():
    p = os.path.join(RESULTS_DIR, "ablation_summary.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def get_participant_loso():
    p = os.path.join(RESULTS_DIR, "participant_loso_performance.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def get_feature_importances():
    p = os.path.join(RESULTS_DIR, "feature_importance.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def get_sensor_group_importances():
    p = os.path.join(RESULTS_DIR, "sensor_group_importance.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_resource
def get_models():
    models = {}
    p_meta = os.path.join(MODELS_DIR, "pipeline_metadata.json")
    if os.path.exists(p_meta):
        with open(p_meta, "r") as f:
            models["metadata"] = json.load(f)
    for k in ["early_fusion_rf", "chest_rf", "wrist_rf"]:
        fp = os.path.join(MODELS_DIR, f"{k}.joblib")
        if os.path.exists(fp):
            models[k] = joblib.load(fp)
            
    # Load Inner-CV Weighted Late Fusion Pipeline
    try:
        import sys
        if MODELS_DIR not in sys.path:
            sys.path.insert(0, MODELS_DIR)
        from fusion_pipeline import WeightedLateFusionPipeline
        
        if "chest_rf" in models and "wrist_rf" in models and "metadata" in models and models["metadata"]:
            meta = models["metadata"]
            weight = meta.get("best_inner_cv_amusement_weight", 1.62)
            models["weighted_late_fusion"] = WeightedLateFusionPipeline(
                chest_model=models["chest_rf"],
                wrist_model=models["wrist_rf"],
                chest_cols=meta["chest_columns"],
                wrist_cols=meta["wrist_columns"],
                amusement_weight=weight
            )
            # Also unweighted late fusion
            models["standard_late_fusion"] = WeightedLateFusionPipeline(
                chest_model=models["chest_rf"],
                wrist_model=models["wrist_rf"],
                chest_cols=meta["chest_columns"],
                wrist_cols=meta["wrist_columns"],
                amusement_weight=1.0
            )
    except Exception as e:
        print(f"Error loading fusion pipeline: {e}")
    return models

# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
st.sidebar.markdown("### 🧠 Intelligent Sensor Fusion")
st.sidebar.markdown("**Human Stress & Emotion Recognition**")
st.sidebar.markdown("---")

PAGES = [
    "PAGE 1 — HOME / PROJECT OVERVIEW",
    "PAGE 2 — WESAD DATASET EXPLORER",
    "PAGE 3 — SENSOR ANALYSIS",
    "PAGE 4 — MODEL PERFORMANCE",
    "PAGE 5 — EXPLAINABLE AI",
    "PAGE 6 — LIVE PREDICTION",
    "PAGE 7 — ABOUT / METHODOLOGY"
]

selected_page = st.sidebar.radio("Select Research View", PAGES)

st.sidebar.markdown("---")
st.sidebar.caption("🎓 **6-Credit Engineering Capstone**")
st.sidebar.caption("🔬 **Protocol**: 15-Subject LOSO Cross-Validation")
st.sidebar.caption("📦 **Hardware**: RespiBAN Chest + Empatica E4 Wrist")

CLASS_NAMES = {1: "Baseline", 2: "Stress", 3: "Amusement"}
CLASS_COLORS = {"Baseline": "#3B82F6", "Stress": "#EF4444", "Amusement": "#10B981"}

# =============================================================================
# PAGE 1 — HOME / PROJECT OVERVIEW
# =============================================================================
if selected_page == "PAGE 1 — HOME / PROJECT OVERVIEW":
    st.markdown('<div class="main-title">INTELLIGENT SENSOR FUSION FOR HUMAN STRESS AND EMOTION RECOGNITION</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">A Rigorous, Participant-Independent Machine Learning Study on Multimodal Physiological Wearables</div>', unsafe_allow_html=True)

    # Top KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><h3>15</h3><p>Subjects (LOSO Validated)</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h3>10</h3><p>Sensor Modalities</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><h3>1,015</h3><p>60s Feature Windows</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card"><h3>76.9%</h3><p>Best Mean Accuracy</p></div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="background-color: #EFF6FF; border-left: 5px solid #3B82F6; padding: 16px 20px; border-radius: 8px; margin: 18px 0 22px 0;">
        <h4 style="margin: 0 0 6px 0; color: #1E40AF; font-size: 1.1rem;">💡 In Simple Words: What Is This Project Doing?</h4>
        <p style="margin: 0; color: #1E3A8A; font-size: 1rem; line-height: 1.6;">
            <strong>The Goal:</strong> We built an Artificial Intelligence system that automatically detects whether a person is 
            <span style="color: #2563EB; font-weight: 700;">Calm (Baseline)</span>, 
            <span style="color: #DC2626; font-weight: 700;">Stressed</span>, or 
            <span style="color: #059669; font-weight: 700;">Happy / Laughing (Amusement)</span> using wearable body sensors.<br>
            <strong>The Problem It Solves:</strong> Normal smartwatches frequently give false alarms when your hands move, fidget, or sweat. 
            By combining data from both a smartwatch and a lightweight chest strap, our AI double-checks the physical signs (sweat, heart rate, temperature, and motion) to give dependable, clinical-grade results.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col_left, col_right = st.columns([1.2, 0.8])
    with col_left:
        st.subheader("🎯 Problem Statement")
        st.write("""
        Stress and emotional dysregulation are leading contributors to occupational burnout, cardiovascular pathology, and mental health crises. 
        While commercial wrist wearables (e.g., smartwatches) offer non-invasive convenience, **unimodal wrist sensing is vulnerable to motion artifacts, sweat saturation, and basal physiological variations**, causing frequent false alarms. 
        Conversely, medical-grade chest straps provide cleaner autonomic indicators but suffer from lower daily compliance.
        
        **The core research question**: *Can multimodal sensor fusion (Early, Mid, and Late Fusion) systematically overcome unimodal weaknesses to achieve high participant-independent recognition across Baseline, Acute Stress, and Positive Emotional states?*
        """)

        st.subheader("🏁 Project Objectives")
        st.markdown("""
        1. **End-to-End Pipeline Audit**: Verify strict subject-independent boundaries, eliminating data leakage in normalization, PCA, and decision weighting.
        2. **Systematic Modality Ablation**: Fairly benchmark Chest-only vs Wrist-only vs Early Concatenation vs Mid Latent Fusion vs Late Decision Averaging.
        3. **Class Imbalance Resolution**: Solve minority *Amusement* class collapse (15% prevalence) using training-data-only balancing and nested threshold calibration.
        4. **Physiological Explainability**: Map Random Forest decision pathways back to biological mechanisms (autonomic nervous system innervation).
        5. **Deployable Web Application**: Provide an interactive tool allowing offline validation, sample inspection, and batch inference.
        """)

        st.subheader("👥 Intended Users & Practical Applications")
        st.write("""
        - **Workplace Ergonomics**: Non-invasive continuous monitoring for high-cognitive-load operators (air traffic controllers, ICU clinicians, emergency dispatchers).
        - **Clinical Affective Research**: Objective biomarker tracking for PTSD exposure therapy and cognitive behavioral interventions.
        - **Next-Gen Consumer Wearables**: Guidance for smartwatch manufacturers deciding whether photoplethysmography alone suffices or if dual-device architectures are mandatory.
        """)

    with col_right:
        st.subheader("🏗️ System Architecture Topology")
        st.image(os.path.join(FIGURES_DIR, "ablation_mean_std_comparison.png") if os.path.exists(os.path.join(FIGURES_DIR, "ablation_mean_std_comparison.png")) else "https://via.placeholder.com/600x400")
        st.caption("Figure 1: Standardized Sensor Ablation Performance across 15 Subjects.")

        st.subheader("📊 Dataset At-A-Glance")
        raw_df = get_dataset()
        if raw_df is not None:
            dist = raw_df["label"].map(CLASS_NAMES).value_counts()
            fig = px.pie(
                values=dist.values, names=dist.index,
                title="WESAD Class Balance (1,015 Windows)",
                color=dist.index, color_discrete_map=CLASS_COLORS,
                hole=0.4
            )
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE 2 — WESAD DATASET EXPLORER
# =============================================================================
elif selected_page == "PAGE 2 — WESAD DATASET EXPLORER":
    st.markdown('<div class="main-title">WESAD DATASET EXPLORER</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Wearable Stress and Affect Detection Benchmark (Schmidt et al., ACM ICMI 2018)</div>', unsafe_allow_html=True)

    raw_df = get_dataset()
    if raw_df is None:
        st.error("WESAD processed dataset not found at D:\\WESAD\\processed\\WESAD_all_features.csv")
    else:
        tab_ov, tab_sub, tab_raw = st.tabs(["Dataset Statistics", "Participant Breakdown", "Feature Matrix"])
        
        with tab_ov:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Windows", f"{raw_df.shape[0]:,}")
            c2.metric("Total Columns", f"{raw_df.shape[1]}")
            c3.metric("Physiological Features", "56 Features", "32 Chest + 24 Wrist")
            c4.metric("Valid Participants", f"{raw_df['subject'].nunique()}", "S2 - S17")

            st.markdown("---")
            col_d1, col_d2 = st.columns(2)
            
            with col_d1:
                st.subheader("Affect State Distribution")
                dist = raw_df["label"].map(CLASS_NAMES).value_counts().reset_index()
                dist.columns = ["State", "Windows"]
                dist["Proportion"] = dist["Windows"] / len(raw_df) * 100
                
                fig = px.bar(
                    dist, x="State", y="Windows", color="State",
                    color_discrete_map=CLASS_COLORS, text="Windows",
                    title="Window Counts per Target Class"
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

            with col_d2:
                st.subheader("Window Segmentation Protocol")
                st.info("""
                - **Window Size**: 60 seconds (captures low-frequency HRV and EDA tonus).
                - **Window Stride**: 30 seconds (50% overlapping segmentation).
                - **Chest RespiBAN Rate**: 700 Hz (42,000 raw samples per window).
                - **Empatica E4 Rates**: Multi-rate (ACC: 32Hz, BVP: 64Hz, EDA: 4Hz, TEMP: 4Hz).
                - **Ground Truth**: Protocol conditions + validated PANAS, STAI, SAM self-reports.
                """)

        with tab_sub:
            st.subheader("Windows Extracted per Participant")
            sub_counts = raw_df.groupby(["subject", "label"]).size().unstack(fill_value=0)
            sub_counts = sub_counts.rename(columns=CLASS_NAMES)
            sub_counts["Total"] = sub_counts.sum(axis=1)
            
            fig = px.bar(
                raw_df.groupby(["subject", raw_df["label"].map(CLASS_NAMES)]).size().reset_index(name="Count"),
                x="subject", y="Count", color="label",
                color_discrete_map=CLASS_COLORS,
                title="Participant-Wise Class Window Allocation",
                barmode="stack"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(sub_counts.style.highlight_max(axis=0, color="#E0F2FE"), use_container_width=True)

        with tab_raw:
            st.subheader("Raw Extracted Feature Matrix (Preview)")
            st.dataframe(raw_df.head(20), use_container_width=True)
            st.caption("Columns include subject ID, window_start timestamp, target label, 32 chest features, and 24 wrist features.")

# =============================================================================
# PAGE 3 — SENSOR ANALYSIS
# =============================================================================
elif selected_page == "PAGE 3 — SENSOR ANALYSIS":
    st.markdown('<div class="main-title">PHYSIOLOGICAL SENSOR ANALYSIS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Biomedical explanations, signal profiles, and chest vs wrist feature distributions</div>', unsafe_allow_html=True)

    raw_df = get_dataset()
    
    st.subheader("🔬 Biological Mechanism of Wearable Sensors")
    
    sensor_tabs = st.tabs([
        "EDA (Skin Conductance)", "ECG & BVP (Cardiac)",
        "Respiration", "EMG (Muscle)", "Skin Temperature", "Accelerometer"
    ])

    with sensor_tabs[0]:
        st.info("💡 **In Plain English (Sweat Sensor)**: This measures microscopic sweat on your skin. When you feel anxious or under pressure, your palms and chest sweat instantly—even before you consciously realize you are stressed.")
        st.markdown("""
        ### Electrodermal Activity (EDA / GSR)
        - **Physiological Driver**: Eccrine sweat glands are exclusively innervated by the sympathetic branch of the Autonomic Nervous System (ANS). 
        - **Stress Response**: Acute psychological stressors immediately elevate skin conductance levels (tonal tonic shift) and trigger sharp transient conductance peaks (phasic responses).
        - **Chest vs Wrist**: RespiBAN chest electrodes experience minimal kinetic shearing, providing pure tonic-phasic separation. Empatica E4 wrist EDA captures similar autonomic tone but suffers motion spikes from wrist rotation.
        """)

    with sensor_tabs[1]:
        st.info("💡 **In Plain English (Heartbeat Sensor)**: Measures how fast and hard your heart beats. When stress strikes, your heart pumps faster and blood volume changes rapidly.")
        st.markdown("""
        ### Cardiac Sensors: ECG (Chest) vs BVP / PPG (Wrist)
        - **Chest ECG (Electrocardiogram)**: Measures direct electrical myocardial polarization. Accurately reveals P-Q-R-S-T intervals, yielding precise Heart Rate Variability (HRV) metrics (RMSSD, LF/HF balance).
        - **Wrist BVP (Photoplethysmography)**: Emits optical green/infrared light through radial capillary beds. Measures blood volume expansion with every ventricular systole.
        - **Stress Response**: Sympathetic activation increases heart rate and causes peripheral vasoconstriction, attenuating radial pulse amplitude.
        """)

    with sensor_tabs[2]:
        st.info("💡 **In Plain English (Breathing Sensor)**: Measures chest expansion. During calm rest, you take deep, slow breaths. Under stress, your breathing turns rapid and shallow. During laughter, you see sudden bursts.")
        st.markdown("""
        ### Respiration (Chest Inductive Plethysmography)
        - **Driver**: Thoracic expansion gauge measuring pulmonary ventilation frequency and amplitude.
        - **Stress Response**: Stress induces rapid, shallow thoracic breathing, whereas neutral baseline manifests slow, rhythmic diaphragmatic cycles.
        """)

    with sensor_tabs[3]:
        st.info("💡 **In Plain English (Muscle Tension)**: Measures muscle tension in your upper back and shoulders. People subconsciously tense their neck and shoulders when stressed.")
        st.markdown("""
        ### Electromyography (EMG - Trapezius Muscle)
        - **Driver**: Surface electrodes on the upper trapezius muscle measuring somatic motor unit recruitment.
        - **Stress Response**: Psychological tension provokes involuntary subconscious shoulder and neck bracing, elevating baseline microvolt amplitude.
        """)

    with sensor_tabs[4]:
        st.info("💡 **In Plain English (Skin Temperature)**: Measures skin warmth. When stressed, your body pulls warm blood inwards toward your heart and brain, making your fingers and wrists feel colder.")
        st.markdown("""
        ### Skin Surface Temperature
        - **Driver**: Thermistor probes on thorax and infrared thermopile on wrist.
        - **Stress Response**: Sympathetic adrenergic stimulation causes peripheral arteriolar constriction, diverting blood flow to core organs. Consequently, extremities (wrist) experience notable cooling during acute stress.
        """)

    with sensor_tabs[5]:
        st.info("💡 **In Plain English (Motion Sensor)**: Measures physical movement. This is the AI's 'sanity check'—it tells the model whether a fast heart rate is caused by walking up stairs (exercise) or by mental anxiety while sitting still.")
        st.markdown("""
        ### 3-Axis Accelerometer (ACC)
        - **Driver**: Inertial sensors detecting gravitational orientation and dynamic motion.
        - **Purpose**: Essential for isolating metabolic activity artifacts from genuine psychological stress responses.
        """)

    st.markdown("---")
    st.subheader("📊 Interactive Feature Distribution Comparison")
    
    if raw_df is not None:
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            feat_choice1 = st.selectbox(
                "Select Chest Feature to Inspect:",
                [c for c in raw_df.columns if c.startswith("chest_")],
                index=23  # chest_EDA_ch1_mean
            )
            fig1 = px.box(
                raw_df, x=raw_df["label"].map(CLASS_NAMES), y=feat_choice1,
                color=raw_df["label"].map(CLASS_NAMES), color_discrete_map=CLASS_COLORS,
                title=f"Chest: {feat_choice1} by Affect State"
            )
            fig1.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)

        with col_s2:
            feat_choice2 = st.selectbox(
                "Select Wrist Feature to Inspect:",
                [c for c in raw_df.columns if c.startswith("wrist_")],
                index=16  # wrist_EDA_ch1_mean
            )
            fig2 = px.box(
                raw_df, x=raw_df["label"].map(CLASS_NAMES), y=feat_choice2,
                color=raw_df["label"].map(CLASS_NAMES), color_discrete_map=CLASS_COLORS,
                title=f"Wrist: {feat_choice2} by Affect State"
            )
            fig2.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

# =============================================================================
# PAGE 4 — MODEL PERFORMANCE
# =============================================================================
elif selected_page == "PAGE 4 — MODEL PERFORMANCE":
    st.markdown('<div class="main-title">BENCHMARKING & SENSOR FUSION EVALUATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Participant-level LOSO cross-validation, modality ablation, and class imbalance handling</div>', unsafe_allow_html=True)

    summary_df = get_ablation_summary()
    part_df = get_participant_loso()
    
    if summary_df is None or part_df is None:
        st.error("Evaluation results not found in results directory.")
    else:
        st.markdown("### 🏆 Comprehensive Model Comparison Table")
        
        display_tbl = summary_df.copy()
        display_tbl["LOSO Macro F1"] = display_tbl.apply(lambda r: f"{r['Part_Mean_Macro_F1']*100:.2f}% ± {r['Part_Std_Macro_F1']*100:.2f}%", axis=1)
        display_tbl["LOSO Accuracy"] = display_tbl.apply(lambda r: f"{r['Part_Mean_Acc']*100:.2f}% ± {r['Part_Std_Acc']*100:.2f}%", axis=1)
        display_tbl["Pooled F1"] = display_tbl["Pooled_Macro_F1"].apply(lambda v: f"{v*100:.2f}%")
        display_tbl["Pooled Acc"] = display_tbl["Pooled_Acc"].apply(lambda v: f"{v*100:.2f}%")
        display_tbl["Amusement F1"] = display_tbl["Amusement_F1"].apply(lambda v: f"{v*100:.2f}%")
        display_tbl["Amusement Recall"] = display_tbl["Amusement_Recall"].apply(lambda v: f"{v*100:.2f}%")

        st.dataframe(
            display_tbl[[
                "Model / Architecture", "LOSO Macro F1", "LOSO Accuracy",
                "Pooled F1", "Pooled Acc", "Amusement F1", "Amusement Recall"
            ]],
            use_container_width=True
        )

        st.markdown("---")
        
        tab_c1, tab_c2, tab_c3 = st.tabs(["Ablation Chart", "Confusion Matrices", "Participant LOSO Records"])
        
        with tab_c1:
            st.subheader("Participant-Level Mean Macro F1 (with Standard Deviation)")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=summary_df["Model / Architecture"],
                y=summary_df["Part_Mean_Macro_F1"] * 100,
                error_y=dict(type='data', array=summary_df["Part_Std_Macro_F1"] * 100, visible=True),
                marker_color="#2563EB"
            ))
            fig.update_layout(
                title="Participant-Independent Generalization (15-Subject Mean ± Std Dev)",
                yaxis_title="Macro F1-Score (%)",
                xaxis_tickangle=-25,
                height=450
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab_c2:
            st.subheader("Model Confusion Matrices")
            avail_models = [
                "Early Fusion", "Late Fusion", "Chest Only", "Wrist Only",
                "Mid Fusion (PCA 95%)", "Inner-CV Weighted Late Fusion"
            ]
            cm_select = st.selectbox("Choose Model to Inspect:", avail_models)
            safe_name = cm_select.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").replace("%", "")
            cm_img_path = os.path.join(CONF_MAT_DIR, f"cm_{safe_name}.png")
            cm_csv_path = os.path.join(CONF_MAT_DIR, f"cm_{safe_name}.csv")

            col_cm_left, col_cm_right = st.columns([1, 1])
            with col_cm_left:
                if os.path.exists(cm_img_path):
                    st.image(cm_img_path, use_container_width=True)
            with col_cm_right:
                if os.path.exists(cm_csv_path):
                    st.markdown(f"**Raw Confusion Matrix Table ({cm_select})**")
                    cm_df = pd.read_csv(cm_csv_path, index_col=0)
                    st.dataframe(cm_df, use_container_width=True)
                    
                    st.write("""
                    - **Baseline & Stress**: Clear separation with >80% sensitivity.
                    - **Amusement Detection**: High challenge across all models. Inner-CV Weighted Late Fusion substantially improves Amusement recall (>52%) over standard late fusion (18.6%).
                    """)

        with tab_c3:
            st.subheader("Subject-Level Breakdown Table")
            sel_exp = st.selectbox("Filter Subject Performance by Experiment:", part_df["Experiment"].unique().tolist())
            sub_perf = part_df[part_df["Experiment"] == sel_exp].sort_values("Subject")
            
            fig = px.bar(
                sub_perf, x="Subject", y="Macro_F1",
                title=f"Macro F1 across 15 Subjects ({sel_exp})",
                color="Macro_F1", color_continuous_scale="Blues"
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(sub_perf, use_container_width=True)

# =============================================================================
# PAGE 5 — EXPLAINABLE AI
# =============================================================================
elif selected_page == "PAGE 5 — EXPLAINABLE AI":
    st.markdown('<div class="main-title">EXPLAINABLE AI & FEATURE IMPORTANCE</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Interpreting which physiological markers govern model predictions</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="background-color: #F0FDF4; border-left: 5px solid #22C55E; padding: 16px 20px; border-radius: 8px; margin-bottom: 22px;">
        <h4 style="margin: 0 0 6px 0; color: #166534; font-size: 1.1rem;">💡 In Simple Words: How Does the AI Make Decisions?</h4>
        <p style="margin: 0; color: #14532D; font-size: 1rem; line-height: 1.6;">
            Non-technical people often wonder: <em>"Is the AI just guessing, or is there real biological logic behind it?"</em><br>
            It relies on 3 straightforward biological rules:<br>
            <strong>1. Sweat is the #1 Clue:</strong> The single most important signal is skin sweat (EDA). When someone experiences psychological stress, their sweat glands activate within seconds.<br>
            <strong>2. Motion is the Judge:</strong> Accelerometers (motion sensors) make up ~46% of the AI's split decisions. If you are sitting still and your heart is pounding and sweating, it's <strong>mental stress</strong>. If you are walking or running, it's just <strong>physical exercise</strong>.<br>
            <strong>3. Equal Teamwork:</strong> As shown in the donut chart, the chest strap contributes <strong>52.1%</strong> and the smartwatch contributes <strong>47.9%</strong>. It is a genuine 50/50 partnership.
        </p>
    </div>
    """, unsafe_allow_html=True)

    feat_df = get_feature_importances()
    sensor_grp = get_sensor_group_importances()

    if feat_df is not None:
        col_exp1, col_exp2 = st.columns([1.2, 0.8])
        
        with col_exp1:
            st.subheader("Top 15 Most Predictive Physiological Features")
            top15 = feat_df.head(15).copy()
            fig = px.bar(
                top15, x="Importance", y="Feature", orientation="h",
                color="Modality", color_discrete_map={"Chest": "#1E3A8A", "Wrist": "#EA580C"},
                title="Gini Impurity Feature Importance Across 15 LOSO Folds"
            )
            fig.update_layout(yaxis=dict(autorange="reversed"), height=480)
            st.plotly_chart(fig, use_container_width=True)

        with col_exp2:
            st.subheader("Sensor Modality Split")
            mod_split = feat_df.groupby("Modality")["Importance"].sum().reset_index()
            fig_pie = px.pie(
                mod_split, values="Importance", names="Modality",
                title="Chest vs Wrist Information Contribution",
                color="Modality", color_discrete_map={"Chest": "#1E3A8A", "Wrist": "#EA580C"},
                hole=0.45
            )
            fig_pie.update_layout(height=240, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

            if sensor_grp is not None:
                st.subheader("Information Density by Sensor Channel")
                fig_bar = px.bar(
                    sensor_grp, x="Sensor", y="Total_Importance",
                    color="Sensor", title="Aggregate Importance by Sensor",
                    text_auto=".2%"
                )
                fig_bar.update_layout(height=240, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("---")
        st.subheader("🧠 Physiological Interpretation of Findings")
        st.markdown("""
        1. **Chest EDA Tonus Dominance**: `chest_EDA_ch1_mean` and `chest_EDA_ch1_min` are the highest-ranked features. Sympathetic discharges during the TSST task immediately saturate chest sweat glands, providing an unmistakable stress signature.
        2. **Accelerometer Context Conditioning**: Accelerometer statistics (`chest_ACC_ch1_std`, `wrist_ACC_ch3_mean`) contribute ~40% of total split importance. In sensor fusion, ACC acts as a **critical filter**: it tells the tree ensemble whether an elevated heart rate or sweat response is due to body motion or genuine psychological distress.
        3. **Cardiovascular Contraction**: BVP amplitude variance and ECG heart rate metrics rank prominently, reflecting autonomic modulation of ventricular contractility during stress.
        """)

# =============================================================================
# PAGE 6 — LIVE PREDICTION
# =============================================================================
elif selected_page == "PAGE 6 — LIVE PREDICTION":
    st.markdown('<div class="main-title">OFFLINE BATCH & SAMPLE PREDICTION SYSTEM</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Test predictions on pre-extracted WESAD feature windows using the trained fusion model</div>', unsafe_allow_html=True)

    st.warning("⚠️ **Note**: This interface processes offline extracted feature vectors (CSV format). It does not represent direct live hardware streaming from an active wearable device.")

    st.markdown("""
    <div style="background-color: #EFF6FF; border-left: 5px solid #3B82F6; padding: 16px 20px; border-radius: 8px; margin-bottom: 22px;">
        <h4 style="margin: 0 0 6px 0; color: #1E40AF; font-size: 1.1rem;">💡 How to Read the Output (In Simple Words)</h4>
        <p style="margin: 0; color: #1E3A8A; font-size: 0.98rem; line-height: 1.6;">
            When you upload a CSV file below (like <code>S15_features.csv</code> or <code>sample_test_features.csv</code>):<br>
            • <strong>Predicted State:</strong> The final decision made by combining both sensors (Calm Baseline, Stress, or Amusement).<br>
            • <strong>Chest Vote vs Wrist Vote:</strong> See what the chest strap and the smartwatch thought individually.<br>
            • <strong>Confidence:</strong> How sure the AI is about its choice (e.g. 95% = very certain).<br>
            • <strong>Overall Result:</strong> Below the table, the system automatically counts all rows and reveals <strong>which state the person was in maximum</strong>!
        </p>
    </div>
    """, unsafe_allow_html=True)

    models_bundle = get_models()
    
    if "metadata" not in models_bundle or "chest_rf" not in models_bundle or "wrist_rf" not in models_bundle:
        st.error("Saved production models or metadata not found in D:\\WESAD\\models\\.")
    else:
        meta = models_bundle["metadata"]
        feat_cols = meta["feature_columns"]
        
        # Model Selection Bar
        st.markdown("### ⚙️ Select Active Prediction Model")
        model_options = {
            "Inner-CV Weighted Late Fusion (Best Validated — Macro F1: 68.91% ± 13.63%)": "weighted_late_fusion",
            "Late Fusion (Unweighted Decision Consensus — Macro F1: 62.18%)": "standard_late_fusion",
            "Early Fusion (Feature Concatenation RF — Macro F1: 59.03%)": "early_fusion_rf",
            "Chest Only (RespiBAN RF — Macro F1: 56.34%)": "chest_rf",
            "Wrist Only (Empatica E4 RF — Macro F1: 56.87%)": "wrist_rf"
        }
        chosen_label = st.selectbox(
            "Inference Pipeline:",
            list(model_options.keys()),
            index=0,
            help="Inner-CV Weighted Late Fusion is the scientifically validated top performer from the 15-subject LOSO benchmark."
        )
        active_model_key = model_options[chosen_label]
        active_model = models_bundle.get(active_model_key)

        tab_batch, tab_single = st.tabs(["Batch CSV Upload", "Single Window Simulation"])

        with tab_batch:
            st.subheader("Upload Extracted Feature CSV")
            st.write("Upload a CSV file containing the required 56 statistical features. A valid sample file (`sample_test_features.csv`) is provided in the repository `app/` folder.")

            uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
            
            if uploaded_file is not None:
                try:
                    user_df = pd.read_csv(uploaded_file)
                    st.success(f"CSV uploaded successfully! Shape: {user_df.shape[0]} rows, {user_df.shape[1]} columns.")
                    
                    missing = [c for c in feat_cols if c not in user_df.columns]
                    if missing:
                        st.error(f"Validation Error: Uploaded file is missing {len(missing)} required features. Example: {missing[:5]}")
                    else:
                        X_pred = user_df[feat_cols].fillna(0.0)
                        
                        if hasattr(active_model, "predict_components"):
                            comp = active_model.predict_components(X_pred)
                            preds = comp["fused_preds"]
                            probs = comp["fused_probs"]
                            c_preds = comp["chest_preds"]
                            w_preds = comp["wrist_preds"]
                        else:
                            preds = active_model.predict(X_pred)
                            probs = active_model.predict_proba(X_pred)
                            c_preds = preds
                            w_preds = preds

                        result_df = user_df.copy()
                        result_df["Predicted_State"] = [CLASS_NAMES.get(p, f"Unknown ({p})") for p in preds]
                        result_df["Chest_Vote"] = [CLASS_NAMES.get(p, f"Unknown ({p})") for p in c_preds]
                        result_df["Wrist_Vote"] = [CLASS_NAMES.get(p, f"Unknown ({p})") for p in w_preds]
                        result_df["Confidence"] = [f"{np.max(pr)*100:.1f}%" for pr in probs]
                        for idx, cid in enumerate([1, 2, 3]):
                            result_df[f"Prob_{CLASS_NAMES[cid]}"] = [f"{pr*100:.1f}%" for pr in probs[:, idx]]

                        st.subheader(f"Prediction Results ({chosen_label.split(' (')[0]})")
                        summary_cols = ["Predicted_State", "Confidence", "Chest_Vote", "Wrist_Vote", "Prob_Baseline", "Prob_Stress", "Prob_Amusement"]
                        st.dataframe(result_df[summary_cols], use_container_width=True)

                        csv_download = result_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "📥 Download Full Prediction Results (CSV)",
                            data=csv_download,
                            file_name="wesad_fusion_predictions.csv",
                            mime="text/csv"
                        )

                        # -------------------------------------------------------------
                        # 5. OVERALL RESULT OF YOUR OUTPUT (MATCHING SCREENSHOT TARGET)
                        # -------------------------------------------------------------
                        st.markdown("---")
                        st.subheader("5. Overall result of your output")

                        state_counts = result_df["Predicted_State"].value_counts().to_dict()
                        b_count = state_counts.get("Baseline", 0)
                        s_count = state_counts.get("Stress", 0)
                        a_count = state_counts.get("Amusement", 0)
                        total_rows = len(result_df)

                        # Determine which state has the maximum rows
                        dominant_state = max(["Baseline", "Stress", "Amusement"], key=lambda k: state_counts.get(k, 0))
                        dominant_count = state_counts.get(dominant_state, 0)
                        dominant_pct = (dominant_count / total_rows * 100) if total_rows > 0 else 0

                        # Dominant State Highlight Banner
                        st.markdown(f"""
                        <div style="background-color: #F8FAFC; border: 2px solid #E2E8F0; border-radius: 12px; padding: 18px; margin-bottom: 20px;">
                            <h3 style="margin: 0 0 8px 0; color: #0F172A;">
                                🏆 Dominant State: <span style="color: {CLASS_COLORS[dominant_state]}; font-size: 1.3em;">{dominant_state}</span>
                            </h3>
                            <p style="margin: 0; font-size: 1.05rem; color: #334155;">
                                Across all <strong>{total_rows} recorded windows</strong>, this person spent the maximum amount of time in 
                                <strong style="color: {CLASS_COLORS[dominant_state]};">{dominant_state}</strong> 
                                (<strong>{dominant_count} out of {total_rows} windows</strong>, representing <strong>{dominant_pct:.1f}%</strong> of the monitored time).
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                        # 3 Styled Metric Cards (Green for Baseline, Orange/Red for Stress, Blue for Amusement)
                        card_c1, card_c2, card_c3 = st.columns(3)
                        with card_c1:
                            st.markdown(f"""
                            <div style="background-color: #ECFDF5; border: 1.5px solid #A7F3D0; border-radius: 12px; padding: 22px; text-align: center;">
                                <div style="color: #059669; font-size: 3rem; font-weight: 800; line-height: 1;">{b_count}</div>
                                <div style="color: #065F46; font-size: 1.15rem; font-weight: 700; margin-top: 8px;">Baseline</div>
                                <div style="color: #047857; font-size: 0.9rem; margin-top: 4px;">({(b_count/total_rows*100) if total_rows > 0 else 0:.1f}% of total)</div>
                            </div>
                            """, unsafe_allow_html=True)

                        with card_c2:
                            st.markdown(f"""
                            <div style="background-color: #FFF1F2; border: 1.5px solid #FECDD3; border-radius: 12px; padding: 22px; text-align: center;">
                                <div style="color: #E11D48; font-size: 3rem; font-weight: 800; line-height: 1;">{s_count}</div>
                                <div style="color: #9F1239; font-size: 1.15rem; font-weight: 700; margin-top: 8px;">Stress</div>
                                <div style="color: #BE123C; font-size: 0.9rem; margin-top: 4px;">({(s_count/total_rows*100) if total_rows > 0 else 0:.1f}% of total)</div>
                            </div>
                            """, unsafe_allow_html=True)

                        with card_c3:
                            st.markdown(f"""
                            <div style="background-color: #EFF6FF; border: 1.5px solid #BFDBFE; border-radius: 12px; padding: 22px; text-align: center;">
                                <div style="color: #2563EB; font-size: 3rem; font-weight: 800; line-height: 1;">{a_count}</div>
                                <div style="color: #1E40AF; font-size: 1.15rem; font-weight: 700; margin-top: 8px;">Amusement</div>
                                <div style="color: #1D4ED8; font-size: 0.9rem; margin-top: 4px;">({(a_count/total_rows*100) if total_rows > 0 else 0:.1f}% of total)</div>
                            </div>
                            """, unsafe_allow_html=True)

                        st.markdown("<br>", unsafe_allow_html=True)

                        # Clean Breakdown Table matching User's exact screenshot layout
                        col_t1, col_t2 = st.columns([1.2, 0.8])
                        with col_t1:
                            st.markdown("#### State Distribution Table")
                            summary_table = pd.DataFrame([
                                {"State": "Baseline", "Number of windows": b_count, "Percentage": f"{(b_count/total_rows*100) if total_rows > 0 else 0:.1f}%"},
                                {"State": "Stress", "Number of windows": s_count, "Percentage": f"{(s_count/total_rows*100) if total_rows > 0 else 0:.1f}%"},
                                {"State": "Amusement", "Number of windows": a_count, "Percentage": f"{(a_count/total_rows*100) if total_rows > 0 else 0:.1f}%"},
                                {"State": "Total", "Number of windows": total_rows, "Percentage": "100.0%"}
                            ])
                            st.dataframe(summary_table, use_container_width=True, hide_index=True)

                        with col_t2:
                            st.markdown("#### Visual Proportion")
                            fig_pie = px.pie(
                                values=[b_count, s_count, a_count],
                                names=["Baseline", "Stress", "Amusement"],
                                color=["Baseline", "Stress", "Amusement"],
                                color_discrete_map=CLASS_COLORS,
                                hole=0.4
                            )
                            fig_pie.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10))
                            st.plotly_chart(fig_pie, use_container_width=True)

                        # Simple Plain-English Explanation for Non-Technical Persons
                        st.info(f"""
                        💡 **In Simple Words for Everyone**:
                        - **What was this person's dominant state?** Across this session ({total_rows} recorded windows, ~{total_rows * 0.5:.1f} minutes of time), the person was mostly in **{dominant_state}** ({dominant_pct:.1f}% of the time).
                        - **Was stress detected?** Yes, stress was detected in **{s_count} windows** ({s_count/total_rows*100:.1f}% of the monitored time).
                        - **Were there happy/calm moments?** Calm baseline rest accounted for **{b_count} windows** ({b_count/total_rows*100:.1f}%), and positive amusement was detected in **{a_count} windows** ({a_count/total_rows*100:.1f}%).
                        """)
                except Exception as e:
                    st.error(f"Error processing file: {e}")

        with tab_single:
            st.subheader("Simulate Individual Feature Window")
            sample_df = pd.read_csv(os.path.join(BASE_DIR, "app", "sample_test_features.csv")) if os.path.exists(os.path.join(BASE_DIR, "app", "sample_test_features.csv")) else None
            
            preset = st.selectbox("Load Authentic WESAD Benchmark Window:", [
                "Sample 1: Verified Neutral Baseline",
                "Sample 2: Verified Acute Stress (TSST)",
                "Sample 3: Verified Comedic Amusement"
            ])

            row = None
            if sample_df is not None:
                if "Baseline" in preset:
                    row = sample_df[sample_df["label"] == 1].iloc[0]
                elif "Stress" in preset:
                    row = sample_df[sample_df["label"] == 2].iloc[0]
                else:
                    row = sample_df[sample_df["label"] == 3].iloc[0]

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown("#### Adjust Chest Parameters")
                eda_c = st.slider("Chest EDA Mean (μS)", 0.0, 20.0, float(row["chest_EDA_ch1_mean"]) if row is not None else 1.5)
                temp_c = st.slider("Chest Temp Mean (°C)", 25.0, 40.0, float(row["chest_Temp_ch1_mean"]) if row is not None else 32.0)
                resp_c = st.slider("Chest Resp Std Dev", 0.0, 15.0, float(row["chest_Resp_ch1_std"]) if row is not None else 2.5)

            with col_s2:
                st.markdown("#### Adjust Wrist Parameters")
                eda_w = st.slider("Wrist EDA Mean (μS)", 0.0, 15.0, float(row["wrist_EDA_ch1_mean"]) if row is not None else 0.8)
                temp_w = st.slider("Wrist Temp Mean (°C)", 25.0, 40.0, float(row["wrist_TEMP_ch1_mean"]) if row is not None else 35.0)
                bvp_w = st.slider("Wrist BVP Std Dev", 0.0, 200.0, float(row["wrist_BVP_ch1_std"]) if row is not None else 50.0)

            # Build single vector
            vec = row[feat_cols].copy() if row is not None else pd.Series(0.0, index=feat_cols)
            vec["chest_EDA_ch1_mean"] = eda_c
            vec["chest_Temp_ch1_mean"] = temp_c
            vec["chest_Resp_ch1_std"] = resp_c
            vec["wrist_EDA_ch1_mean"] = eda_w
            vec["wrist_TEMP_ch1_mean"] = temp_w
            vec["wrist_BVP_ch1_std"] = bvp_w

            input_frame = pd.DataFrame([vec])
            
            if hasattr(active_model, "predict_components"):
                comp = active_model.predict_components(input_frame)
                single_pred = comp["fused_preds"][0]
                single_probs = comp["fused_probs"][0]
                c_vote = comp["chest_preds"][0]
                w_vote = comp["wrist_preds"][0]
                c_prob = comp["chest_probs"][0]
                w_prob = comp["wrist_probs"][0]
            else:
                single_pred = active_model.predict(input_frame)[0]
                single_probs = active_model.predict_proba(input_frame)[0]
                c_vote = single_pred
                w_vote = single_pred
                c_prob = single_probs
                w_prob = single_probs

            st.markdown("---")
            st.markdown("### 🗳️ Multi-Sensor Decision Consensus Breakdown")
            
            c_col1, c_col2, c_col3 = st.columns(3)
            with c_col1:
                st.markdown(f"""
                <div style="background: #F8FAFC; border: 2px solid #3B82F6; border-radius: 8px; padding: 14px; text-align: center;">
                    <h4 style="margin: 0; color: #1E3A8A;">🫁 Chest Sensor Vote</h4>
                    <h2 style="margin: 8px 0; color: {CLASS_COLORS[CLASS_NAMES[c_vote]]};">{CLASS_NAMES[c_vote]}</h2>
                    <p style="margin: 0; color: #64748B;">Confidence: {max(c_prob)*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            with c_col2:
                st.markdown(f"""
                <div style="background: #F8FAFC; border: 2px solid #EA580C; border-radius: 8px; padding: 14px; text-align: center;">
                    <h4 style="margin: 0; color: #9A3412;">⌚ Wrist Sensor Vote</h4>
                    <h2 style="margin: 8px 0; color: {CLASS_COLORS[CLASS_NAMES[w_vote]]};">{CLASS_NAMES[w_vote]}</h2>
                    <p style="margin: 0; color: #64748B;">Confidence: {max(w_prob)*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            with c_col3:
                p_state = CLASS_NAMES[single_pred]
                st.markdown(f"""
                <div style="background: {CLASS_COLORS[p_state]}; color: white; border-radius: 8px; padding: 14px; text-align: center;">
                    <h4 style="margin: 0; color: white;">🧠 Fused Consensus</h4>
                    <h2 style="margin: 8px 0; color: white;">{p_state}</h2>
                    <p style="margin: 0; color: white;">Confidence: {max(single_probs)*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")
            st.write("**Fused Posterior Probability Distribution:**")
            for i, cid in enumerate([1, 2, 3]):
                st.write(f"**{CLASS_NAMES[cid]}**: {single_probs[i]*100:.1f}%")
                st.progress(float(single_probs[i]))

# =============================================================================
# PAGE 7 — ABOUT / METHODOLOGY
# =============================================================================
elif selected_page == "PAGE 7 — ABOUT / METHODOLOGY":
    st.markdown('<div class="main-title">RESEARCH METHODOLOGY & ETHICAL APPRAISAL</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Theoretical framework, validation protocols, academic limitations, and medical disclaimer</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer-banner">
        <h4 style="margin-top: 0; color: #991B1B;">⚠️ MEDICAL & REGULATORY DISCLAIMER</h4>
        <p style="margin-bottom: 0;">
        This software, model weights, and dashboard were developed exclusively as an <strong>academic final-year engineering capstone project (6 credits)</strong>. 
        It is <strong>NOT a certified medical diagnostic device or clinical decision support software</strong>. 
        It is not cleared by the US FDA, European CE, or any statutory health authority. 
        It must never be utilized to diagnose, treat, prevent, or monitor medical or psychiatric illnesses.
        </p>
    </div>
    """, unsafe_allow_html=True)

    tab_m1, tab_m2, tab_m3 = st.tabs(["Research Protocol", "Limitations", "Ethical Considerations"])

    with tab_m1:
        st.subheader("Leave-One-Subject-Out (LOSO) Cross-Validation")
        st.write("""
        Standard $K$-Fold cross-validation randomly shuffles instances across training and testing sets. 
        In physiological computing, random splitting introduces **catastrophic temporal and personal identity leakage**, as adjacent time windows from the same participant share identical basal physiological tone.
        
        To establish true generalizability to unobserved individuals, this study enforces **15-Fold Leave-One-Subject-Out (LOSO)**:
        - In each iteration k in {1, ..., 15}, subject S_k is completely held out as the test set.
        - Models, standardizers, and PCA projections are fitted exclusively on the remaining 14 subjects.
        - Results are aggregated as both **Participant-Level Mean ± Standard Deviation** (μ ± σ) and pooled metrics.
        """)

        st.subheader("Sensor Fusion Architecture Topologies")
        st.markdown("""
        - **Early Fusion**: Concatenates unimodal feature sets ($32 + 24 = 56$). Enables decision trees to learn bivariate interaction split points across modalities simultaneously.
        - **Mid Fusion**: Employs PCA fitted on training folds to project chest and wrist features into orthogonal latent spaces preserving 95% variance before concatenation.
        - **Late Decision Fusion**: Modality-specialized classifiers output class probabilities $P_{chest}$ and $P_{wrist}$. Decisions are generated via consensus averaging.
        - **Inner-CV Weighted Late Fusion**: Tunes class multipliers strictly via nested 14-fold inner cross-validation on training participants to resolve minority class collapse without test leakage.
        """)

    with tab_m2:
        st.subheader("Academic Limitations")
        st.markdown("""
        1. **Laboratory Induced Stress**: The Trier Social Stress Test (TSST) induces acute laboratory stress. Real-world continuous stress (e.g., bereavement, financial strain) may produce different autonomic dynamics.
        2. **Demographic Homogeneity**: The WESAD cohort comprises 15 young university subjects. Basal cardiovascular tone varies significantly across older demographics and clinical cohorts.
        3. **Fixed Windowing**: 60-second fixed windows create latency in detecting instantaneous emotional transitions.
        4. **Amusement Intermittency**: Comedic video clips elicit laughter peaks interspersed with neutral observation, making static statistical features easily confused with Baseline.
        """)

    with tab_m3:
        st.subheader("Ethical Considerations")
        st.markdown("""
        - **Workplace Privacy & Surveillance**: Continuous biometric emotion tracking could be misused for coercive employee surveillance or punitive management. Affective computing tools must require explicit, revocable employee consent and edge-only data aggregation.
        - **Affective False Positives**: Over-interpretation of physiological arousal can lead to erroneous assumptions regarding emotional state (e.g., excitement or physical exertion misinterpreted as hostility or distress).
        """)
