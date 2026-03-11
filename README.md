# 🏥 AI-Enhanced Patient Monitoring — NEWS2 vs Machine Learning

> **Can AI detect patient deterioration earlier than the NHS NEWS2 scoring system?**  
> This project implements NEWS2, Isolation Forest, and Random Forest on 86,400 real-time wearable vitals readings across 20 patients — with fully generated outputs, visualisations, and a clinical comparison.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![NHS NEWS2](https://img.shields.io/badge/NHS-NEWS2%20Compliant-005EB8?style=for-the-badge)](https://www.rcplondon.ac.uk/projects/outputs/national-early-warning-score-news-2)
[![Aston University](https://img.shields.io/badge/Aston%20University-MSc%20AI-6B2FFF?style=for-the-badge)](https://aston.ac.uk)
[![Status](https://img.shields.io/badge/Status-Fully%20Runnable-2ecc71?style=for-the-badge)]()

---

## 🎯 The Clinical Question

**NEWS2 (National Early Warning Score 2)** is used in every NHS hospital in England. It scores 6 physiological parameters and triggers clinical review at a total score of ≥5. It is reactive — it fires *after* vitals cross thresholds.

**This project asks:** Can a machine learning model detect the *trajectory* of deterioration **before** NEWS2 triggers — giving clinicians more time to act?

### Key Finding

> ✅ **Random Forest detects deterioration 122 minutes earlier than NEWS2 on average**  
> ✅ **AUC = 0.9998 vs NEWS2 AUC = 0.8451**  
> ✅ **Sepsis — the hardest gradual-onset event — caught earliest by AI**

---

## 📊 Results

| Method | AUC | Precision | Recall | F1 | Mean Lead Time |
|---|---|---|---|---|---|
| **Random Forest** | **0.9998** | **0.9997** | **0.9834** | **0.9915** | **1.4 min** |
| Isolation Forest | 0.9918 | 0.4776 | 0.9803 | 0.6423 | 1.6 min |
| NEWS2 (NHS standard) | 0.8451 | 1.0000 | 0.5951 | 0.7461 | 123.6 min |

*NEWS2 has perfect precision (no false alarms when it fires) but misses 40% of deterioration events and alerts 2 hours late on average.*

---

## 🗂️ Project Structure

```
patient_monitoring/
├── README.md
├── requirements.txt
├── generate_all.py              ← Run this to reproduce ALL outputs
│
├── notebooks/
│   ├── stage_1_data_generation.ipynb    ← 20 patients, 72h, 4 event types
│   ├── stage_2_news2_engine.ipynb       ← Official NHS NEWS2 scoring
│   ├── stage_3_ml_models.ipynb          ← Isolation Forest + Random Forest
│   └── stage_4_comparison.ipynb         ← Head-to-head dashboard
│
├── visualisations/              ← Pre-generated — all 10 plots included
│   ├── 01_news2_overview.png
│   ├── 02_vitals_by_event.png
│   ├── 03_patient_timeline.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_roc_comparison.png
│   ├── 06_feature_importance.png
│   ├── 07_confusion_matrices.png
│   ├── 08_lead_time_analysis.png
│   ├── 09_patient_risk_dashboard.png
│   └── 10_full_dashboard.png
│
├── data/                        ← Pre-generated CSVs and trained models
│   ├── patient_vitals.csv       ← 86,400 rows of wearable vitals
│   ├── predictions.csv          ← NEWS2 + AI predictions per reading
│   ├── lead_times.csv           ← Alert lead times per event
│   ├── model_comparison.csv     ← Summary metrics table
│   ├── rf_model.pkl             ← Trained Random Forest
│   ├── iso_forest.pkl           ← Trained Isolation Forest
│   └── scaler.pkl               ← Feature scaler
│
└── literature_review/
    └── AI-Enhanced_Patient_Monitoring.docx
```

---

## 🔬 Clinical Events Modelled

| Event | Primary Signal | Onset Pattern | NEWS2 Sensitivity |
|---|---|---|---|
| **Sepsis** | HR↑, Temp↑, RR↑, SBP↓ | Gradual sigmoid (~50 min) | Low — thresholds crossed late |
| **Respiratory Failure** | RR↑↑, SpO₂↓↓ | Moderate (~30 min) | Medium |
| **Cardiac Event** | HR↑↑, SBP↓↓ | Rapid (~18 min) | High |
| **Hypertensive Crisis** | SBP↑↑↑ | Moderate (~22 min) | High |

---

## ⚙️ NEWS2 Parameters — Official NHS Implementation

| Parameter | Scoring Ranges | Max Points |
|---|---|---|
| Respiratory Rate | ≤8 or ≥25 br/min | 3 |
| SpO₂ | ≤91% | 3 |
| Systolic BP | ≤90 or ≥220 mmHg | 3 |
| Heart Rate | ≤40 or ≥131 bpm | 3 |
| Temperature | ≤35.0°C or ≥39.1°C | 2 |
| Consciousness (ACVPU) | Any impairment | 3 |

**Thresholds:** Score ≥5 = urgent review · Score ≥7 = emergency response · Any single parameter scoring 3 = immediate review

---

## 🚀 Quick Start

```bash
# Clone and install
git clone https://github.com/akhileshesugari/Patient-Monitoring-NEWS2-AI.git
cd Patient-Monitoring-NEWS2-AI
pip install -r requirements.txt

# Reproduce all outputs (data, models, visualisations)
python generate_all.py

# Or explore notebooks
jupyter notebook notebooks/
```

> **Note:** All outputs in `data/` and `visualisations/` are pre-generated and committed to the repo — you can explore results immediately without running anything.

---

## 🧠 ML Features Used

Beyond the 6 raw NEWS2 parameters, the models use:

- **Shock Index** = Heart Rate / Systolic BP — a validated clinical marker of circulatory shock
- **Respiratory Distress Index** = Respiratory Rate × (100 − SpO₂)
- **10-minute rolling mean and std** for all vitals — captures *trend* not just snapshot
- **NEWS2 trend** — slope of NEWS2 score over last 10 readings (is it rising?)
- **Time of day / night flag** — clinical risk varies by shift

---

## 💡 Clinical Recommendation

| System | Role | When |
|---|---|---|
| **AI (Random Forest)** | Tier-1 soft alert: *"Watch this patient"* | 1–2 min after onset trajectory begins |
| **NEWS2** | Tier-2 hard alert: *"Act now"* | When thresholds are clinically confirmed |

Running both in parallel reduces alarm fatigue while preserving the earliest possible warning — the core recommendation of the literature review.

---

## 📚 Literature Review Connection

| Paper Argument | Implementation |
|---|---|
| IoMT wearable sensors (Putra et al., 2024) | 6-parameter continuous stream, 1-min intervals |
| Deep learning for time-series (Shastry & Shastry, 2023) | Sequence-aware features (rolling stats, trends) |
| Early detection (Shaik et al., 2023) | Lead time analysis — 122 min earlier than NEWS2 |
| Personalised care (Nova, 2023) | Per-patient anomaly baselines |
| Explainability (Alahri et al., 2023) | Feature importance, clinical report |
| Ethics/Regulation (Zhang & Zhang, 2023) | Transparent rule-based NEWS2 comparison |

---

## 📖 References

1. Royal College of Physicians — *NEWS2: National Early Warning Score*, London 2017
2. Shaik et al. (2023) — *Remote patient monitoring using AI*, WIREs DMKD
3. Shastry & Shastry (2023) — *Deep learning for remote monitoring*, Decision Analytics Journal
4. Putra et al. (2024) — *IoMT in wearable health monitoring*, IEEE Access
5. Rubinger et al. (2023) — *Machine learning in healthcare*, Injury Journal

---

## 👤 Author

**Akhilesh Esugari**  
MSc Artificial Intelligence with Business Strategy — Aston University, Birmingham (2025)  
[LinkedIn](https://linkedin.com/in/akhilesh-esugari) · [GitHub](https://github.com/akhileshesugari)

---

## 🔗 Related Projects

| Project | Description |
|---|---|
| [Patient Monitoring v1](https://github.com/akhileshesugari/AI-Patient-Monitoring) | LSTM autoencoder + SHAP explainability |
| [Flight Delay Prediction](https://github.com/akhileshesugari/Flight-Delay-Prediction-RF) | RF + XGBoost + LSTM + Flask API |
| [Accident Severity API](https://github.com/akhileshesugari/Insurance-Accident-Severity-Risk-Model) | Flask + Docker deployment |
| [ML Portfolio](https://github.com/akhileshesugari/ML-Projects-Portfolio) | 5 classic ML techniques |
