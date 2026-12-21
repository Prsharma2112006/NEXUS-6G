# NEXUS 6G — Industrial Intelligence Platform

**Machine Learning–Driven Predictive Maintenance & Anomaly Detection for 6G-Integrated Smart Manufacturing**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75)

## Live Application

**[Launch NEXUS 6G Dashboard](https://nexus-6g.streamlit.app)**

## Project Overview

NEXUS 6G is an interactive industrial intelligence platform designed to support predictive maintenance decisions through machine learning, anomaly detection, sensor analytics and network performance analysis.

The platform transforms manufacturing telemetry into actionable insights, enabling users to identify abnormal machine behaviour, prioritize maintenance inspections, explore historical risk patterns and estimate potential operational exposure.

This project was developed as part of a Machine Learning Internship at Unified Mentor Pvt. Ltd.

## Dataset Overview

| Parameter | Description |
|---|---|
| Dataset | Thales_Group_Manufacturing.csv |
| Total records | 100,000 |
| Industrial assets | 50 |
| Domain | Smart Manufacturing |
| Analysis type | Retrospective batch analytics |
| Operational modes | Active, Idle, Maintenance |
| Telemetry | Temperature, vibration, power consumption, error indicators, network latency and packet loss |

## Key Features

- Unsupervised anomaly detection using Isolation Forest.
- Machine-specific baseline analysis and engineered telemetry features.
- Anomaly Score Index (ASI) normalized to a 0–100 scale.
- Configurable percentile-based risk classification.
- Interactive asset, operation mode and record-sequence filters.
- Maintenance prioritization and rule-based diagnostic hypotheses.
- Configurable financial exposure and downtime prevention estimates.
- Historical risk analysis and maintenance-mode comparisons.
- CSV export for maintenance priority queues.
- Responsive, dark-themed industrial analytics dashboard.

## Dashboard Workspaces

### 1. Fleet Overview

Provides fleet-level operational intelligence through:

- Executive performance indicators.
- Maintenance risk distribution.
- Machine risk comparison.
- Anomaly score distribution.
- Fleet health summaries.
- Estimated downtime prevention value.

### 2. Machine Diagnostics

Enables detailed investigation of individual industrial assets through:

- Latest anomaly scores and risk categories.
- Machine health indicators.
- Sensor deviations from machine-specific baselines.
- Vibration-to-power ratio analysis.
- Anomaly score trajectories.
- 6G network stress analysis.

### 3. Maintenance Alert Queue

Supports maintenance prioritization through:

- Composite machine priority scores.
- Primary and secondary diagnostic signals.
- Potential root-cause hypotheses.
- Supporting telemetry evidence.
- Suggested maintenance actions.
- Estimated operational exposure.
- Searchable and exportable priority queues.

### 4. Historical Risk Analysis

Explores retrospective operational patterns through:

- Weekly risk distribution.
- Anomaly score trends.
- High-risk incident frequency.
- Maintenance-mode recovery comparisons.
- Historical risk escalation analysis.

## Machine Learning Methodology

| Component | Implementation |
|---|---|
| Algorithm | Isolation Forest |
| Learning approach | Unsupervised Machine Learning |
| Number of estimators | 300 |
| Contamination | 5% |
| Engineered features | 18 |
| Anomaly score | Min-max normalized ASI (0–100) |
| Risk classification | Configurable fleet-relative percentiles |
| Reproducibility | Fixed random seed |

Feature engineering incorporates machine-specific baseline deviations, rolling variability, vibration-to-power ratios, error trends, maintenance-score trends and network stress indicators.

The anomaly score represents relative abnormality, not a calibrated probability of machine failure.

## System Architecture

```text
Manufacturing Telemetry Dataset
              |
              v
Data Preprocessing & Validation
              |
              v
       Feature Engineering
              |
              v
     Isolation Forest Model
              |
              v
     Anomaly Score Index
              |
              v
 Risk Classification & Diagnostics
              |
              v
 Maintenance Prioritization
              |
              v
 Interactive Streamlit Dashboard
```

## Financial Estimation

The platform provides configurable, scenario-based estimates of potential downtime prevention value.

**Estimated Prevention Value = Distinct High-Risk Incidents × Assumed Downtime per Incident × Hourly Downtime Cost × Preventable Incident Share**

Users can adjust the assumptions directly from the dashboard sidebar.

These estimates represent hypothetical operational scenarios, not verified financial savings.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Pandas | Data preprocessing and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and anomaly detection |
| Plotly | Interactive data visualization |
| Streamlit | Web application and dashboard |
| Git & GitHub | Version control |
| Streamlit Community Cloud | Application deployment |

## Project Structure

```text
NEXUS-6G/
├── .streamlit/
│   └── config.toml
├── .gitignore
├── app.py
├── requirements.txt
├── README.md
└── Thales_Group_Manufacturing.csv
```

## Installation & Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/Prsharma2112006/NEXUS-6G.git
cd NEXUS-6G
```

### 2. Install dependencies

Python 3.13 is recommended.

```bash
python -m pip install -r requirements.txt
```

### 3. Run the application

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

```text
http://localhost:8501
```

If the dataset is unavailable, upload the appropriate CSV using the application sidebar.

## Limitations & Responsible Interpretation

- The platform performs retrospective analysis on a static telemetry dataset.
- It does not provide real-time industrial monitoring or validated failure forecasting.
- Timestamps represent record-sequence ordering rather than verified operating dates.
- Percentile-based risk categories identify relative anomalies and do not establish confirmed machine faults.
- Diagnostic findings are hypotheses requiring engineering verification.
- Financial estimates and early-warning lead times depend on assumptions and should not be interpreted as verified outcomes.
- Maintenance-mode comparisons do not establish causal maintenance effectiveness.

## Future Enhancements

- Real-time IoT telemetry integration.
- Validation using labelled equipment failure records.
- Explainable AI for anomaly attribution.
- Remaining useful life estimation.
- Automated maintenance notification systems.
- Integration with industrial maintenance management platforms.

## Author

**Priyanshu Sharma**

B.E. Computer Science & Engineering (Data Science)  
Machine Learning Intern — Unified Mentor Pvt. Ltd.

**GitHub:** [Prsharma2112006](https://github.com/Prsharma2112006)

**Live Project:** [NEXUS 6G](https://nexus-6g.streamlit.app)

---

*Developed for industrial analytics, machine learning experimentation and maintenance decision-support research.*