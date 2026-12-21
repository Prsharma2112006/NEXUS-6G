# NEXUS 6G — Industrial Intelligence Platform

An interactive machine learning and industrial analytics platform for predictive maintenance and anomaly detection in 6G-integrated smart manufacturing environments.

## Project Overview

NEXUS 6G transforms 100,000 industrial telemetry readings into actionable maintenance insights using unsupervised machine learning, engineered sensor features and interactive visualizations.

## Key Features

- **Fleet Overview:** Executive KPIs, risk distribution and machine-level risk comparison.
- **Machine Diagnostics:** Anomaly trajectories, sensor deviations and network stress analysis.
- **Maintenance Alert Queue:** Prioritized inspections, diagnostic hypotheses, maintenance recommendations and CSV exports.
- **Historical Risk Analysis:** Risk trends, incident frequency and post-maintenance comparisons.
- Interactive filters, configurable risk thresholds and financial estimation assumptions.

## Machine Learning Methodology

- Isolation Forest with 300 estimators and 5% contamination.
- 18 engineered features.
- Machine-specific baseline deviations.
- Vibration-to-power ratio and rolling variability.
- Error and maintenance-score trends.
- 6G network stress index.
- Normalized Anomaly Score Index (ASI) from 0 to 100.
- Percentile-based risk classification.

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly

## Project Structure

```
NEXUS-6G/
├── .streamlit/
│   └── config.toml
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Usage

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Dataset

The platform uses the `Thales_Group_Manufacturing.csv` dataset containing 100,000 industrial telemetry readings.

Place the dataset in the project directory or upload it through the application sidebar. The original dataset is excluded from this repository pending redistribution permission.

## Limitations

- Retrospective analysis of a static dataset, not live industrial monitoring.
- Anomaly detection does not constitute validated failure forecasting.
- Financial savings and early-warning lead times are assumption-based estimates.
- Timelines represent record order rather than verified operating timestamps.
- Diagnostic hypotheses require engineering verification.

## Author

**Priyanshu Sharma**

Machine Learning Intern — Unified Mentor Pvt. Ltd.

B.E. Computer Science and Engineering (Data Science)

## Project Status

Developed as part of a Machine Learning internship project focused on industrial intelligence, anomaly detection and predictive maintenance.