# Enterprise AIOps Pipeline

End-to-end AIOps system built with Python, Scikit-learn, FastAPI, Streamlit, and Docker for server telemetry cleaning, incident classification, 30-minute early warning prediction, and automated SRE runbook recommendations.

## Pipeline Overview
- `step1_explore.py` — Dataset exploration (200k rows, 50 columns, duplicates, missing values)
- `step2_clean.py` — Deduplication, UTC timestamp parsing, category normalization, and domain-bound sanitization
- `step3_train.py` — Chronological 80/20 split and Random Forest incident classifier (`incident_type`)
- `step4_predict.py` — Batch inference with confidence scores and SRE runbook mapping
- `step5_dashboard.py` — Standalone Streamlit & Plotly observability dashboard
- `step6_early_warning.py` — Proactive 30-minute incident prediction (`incident_next_30m`) using HistGradientBoosting on healthy rows with a 30-minute split buffer
- `step7_api.py` & `Dockerfile` — Containerized FastAPI inference service (`/health`, `/predict`)
- `step8_live_dashboard.py` — Live Streamlit dashboard connected to the Dockerized FastAPI backend
- `step9_command_center.py` — Unified Enterprise AIOps Command Center (live Docker API inference, Plotly charts, and active SRE alerts)

## Quick Start
1. Place `aiops_enterprise_dataset.csv` in the project root.
2. Set up the environment and train the models:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install pandas scikit-learn joblib fastapi[standard] uvicorn streamlit plotly requests
   python step2_clean.py
   python step3_train.py
   python step6_early_warning.py
