# ◈ Enterprise AIOps Pipeline

### Predictive Intelligence for Modern Infrastructure Operations

<p align="center">
  An intelligent, end-to-end AIOps platform that transforms infrastructure telemetry into actionable insights through machine learning, predictive incident detection, and automated SRE recommendations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
</p>

<p align="center">
  <strong>OBSERVE → ANALYZE → PREDICT → RESPOND</strong>
</p>

---

## 01. Overview

Modern IT infrastructure generates enormous amounts of operational telemetry. Identifying anomalies, understanding incident patterns, and responding before failures impact services remain significant challenges for engineering and SRE teams.

**Enterprise AIOps Pipeline** addresses these challenges through an integrated machine learning and observability workflow.

The platform processes infrastructure telemetry, classifies operational incidents, predicts potential incidents within the next 30 minutes, and generates relevant SRE runbook recommendations.

It combines machine learning models, REST API inference, Docker containerization, and interactive dashboards into a unified infrastructure intelligence solution.

### Platform Highlights

| Capability | Description |
|---|---|
| Data Intelligence | Telemetry exploration, cleaning, and validation |
| Incident Classification | Machine learning-based incident identification |
| Predictive Monitoring | 30-minute early warning predictions |
| SRE Intelligence | Automated runbook recommendations |
| API Infrastructure | FastAPI-powered model inference |
| Containerization | Docker-based API deployment |
| Observability | Interactive Streamlit and Plotly dashboards |
| Command Center | Unified operational monitoring interface |

---

## 02. System Architecture

The platform follows a modular architecture connecting data engineering, machine learning, API services, and operational visualization.

```mermaid
flowchart TD
    A["Infrastructure Telemetry Dataset"] --> B["Data Exploration"]
    B --> C["Data Cleaning & Validation"]

    C --> D["Incident Classification Model"]
    C --> E["Early Warning Prediction Model"]

    D --> F["SRE Runbook Recommendation"]
    E --> F

    F --> G["FastAPI Inference Service"]
    G --> H["Docker Container"]

    H --> I["Live Streamlit Dashboard"]
    I --> J["Enterprise AIOps Command Center"]

    C --> K["Standalone Observability Dashboard"]

    style A fill:#172554,color:#ffffff
    style J fill:#064e3b,color:#ffffff
    style H fill:#1e3a5f,color:#ffffff
```

### Architecture Layers

**01 — Data Engineering Layer**

Processes raw infrastructure telemetry and prepares reliable datasets for machine learning.

**02 — Intelligence Layer**

Uses machine learning algorithms to classify incidents and identify potential failures.

**03 — Prediction Layer**

Generates proactive early warnings based on historical telemetry patterns.

**04 — Recommendation Layer**

Connects predicted incidents with relevant SRE runbook recommendations.

**05 — API & Deployment Layer**

Exposes machine learning inference through FastAPI and Docker.

**06 — Observability Layer**

Presents operational insights through interactive dashboards and a centralized command center.

---

## 03. Technology Stack

| Layer | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Incident Classification | Random Forest |
| Early Warning Prediction | HistGradientBoosting |
| Model Serialization | Joblib |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| Dashboard Framework | Streamlit |
| Data Visualization | Plotly |
| Containerization | Docker |
| Dataset | CSV |

---

## 04. Intelligent Machine Learning Engine

The platform incorporates two machine learning models designed for different operational intelligence tasks.

### A. Incident Classification

**Algorithm:** Random Forest Classifier

The incident classification model identifies and categorizes infrastructure incidents using telemetry features.

| Configuration | Details |
|---|---|
| Algorithm | Random Forest |
| Target Variable | `incident_type` |
| Dataset Split | Chronological 80/20 |
| Prediction Output | Incident category |
| Additional Output | Confidence score |

**Objective:**

Transform infrastructure telemetry into categorized incident predictions to support faster operational analysis.

### B. Predictive Early Warning

**Algorithm:** HistGradientBoosting

The early warning model identifies whether an incident is expected within the next 30 minutes.

| Configuration | Details |
|---|---|
| Algorithm | HistGradientBoosting |
| Target Variable | `incident_next_30m` |
| Prediction Horizon | 30 minutes |
| Training Data | Healthy telemetry records |
| Temporal Strategy | Chronological split with 30-minute buffer |
| Prediction Output | Early warning classification |

**Objective:**

Move beyond reactive incident detection by identifying potential infrastructure problems before they occur.

### C. SRE Runbook Recommendation

The recommendation component maps incident predictions to relevant operational runbooks.

Its purpose is to provide engineers with actionable remediation guidance based on the predicted incident category.

---

## 05. End-to-End Pipeline

The project is organized into nine execution stages.

| Stage | Script | Responsibility |
|---|---|---|
| 01 | `step1_explore.py` | Dataset exploration and quality analysis |
| 02 | `step2_clean.py` | Data cleaning and preprocessing |
| 03 | `step3_train.py` | Incident classification model training |
| 04 | `step4_predict.py` | Batch inference and SRE runbook mapping |
| 05 | `step5_dashboard.py` | Standalone observability dashboard |
| 06 | `step6_early_warning.py` | 30-minute early warning model training |
| 07 | `step7_api.py` | FastAPI inference service |
| 08 | `step8_live_dashboard.py` | Live dashboard connected to the API |
| 09 | `step9_command_center.py` | Unified AIOps Command Center |

### Pipeline Execution Details

**STEP 01 — Dataset Exploration**

- Analyzes approximately 200,000 records.
- Examines 50 dataset columns.
- Identifies missing values and duplicates.
- Explores feature distributions and data quality.

**STEP 02 — Data Preprocessing**

- Removes duplicate records.
- Parses timestamps into UTC.
- Normalizes categorical values.
- Performs domain-bound sanitization.

**STEP 03 — Model Training**

- Uses chronological 80/20 data splitting.
- Trains a Random Forest classifier.
- Predicts the `incident_type` target.

**STEP 04 — Batch Prediction**

- Performs batch inference.
- Generates prediction confidence scores.
- Maps incident classifications to SRE runbooks.

**STEP 05 — Observability Dashboard**

- Provides a standalone Streamlit dashboard.
- Uses Plotly for interactive visualizations.
- Presents infrastructure monitoring insights.

**STEP 06 — Early Warning Intelligence**

- Uses HistGradientBoosting.
- Trains on healthy telemetry records.
- Implements a 30-minute temporal split buffer.
- Predicts the `incident_next_30m` target.

**STEP 07 — API Infrastructure**

- Implements FastAPI inference endpoints.
- Provides health monitoring.
- Exposes prediction functionality.
- Supports Docker deployment.

**STEP 08 — Live Dashboard**

- Connects Streamlit to the FastAPI backend.
- Retrieves live inference results.
- Displays model predictions and monitoring information.

**STEP 09 — Enterprise Command Center**

- Integrates live Docker API inference.
- Provides interactive Plotly charts.
- Displays active SRE alerts.
- Centralizes operational intelligence.

---

## 06. Enterprise AIOps Command Center

The Command Center serves as the centralized operational interface for the platform.

It brings together machine learning predictions, infrastructure monitoring, and SRE alert information.

### Core Capabilities

- Live inference through the Dockerized FastAPI backend.
- Interactive infrastructure visualizations.
- Incident classification results.
- Prediction confidence scores.
- Proactive early warning predictions.
- Active SRE alerts.
- Runbook recommendation visibility.

### Dashboard Preview

Add your actual screenshots here after capturing your application.

```text
screenshots/
├── command-center.png
├── live-dashboard.png
└── observability-dashboard.png
```

Example Markdown for displaying your screenshots:

```markdown
![AIOps Command Center](screenshots/command-center.png)

![Live Monitoring Dashboard](screenshots/live-dashboard.png)
```

---

## 07. Project Structure

```text
Enterprise-AIOps-Pipeline/
│
├── aiops_enterprise_dataset.csv
│
├── step1_explore.py
├── step2_clean.py
├── step3_train.py
├── step4_predict.py
├── step5_dashboard.py
├── step6_early_warning.py
├── step7_api.py
├── step8_live_dashboard.py
├── step9_command_center.py
│
├── models/
│   ├── incident_classifier.pkl
│   └── early_warning_model.pkl
│
├── screenshots/
│   ├── command-center.png
│   ├── live-dashboard.png
│   └── observability-dashboard.png
│
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── .gitignore
│
└── README.md
```

*Note: The models and screenshots directories illustrate a suggested organization. Update them to reflect the actual repository structure and generated artifacts.*

---

## 08. Installation & Setup

### Prerequisites

Ensure the following are installed:

- Python 3.10+
- pip
- Docker
- Git

### Step 01 — Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Enterprise-AIOps-Pipeline.git

cd Enterprise-AIOps-Pipeline
```

### Step 02 — Create Virtual Environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 03 — Install Dependencies

```bash
pip install pandas numpy scikit-learn joblib fastapi[standard] uvicorn streamlit plotly requests
```

Alternatively, if a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

### Step 04 — Prepare Dataset

Place the dataset in the project root directory.

```text
aiops_enterprise_dataset.csv
```

Ensure the dataset contains the columns expected by the preprocessing and training scripts.

---

## 09. Running the Pipeline

Execute the scripts in the following order.

### Data Engineering

```bash
python step1_explore.py
python step2_clean.py
```

### Machine Learning

```bash
python step3_train.py
python step4_predict.py
python step6_early_warning.py
```

### Standalone Dashboard

```bash
streamlit run step5_dashboard.py
```

### FastAPI Service

```bash
uvicorn step7_api:app --host 0.0.0.0 --port 8000
```

### Live Dashboard

```bash
streamlit run step8_live_dashboard.py
```

### Enterprise Command Center

```bash
streamlit run step9_command_center.py
```

---

## 10. API & Docker Deployment

### API Endpoints

Once the FastAPI service is running, the following endpoints are available:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | API health check |
| `/predict` | POST | Generate model predictions |
| `/docs` | GET | Interactive Swagger documentation |

**Local API Address**

```text
http://localhost:8000
```

**Swagger Documentation**

```text
http://localhost:8000/docs
```

### Docker Deployment

Build the Docker image:

```bash
docker build -t enterprise-aiops .
```

Run the container:

```bash
docker run -d \
  -p 8000:8000 \
  --name aiops-api \
  enterprise-aiops
```

Verify container status:

```bash
docker ps
```

Check API health:

```bash
curl http://localhost:8000/health
```

---

## 11. Engineering Design Principles

The project follows several important engineering practices:

| Principle | Implementation |
|---|---|
| Modularity | Separate scripts for individual pipeline stages |
| Temporal Integrity | Chronological dataset splitting |
| Data Quality | Deduplication and input sanitization |
| Model Reusability | Joblib-based model persistence |
| API Architecture | FastAPI inference service |
| Deployment | Docker containerization |
| Observability | Streamlit and Plotly dashboards |
| Operational Intelligence | SRE runbook recommendations |

---

## 12. Future Roadmap

The platform is designed to evolve toward more advanced and autonomous infrastructure operations.

- [ ] Real-time telemetry ingestion using Apache Kafka.
- [ ] Prometheus and Grafana integration.
- [ ] Kubernetes deployment and orchestration.
- [ ] Advanced anomaly detection.
- [ ] LLM-powered SRE assistant.
- [ ] Automated incident remediation.
- [ ] Model drift detection and monitoring.
- [ ] CI/CD pipeline integration.
- [ ] Distributed infrastructure monitoring.

---

## 13. Project Information

| Attribute | Details |
|---|---|
| Project Name | Enterprise AIOps Pipeline |
| Domain | Artificial Intelligence / AIOps |
| Project Type | End-to-End Machine Learning Platform |
| Architecture | Modular ML Pipeline + REST API |
| Backend | FastAPI |
| Frontend | Streamlit |
| Deployment | Docker |
| Visualization | Plotly |
| Development Status | Active Development |

---

## 14. Author

**Sachin R V**

MCA Student | AI/ML Enthusiast | Software Developer

---

<p align="center">
  <strong>◈ ENTERPRISE AIOPS PIPELINE</strong>
  <br/>
  <sub>Turning Infrastructure Data into Operational Intelligence.</sub>
  <br/><br/>
  <strong>OBSERVE. ANALYZE. PREDICT. RESPOND.</strong>
</p>

<p align="center">
  ⭐ If you find this project interesting, consider starring the repository.
</p>