from contextlib import asynccontextmanager
from typing import Any
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

RUNBOOK = {
    "normal": "System healthy. No action needed.",
    "high_cpu": "Check top CPU processes and scale out pods/instances.",
    "memory_leak": "Capture memory dump and schedule a rolling restart.",
    "database_bottleneck": "Inspect slow queries, lock waits, and DB connection pool.",
    "disk_overload": "Clear old logs, check disk IOPS, and expand storage.",
    "network_congestion": "Check packet loss and reroute/throttle heavy traffic.",
    "traffic_overload": "Enable rate limiting and trigger autoscaling.",
    "kubernetes_pod_failure": "Check `kubectl logs` and roll back recent deployment.",
    "application_crash": "Inspect ERROR logs and restart failing service.",
}

ml_models: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load both models into memory once
    ml_models["incident"] = joblib.load("aiops_model.joblib")
    ml_models["early"] = joblib.load("early_warning_model.joblib")
    print("AIOps models loaded successfully.")
    yield
    # Shutdown: release memory
    ml_models.clear()


app = FastAPI(title="My AIOps Prediction API", lifespan=lifespan)


class ServerMetrics(BaseModel):
    metrics: dict[str, float | None]


@app.get("/health")
def health_check():
    return {"status": "healthy", "models_loaded": bool(ml_models)}


@app.post("/predict")
def predict_incident(payload: ServerMetrics):
    # Prepare input row for the incident classifier
    inc_bundle = ml_models["incident"]
    row_inc = {col: payload.metrics.get(col, None) for col in inc_bundle["features"]}
    X_inc = pd.DataFrame([row_inc])

    pred_type = str(inc_bundle["model"].predict(X_inc)[0])
    confidence = float(inc_bundle["model"].predict_proba(X_inc).max())

    # Prepare input row for the 30-minute early warning model
    early_bundle = ml_models["early"]
    row_early = {col: payload.metrics.get(col, None) for col in early_bundle["features"]}
    X_early = pd.DataFrame([row_early])

    risk_30m = float(early_bundle["model"].predict_proba(X_early)[0, 1])

    return {
        "predicted_incident": pred_type,
        "confidence": round(confidence, 4),
        "risk_next_30m": round(risk_30m, 4),
        "recommended_action": RUNBOOK.get(pred_type, "Escalate to SRE on-call."),
    }