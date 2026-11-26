import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8001"

st.set_page_config(page_title="Live AIOps Command Center", layout="wide")
st.title("Live AIOps Dashboard (Connected to Docker API)")

try:
    health = requests.get(f"{API_URL}/health", timeout=2).json()
    st.sidebar.success(f"Docker API: {health['status'].upper()}")
except Exception:
    st.sidebar.error("Docker API offline. Run: docker run --rm -p 8001:8000 my-aiops-api")
    st.stop()

@st.cache_data
def load_sample():
    return pd.read_csv("cleaned_aiops.csv", low_memory=False).tail(500).reset_index(drop=True)

df = load_sample()

st.sidebar.subheader("Simulate Live Telemetry")
row_idx = st.sidebar.slider("Select Telemetry Snapshot", 0, len(df) - 1, len(df) - 1)
row = df.iloc[row_idx]

st.subheader(f"Server: `{row['server_id']}` | Timestamp: `{row['timestamp']}`")

m1, m2, m3, m4 = st.columns(4)
m1.metric("CPU Usage", f"{row['cpu_usage_pct']:.1f}%")
m2.metric("Memory Usage", f"{row['memory_usage_pct']:.1f}%")
m3.metric("Response Time", f"{row['response_time_ms']:.0f} ms")
m4.metric("Error Rate", f"{row['error_rate_pct']:.2f}%")

ignore_cols = {
    "timestamp", "record_id", "server_id", "log_message",
    "region", "environment", "os", "service", "instance_type", "log_level", "http_status_code",
    "incident_type", "is_anomaly", "incident_severity", "incident_next_30m"
}

payload = {
    "metrics": {
        col: (None if pd.isna(row[col]) else float(row[col]))
        for col in df.columns
        if col not in ignore_cols
    }
}

res = requests.post(f"{API_URL}/predict", json=payload, timeout=5).json()

st.divider()
st.subheader("Live AI Inference from Docker API")

p1, p2, p3 = st.columns(3)
p1.metric("Predicted Incident", res["predicted_incident"])
p2.metric("Model Confidence", f"{res['confidence'] * 100:.1f}%")
p3.metric("30-Min Early Warning Risk", f"{res['risk_next_30m'] * 100:.1f}%")

if res["predicted_incident"] != "normal" or res["risk_next_30m"] >= 0.50:
    st.error(f"**Recommended SRE Runbook:** {res['recommended_action']}")
else:
    st.success(f"**Status:** {res['recommended_action']}")

st.caption(f"Ground truth in dataset: `{row['incident_type']}` | Actual incident in next 30m: `{row['incident_next_30m']}`")
