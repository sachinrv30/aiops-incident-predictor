import joblib
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8001"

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

IGNORE_COLS = {
    "timestamp", "record_id", "server_id", "log_message",
    "region", "environment", "os", "service", "instance_type", "log_level", "http_status_code",
    "incident_type", "is_anomaly", "incident_severity", "incident_next_30m"
}

st.set_page_config(page_title="Enterprise AIOps Command Center", layout="wide")
st.title("Enterprise AIOps Command Center")

try:
    health = requests.get(f"{API_URL}/health", timeout=2).json()
    st.sidebar.success(f"Docker API: {health['status'].upper()} (Port 8001)")
except Exception:
    st.sidebar.error("Docker API offline. Run: docker run -d --rm -p 8001:8000 --name aiops-api my-aiops-api")
    st.stop()

@st.cache_resource
def load_local_models():
    return {
        "inc": joblib.load("aiops_model.joblib"),
        "early": joblib.load("early_warning_model.joblib"),
    }

@st.cache_data
def load_and_score_data():
    df = pd.read_csv("cleaned_aiops.csv", low_memory=False).tail(1500).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    models = load_local_models()
    inc_bundle = models["inc"]
    early_bundle = models["early"]

    df["predicted_incident"] = inc_bundle["model"].predict(df[inc_bundle["features"]])
    df["risk_next_30m"] = early_bundle["model"].predict_proba(df[early_bundle["features"]])[:, 1]
    df["action"] = df["predicted_incident"].map(RUNBOOK).fillna("Escalate to SRE.")
    return df.reset_index(drop=True)

df = load_and_score_data()

st.sidebar.divider()
servers = sorted(df["server_id"].dropna().unique().tolist())
selected_server = st.sidebar.selectbox("Filter by Server", ["All Servers"] + servers)
risk_threshold = st.sidebar.slider("30-Min Early Warning Threshold", 0.10, 0.90, 0.40, 0.05)

view = df if selected_server == "All Servers" else df[df["server_id"] == selected_server].copy()
view = view.reset_index(drop=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Telemetry Samples", f"{len(view):,}")
k2.metric("Detected Incidents", f"{(view['predicted_incident'] != 'normal').sum():,}")
k3.metric("High-Risk 30m Warnings", f"{(view['risk_next_30m'] >= risk_threshold).sum():,}")
k4.metric("Avg CPU Usage", f"{view['cpu_usage_pct'].mean():.1f}%")

tab1, tab2, tab3 = st.tabs([
    "Live Docker API Inference",
    "Observability & Risk Charts",
    "Active Alerts & Runbooks",
])

with tab1:
    st.subheader("Real-Time Inference via Dockerized FastAPI (`/predict`)")
    mode = st.radio(
        "Snapshot Filter (use 'Incidents Only' to demo alerts immediately):",
        ["All Snapshots", "Incidents Only"],
        horizontal=True,
    )
    snap_df = view if mode == "All Snapshots" else view[view["incident_type"] != "normal"].reset_index(drop=True)

    if len(snap_df) == 0:
        st.info("No incident rows for this server in the current slice. Switch to 'All Servers' or 'All Snapshots'.")
    else:
        idx = st.slider("Select Telemetry Snapshot", 0, len(snap_df) - 1, 0) if len(snap_df) > 1 else 0
        row = snap_df.iloc[idx]

        st.markdown(f"**Server:** `{row['server_id']}` | **Timestamp:** `{row['timestamp']}`")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("CPU Usage", f"{row['cpu_usage_pct']:.1f}%")
        m2.metric("Memory Usage", f"{row['memory_usage_pct']:.1f}%")
        m3.metric("Response Time", f"{row['response_time_ms']:.0f} ms")
        m4.metric("Error Rate", f"{row['error_rate_pct']:.2f}%")

        payload = {
            "metrics": {
                col: (None if pd.isna(row[col]) else float(row[col]))
                for col in df.columns
                if col not in IGNORE_COLS and col not in {"predicted_incident", "risk_next_30m", "action"}
            }
        }
        res = requests.post(f"{API_URL}/predict", json=payload, timeout=5).json()

        st.divider()
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Incident", res["predicted_incident"])
        p2.metric("Model Confidence", f"{res['confidence'] * 100:.1f}%")
        p3.metric("30-Min Early Warning Risk", f"{res['risk_next_30m'] * 100:.1f}%")

        if res["predicted_incident"] != "normal" or res["risk_next_30m"] >= risk_threshold:
            st.error(f"**Recommended SRE Runbook:** {res['recommended_action']}")
        else:
            st.success(f"**Status:** {res['recommended_action']}")

        st.caption(f"Ground truth in dataset: `{row['incident_type']}` | Actual incident in next 30m: `{row['incident_next_30m']}`")

with tab2:
    c_left, c_right = st.columns(2)
    with c_left:
        fig_cpu = px.scatter(
            view, x="timestamp", y="cpu_usage_pct", color="predicted_incident",
            title="CPU Utilization & Detected Incidents",
            hover_data=["server_id", "memory_usage_pct", "response_time_ms"],
        )
        st.plotly_chart(fig_cpu, use_container_width=True)
    with c_right:
        fig_risk = px.scatter(
            view, x="timestamp", y="risk_next_30m", color="predicted_incident",
            title="Proactive 30-Minute Incident Risk Score",
            hover_data=["server_id", "cpu_usage_pct", "memory_usage_pct"],
        )
        fig_risk.add_hline(y=risk_threshold, line_dash="dash", line_color="#06B6D4")
        st.plotly_chart(fig_risk, use_container_width=True)

    inc_counts = view[view["predicted_incident"] != "normal"]["predicted_incident"].value_counts().reset_index()
    inc_counts.columns = ["Incident Type", "Count"]
    if not inc_counts.empty:
        fig_bar = px.bar(inc_counts, x="Incident Type", y="Count", color="Incident Type", title="Detected Incident Breakdown")
        st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.subheader("Active Incident Alerts & High-Risk Telemetry")
    alerts = view[
        (view["predicted_incident"] != "normal") | (view["risk_next_30m"] >= risk_threshold)
    ][
        [
            "timestamp", "server_id", "cpu_usage_pct", "memory_usage_pct",
            "response_time_ms", "predicted_incident", "risk_next_30m", "action"
        ]
    ].sort_values("risk_next_30m", ascending=False)
    st.dataframe(alerts, use_container_width=True)