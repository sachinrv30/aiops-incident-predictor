import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Page setup
st.set_page_config(page_title="My AIOps Dashboard", layout="wide")
st.title("AIOps Server Monitoring & Incident Dashboard")

# 1. Load model and recent telemetry data (cached so it stays fast)
@st.cache_resource
def load_model():
    return joblib.load("aiops_model.joblib")

@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_aiops.csv", low_memory=False).tail(2000).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df

bundle = load_model()
model = bundle["model"]
feature_cols = bundle["features"]
df = load_data()

# 2. Run predictions on the telemetry data
df["predicted_incident"] = model.predict(df[feature_cols])

RUNBOOK = {
    "normal": "System healthy.",
    "high_cpu": "Check top CPU processes & scale out.",
    "memory_leak": "Capture memory dump & restart pod.",
    "database_bottleneck": "Inspect slow queries & DB locks.",
    "disk_overload": "Clear old logs & expand storage.",
    "network_congestion": "Check packet loss & throttle traffic.",
    "traffic_overload": "Enable rate limiting & autoscale.",
    "kubernetes_pod_failure": "Check kubectl logs & roll back deploy.",
    "application_crash": "Inspect ERROR logs & restart service.",
}
df["action"] = df["predicted_incident"].map(RUNBOOK).fillna("Escalate to SRE.")

# 3. Sidebar filter
servers = sorted(df["server_id"].dropna().unique().tolist())
selected_server = st.sidebar.selectbox("Filter by Server", ["All Servers"] + servers)

view = df if selected_server == "All Servers" else df[df["server_id"] == selected_server]

# 4. Top KPI Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Samples", f"{len(view):,}")
c2.metric("Detected Incidents", f"{(view['predicted_incident'] != 'normal').sum():,}")
c3.metric("Avg CPU Usage", f"{view['cpu_usage_pct'].mean():.1f}%")
c4.metric("Avg Response Time", f"{view['response_time_ms'].mean():.0f} ms")

# 5. Interactive Chart: CPU Usage colored by Predicted Incident
fig = px.scatter(
    view,
    x="timestamp",
    y="cpu_usage_pct",
    color="predicted_incident",
    title="CPU Utilization & Detected Incidents",
    hover_data=["server_id", "memory_usage_pct", "response_time_ms", "action"],
)
st.plotly_chart(fig, use_container_width=True)

# 6. Active Alerts Table
st.subheader("Active Incident Alerts")
alerts = view[view["predicted_incident"] != "normal"][
    ["timestamp", "server_id", "cpu_usage_pct", "memory_usage_pct", "response_time_ms", "predicted_incident", "action"]
].sort_values("timestamp", ascending=False)

st.dataframe(alerts, use_container_width=True)