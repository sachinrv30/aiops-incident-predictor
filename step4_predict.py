import joblib
import pandas as pd

# 1. Load your saved model and feature list
bundle = joblib.load("aiops_model.joblib")
model = bundle["model"]
feature_cols = bundle["features"]

# 2. Simple AIOps runbook: what to do for each incident type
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

# 3. Grab a few unseen rows from the end of cleaned_aiops.csv to simulate live data
df = pd.read_csv("cleaned_aiops.csv", low_memory=False)
test_slice = df.tail(5000)

# Pick 2 normal rows and 3 incident rows so you can see both states
sample_normal = test_slice[test_slice["incident_type"] == "normal"].head(2)
sample_incidents = test_slice[test_slice["incident_type"] != "normal"].head(3)
live_batch = pd.concat([sample_normal, sample_incidents])

# 4. Run predictions
X_live = live_batch[feature_cols]
predictions = model.predict(X_live)
probabilities = model.predict_proba(X_live).max(axis=1)

# 5. Print AIOps Alerts
print("--- Live AIOps Alert Monitor ---\n")
for (_, row), pred, conf in zip(live_batch.iterrows(), predictions, probabilities):
    status = "ALERT" if pred != "normal" else "OK"
    action = RUNBOOK.get(pred, "Escalate to SRE team.")

    print(f"[{status}] Server: {row['server_id']} | Time: {row['timestamp']}")
    print(f"   Actual: {row['incident_type']} | Predicted: {pred} ({conf * 100:.1f}% confidence)")
    print(f"   CPU: {row['cpu_usage_pct']:.1f}% | Mem: {row['memory_usage_pct']:.1f}% | Resp: {row['response_time_ms']:.0f}ms")
    print(f"   Action: {action}\n")