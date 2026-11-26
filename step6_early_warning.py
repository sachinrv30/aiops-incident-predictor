import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

# 1. Load cleaned data and parse timestamps
print("Loading cleaned_aiops.csv...")
df = pd.read_csv("cleaned_aiops.csv", low_memory=False)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

# 2. Keep ONLY currently normal rows that have a valid future label
early_df = df[(df["is_anomaly"] == 0) & (df["incident_next_30m"].notna())].copy()
print(f"Rows eligible for early warning: {len(early_df):,}")

# 3. Pick input features (exclude all 4 target labels, IDs, and text columns)
ignore_cols = [
    "timestamp", "record_id", "server_id", "log_message",
    "region", "environment", "os", "service", "instance_type", "log_level", "http_status_code",
    "incident_type", "is_anomaly", "incident_severity", "incident_next_30m"
]
feature_cols = [c for c in early_df.columns if c not in ignore_cols]

# 4. Chronological 80/20 split WITH a 30-minute buffer gap
split_time = early_df["timestamp"].quantile(0.80)
gap = pd.Timedelta(minutes=30)

train_df = early_df[early_df["timestamp"] <= split_time]
test_df = early_df[early_df["timestamp"] > (split_time + gap)]

X_train, y_train = train_df[feature_cols], train_df["incident_next_30m"].astype(int)
X_test, y_test = test_df[feature_cols], test_df["incident_next_30m"].astype(int)

print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")

# 5. Train Gradient Boosting (handles missing numeric values natively and runs fast)
print("Training Early Warning model...")
model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.05,
    random_state=42
)
model.fit(X_train, y_train)

# 6. Evaluate with Precision-Recall AUC (PR-AUC)
probs = model.predict_proba(X_test)[:, 1]
pr_auc = average_precision_score(y_test, probs)
baseline_pr_auc = y_test.mean()  # Random guessing baseline = rate of positive events

print("\n--- 30-Minute Early Warning Results ---")
print(f"Baseline PR-AUC (random): {baseline_pr_auc:.4f}")
print(f"Model PR-AUC:             {pr_auc:.4f}")

# 7. Show the top 5 highest-risk "currently normal" servers in the test set
preview = test_df[["timestamp", "server_id", "cpu_usage_pct", "memory_usage_pct"]].copy()
preview["risk_next_30m"] = probs
preview["actual_incident_30m"] = y_test.values

print("\nTop 5 Early Warnings (Servers currently normal, high risk of failing soon):")
print(preview.sort_values("risk_next_30m", ascending=False).head(5).to_string(index=False))

# 8. Save the early-warning model
joblib.dump({"model": model, "features": feature_cols}, "early_warning_model.joblib")
print("\nSaved model to early_warning_model.joblib")