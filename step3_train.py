import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

# 1. Load the cleaned dataset
print("Loading cleaned_aiops.csv...")
df = pd.read_csv("cleaned_aiops.csv", low_memory=False)

# 2. Pick our input features (X) and target label (y)
# Exclude all 4 target labels, IDs, and text columns for this first model
ignore_cols = [
    "timestamp", "record_id", "server_id", "log_message",
    "region", "environment", "os", "service", "instance_type", "log_level", "http_status_code",
    "incident_type", "is_anomaly", "incident_severity", "incident_next_30m"
]
feature_cols = [c for c in df.columns if c not in ignore_cols]

X = df[feature_cols]
y = df["incident_type"].astype(str)

# 3. Chronological 80/20 split (train on past, test on future)
split_idx = int(len(df) * 0.80)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Training on {len(X_train):,} rows | Testing on {len(X_test):,} rows")

# 4. Build a Pipeline: fill missing numbers -> train Random Forest
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("rf", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training Random Forest model (this may take ~15-30 seconds)...")
model.fit(X_train, y_train)

# 5. Evaluate on the unseen future test data
y_pred = model.predict(X_test)

print("\n--- Model Results ---")
print(f"Macro F1 Score: {f1_score(y_test, y_pred, average='macro'):.4f}\n")
print(classification_report(y_test, y_pred))

# 6. Save the trained model so we can reuse it later
joblib.dump({"model": model, "features": feature_cols}, "aiops_model.joblib")
print("Saved trained model to aiops_model.joblib")