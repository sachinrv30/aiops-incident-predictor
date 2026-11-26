import numpy as np
import pandas as pd

# 1. Load raw data
print("Loading raw dataset...")
df = pd.read_csv("aiops_enterprise_dataset.csv", low_memory=False)
print("Original shape:", df.shape)

# 2. Remove exact duplicate rows
df = df.drop_duplicates().copy()
print("After removing duplicates:", df.shape)

# 3. Fix timestamps and sort oldest -> newest
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

# 4. Clean text/category columns
cat_cols = ["region", "environment", "os", "service", "instance_type", "log_level", "http_status_code"]
bad_tokens = {"nan", "none", "null", "unknown", "not_recorded", "--", ""}

for col in cat_cols:
    df[col] = df[col].astype("string").str.strip().str.lower()
    df.loc[df[col].isin(bad_tokens), col] = pd.NA

# 5. Convert numeric columns & clear impossible values
target_cols = ["incident_type", "is_anomaly", "incident_severity", "incident_next_30m"]
id_cols = ["timestamp", "record_id", "server_id", "log_message"]
num_cols = [c for c in df.columns if c not in cat_cols + target_cols + id_cols]

for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Percentages must be between 0 and 100
for col in [c for c in num_cols if c.endswith("_pct")]:
    df.loc[(df[col] < 0) | (df[col] > 100), col] = np.nan

# Counts and latencies cannot be negative
for col in [c for c in num_cols if not c.endswith("_pct") and c != "cpu_temp_c"]:
    df.loc[df[col] < 0, col] = np.nan

# 6. Save the cleaned dataset
df.to_csv("cleaned_aiops.csv", index=False)
print("Done! Saved cleaned_aiops.csv with shape:", df.shape)