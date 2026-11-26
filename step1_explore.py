import pandas as pd

# Load the CSV file
df = pd.read_csv("aiops_enterprise_dataset.csv", low_memory=False)

print("Rows and Columns:", df.shape)
print("Duplicate rows:", df.duplicated().sum())
print("Total missing cells:", df.isna().sum().sum())
print("\nIncident counts:")
print(df["incident_type"].value_counts())