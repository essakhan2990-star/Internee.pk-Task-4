import pandas as pd
from sklearn.ensemble import IsolationForest

# Sample internship application data
data = {
    "Application_ID": [1, 2, 3, 4, 5, 6, 7, 8],
    "Submission_Time_Minutes": [5, 7, 6, 8, 3, 120, 4, 2],
    "Duplicate_Count": [0, 0, 1, 0, 0, 5, 0, 4],
    "Data_Inconsistency": [0, 0, 0, 1, 0, 4, 0, 5]
}

df = pd.DataFrame(data)

# Features for anomaly detection
X = df[["Submission_Time_Minutes",
        "Duplicate_Count",
        "Data_Inconsistency"]]

# Isolation Forest Model
model = IsolationForest(
    contamination=0.25,
    random_state=42
)

df["Anomaly"] = model.fit_predict(X)

# Convert labels
df["Status"] = df["Anomaly"].apply(
    lambda x: "Suspicious" if x == -1 else "Normal"
)

print("\nInternship Application Analysis\n")
print(df)

# Alerts
print("\nAlerts:")
for _, row in df.iterrows():
    if row["Status"] == "Suspicious":
        print(
            f"ALERT: Application {row['Application_ID']} is suspicious!"
        )
