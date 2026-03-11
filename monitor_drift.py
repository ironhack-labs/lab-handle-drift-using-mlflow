import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset


# load reference data
iris = load_iris(as_frame=True)
df = iris.frame

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# simulate new production data
X_current = X_test.copy()

X_current["sepal length (cm)"] += np.random.normal(
    loc=2.0,
    scale=0.3,
    size=len(X_current)
)

# run drift detection
report = Report(metrics=[DataDriftPreset()])

report.run(
    reference_data=X_train,
    current_data=X_current
)

report.save_html("monitoring/drift_report.html")

print("Drift analysis completed")

# Add Drift Alert Logic
result = report.as_dict()

drifted_features = result["metrics"][0]["result"]["number_of_drifted_columns"]
total_features = result["metrics"][0]["result"]["number_of_columns"]

drift_ratio = drifted_features / total_features

print("Drift ratio:", drift_ratio)

if drift_ratio > 0.3:
    print("🚨 ALERT: Significant feature drift detected!")

# Trigger Retraining Automatically, baby!
import subprocess

if drift_ratio > 0.3:
    print("Starting retraining pipeline...")

    subprocess.run(
        ["python", "data/iris_RandomForestClassifier.py"]
    )