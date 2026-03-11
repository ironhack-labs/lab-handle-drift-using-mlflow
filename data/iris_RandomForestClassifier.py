import os
import mlflow
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset


# Enable MLflow autologging
mlflow.autolog()

# Create monitoring output directory
os.makedirs("monitoring", exist_ok=True)


# -----------------------------
# Load dataset
# -----------------------------
iris_data = load_iris(as_frame=True)
df = iris_data.frame

X = df.drop(columns=["target"])
y = df["target"]


# -----------------------------
# Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# Train baseline model
# -----------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


# -----------------------------
# Evaluate model
# -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Baseline model accuracy:", accuracy)


# -----------------------------
# Simulate feature drift
# -----------------------------
X_drifted = X_test.copy()

X_drifted["sepal length (cm)"] += np.random.normal(
    loc=2.0,
    scale=0.3,
    size=len(X_drifted)
)

print("\nFeature drift simulation")
print("Original mean:", X_test["sepal length (cm)"].mean())
print("Drifted mean:", X_drifted["sepal length (cm)"].mean())


# -----------------------------
# Detect drift with Evidently
# -----------------------------
report = Report(metrics=[DataDriftPreset()])

report.run(
    reference_data=X_train,
    current_data=X_drifted
)

# Save report inside monitoring folder
report_path = "monitoring/drift_report.html"
report.save_html(report_path)

# Log report to MLflow
mlflow.log_artifact(report_path)

print("\nDrift report generated:", report_path)
