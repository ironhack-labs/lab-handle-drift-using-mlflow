import os
import numpy as np

import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Evidently 0.7.x imports
from evidently import Report
from evidently.presets import DataDriftPreset


def main():
    mlflow.set_experiment("Iris-Feature-Drift-Lab")
    mlflow.sklearn.autolog(log_models=True)

    with mlflow.start_run(run_name="iris_rf_with_evidently_drift"):
        # -----------------------------
        # Step 1: Load data & train
        # -----------------------------
        iris_data = load_iris(as_frame=True)
        df = iris_data.frame

        X = df.drop(columns=["target"])
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)

        # -----------------------------
        # Step 2: Simulate drift
        # -----------------------------
        X_drifted = X_test.copy()
        X_drifted["sepal length (cm)"] = X_drifted["sepal length (cm)"] + np.random.normal(
            loc=2.0, scale=0.3, size=len(X_drifted)
        )

        # -----------------------------
        # Step 3: Evidently drift report
        # -----------------------------
        report = Report([DataDriftPreset()])
        snapshot = report.run(current_data=X_drifted, reference_data=X_train)

        os.makedirs("artifacts", exist_ok=True)
        report_path = os.path.join("artifacts", "drift_report.html")

        # In Evidently 0.7.x, save HTML from the *snapshot* object
        snapshot.save_html(report_path)

        # Optional: log a simple numeric drift summary to MLflow (if available)
        try:
            d = snapshot.dict()
            # This location can vary; keep it best-effort (won’t fail the lab)
            # If present, log any top-level drift share fields we can find.
            def find_share(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if k in ("share_of_drifted_columns", "share_drifted_columns"):
                            return v
                        res = find_share(v)
                        if res is not None:
                            return res
                elif isinstance(obj, list):
                    for it in obj:
                        res = find_share(it)
                        if res is not None:
                            return res
                return None

            share = find_share(d)
            if share is not None:
                mlflow.log_metric("share_of_drifted_columns", float(share))
        except Exception:
            pass

        # -----------------------------
        # Step 4: Log artifact to MLflow
        # -----------------------------
        mlflow.log_artifact(report_path, artifact_path="drift_reports")
        mlflow.set_tag("project", "iris_feature_drift_monitoring")

        print("✅ Done. Drift report saved + logged to MLflow.")
        print(f"📄 {report_path}")


if __name__ == "__main__":
    main()