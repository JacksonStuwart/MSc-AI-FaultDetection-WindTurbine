#!/usr/bin/env python3
import os
import sys
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.anomaly_detection import EnsembleAnomalyDetector
from ml.fault_classifier import FaultClassifier
from ml.severity_estimator import SeverityEstimator
from ml.training.prepare_data import prepare_combined_training_data


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    print("=" * 60)
    print("WIND TURBINE FAULT DETECTION — MODEL TRAINING")
    print("=" * 60)

    print("\n[1/5] Preparing training data...")
    X, y, X_healthy, feature_names = prepare_combined_training_data(base_dir)
    print(f"  Total samples: {len(X)}")
    print(f"  Healthy samples: {len(X_healthy)}")
    print(f"  Features: {len(feature_names)}")
    print(f"  Feature names: {feature_names}")

    print("\n[2/5] Fitting scaler on healthy data...")
    scaler = RobustScaler()
    scaler.fit(X_healthy)
    X_scaled = scaler.transform(X)
    X_healthy_scaled = scaler.transform(X_healthy)
    joblib.dump(scaler, os.path.join(models_dir, "feature_scaler.joblib"))
    joblib.dump(feature_names, os.path.join(models_dir, "feature_names.joblib"))
    print("  Scaler saved.")

    print("\n[3/5] Training anomaly detector (Isolation Forest + One-Class SVM)...")
    anomaly_detector = EnsembleAnomalyDetector()
    anomaly_detector.fit(X_healthy_scaled, feature_names)
    anomaly_detector.save(models_dir)

    predictions, scores = anomaly_detector.predict(X_scaled)
    n_anomalies = np.sum(predictions)
    print(f"  Anomalies detected in full dataset: {n_anomalies}/{len(X)} ({n_anomalies/len(X)*100:.1f}%)")

    healthy_preds, _ = anomaly_detector.predict(X_healthy_scaled)
    false_positives = np.sum(healthy_preds)
    print(f"  False positives on healthy data: {false_positives}/{len(X_healthy)} ({false_positives/len(X_healthy)*100:.1f}%)")
    print("  Anomaly detector saved.")

    print("\n[4/5] Training fault classifier (Random Forest + Gradient Boosting)...")
    fault_classifier = FaultClassifier()
    fault_classifier.fit(X_scaled, y, feature_names)
    fault_classifier.save(models_dir)
    print("  Fault classifier saved.")

    print("\n[5/5] Training severity estimator baseline...")
    import pandas as pd
    healthy_df = pd.DataFrame(X_healthy, columns=feature_names)
    severity_estimator = SeverityEstimator()
    severity_estimator.fit_baseline(healthy_df)
    severity_estimator.save(models_dir)
    print("  Severity baseline saved.")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nModel artifacts saved to: {models_dir}/")
    for f in sorted(os.listdir(models_dir)):
        size = os.path.getsize(os.path.join(models_dir, f))
        print(f"  {f} ({size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
