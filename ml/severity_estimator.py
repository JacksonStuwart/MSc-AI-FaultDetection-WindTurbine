import numpy as np
import joblib
import os


SEVERITY_LEVELS = {
    0: ("Normal", "#28a745"),
    1: ("Watch", "#ffc107"),
    2: ("Alert", "#fd7e14"),
    3: ("Danger", "#dc3545"),
    4: ("Critical", "#721c24"),
}

SEVERITY_THRESHOLDS = [2.0, 3.5, 5.0, 8.0]


class SeverityEstimator:
    def __init__(self):
        self.baseline = {}
        self.thresholds = SEVERITY_THRESHOLDS

    def fit_baseline(self, features_df):
        for col in features_df.columns:
            self.baseline[col] = {
                "mean": float(features_df[col].mean()),
                "std": float(features_df[col].std()),
            }

    def compute_degradation_index(self, features):
        key_features = ["rms", "kurtosis", "crest_factor", "peak"]
        z_scores = []
        for feat in key_features:
            if feat in features and feat in self.baseline:
                mean = self.baseline[feat]["mean"]
                std = self.baseline[feat]["std"]
                if std > 0:
                    z_scores.append(abs(features[feat] - mean) / std)

        return max(z_scores) if z_scores else 0.0

    def estimate(self, features, anomaly_score=0.0):
        deg_idx = self.compute_degradation_index(features)

        combined = 0.7 * deg_idx + 0.3 * (anomaly_score * 10)

        if combined < self.thresholds[0]:
            level = 0
        elif combined < self.thresholds[1]:
            level = 1
        elif combined < self.thresholds[2]:
            level = 2
        elif combined < self.thresholds[3]:
            level = 3
        else:
            level = 4

        label, color = SEVERITY_LEVELS[level]
        score = min(combined / 10.0 * 100, 100)

        urgency_map = {0: "routine", 1: "routine", 2: "soon", 3: "urgent", 4: "immediate"}

        return {
            "level": level,
            "label": label,
            "color": color,
            "score": round(score, 1),
            "degradation_index": round(deg_idx, 3),
            "urgency": urgency_map[level],
        }

    def save(self, dir_path):
        os.makedirs(dir_path, exist_ok=True)
        joblib.dump(self.baseline, os.path.join(dir_path, "severity_baseline.joblib"))

    def load(self, dir_path):
        self.baseline = joblib.load(os.path.join(dir_path, "severity_baseline.joblib"))
