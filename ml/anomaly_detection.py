import numpy as np
import joblib
import os
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


class EnsembleAnomalyDetector:
    def __init__(self):
        self.isolation_forest = IsolationForest(
            n_estimators=200, contamination=0.1, random_state=42
        )
        self.ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1)
        self.feature_thresholds = {}
        self.weights = [0.5, 0.3, 0.2]

    def fit(self, X_healthy, feature_names=None):
        self.isolation_forest.fit(X_healthy)
        self.ocsvm.fit(X_healthy)
        self.fit_score_params(X_healthy)

        if feature_names is not None:
            for i, name in enumerate(feature_names):
                col = X_healthy[:, i]
                self.feature_thresholds[name] = {
                    "mean": float(np.mean(col)),
                    "std": float(np.std(col)),
                    "upper": float(np.mean(col) + 3 * np.std(col)),
                    "lower": float(np.mean(col) - 3 * np.std(col)),
                }

    def fit_score_params(self, X_healthy):
        if_raw = -self.isolation_forest.score_samples(X_healthy)
        self._if_mean = float(np.mean(if_raw))
        self._if_std = float(np.std(if_raw))

        svm_raw = -self.ocsvm.decision_function(X_healthy)
        self._svm_mean = float(np.mean(svm_raw))
        self._svm_std = float(np.std(svm_raw))

    def score(self, X):
        if_mean = getattr(self, "_if_mean", 0.43)
        if_std = getattr(self, "_if_std", 0.06)
        svm_mean = getattr(self, "_svm_mean", -1.5)
        svm_std = getattr(self, "_svm_std", 1.5)

        if_raw = -self.isolation_forest.score_samples(X)
        if_z = (if_raw - if_mean) / (if_std + 1e-10)
        if_norm = np.clip(if_z / 6.0 + 0.5, 0, 1)

        svm_raw = -self.ocsvm.decision_function(X)
        svm_z = (svm_raw - svm_mean) / (svm_std + 1e-10)
        svm_norm = np.clip(svm_z / 6.0 + 0.5, 0, 1)

        threshold_scores = np.zeros(X.shape[0])
        if self.feature_thresholds:
            feature_names = list(self.feature_thresholds.keys())
            n_feats = 0
            for i, name in enumerate(feature_names):
                if i < X.shape[1]:
                    stats = self.feature_thresholds[name]
                    if stats["std"] > 0:
                        z = np.abs(X[:, i] - stats["mean"]) / stats["std"]
                        threshold_scores += z
                        n_feats += 1
            if n_feats > 0:
                threshold_scores = threshold_scores / n_feats
            threshold_scores = np.clip((threshold_scores - 1.0) / 4.0, 0, 1)

        return (
            self.weights[0] * if_norm
            + self.weights[1] * svm_norm
            + self.weights[2] * threshold_scores
        )

    def predict(self, X, threshold=0.5):
        scores = self.score(X)
        return (scores >= threshold).astype(int), scores

    def get_threshold_violations(self, features_dict):
        violations = []
        for name, value in features_dict.items():
            if name in self.feature_thresholds:
                stats = self.feature_thresholds[name]
                if value > stats["upper"] or value < stats["lower"]:
                    violations.append({
                        "feature": name,
                        "value": value,
                        "upper": stats["upper"],
                        "lower": stats["lower"],
                        "z_score": abs(value - stats["mean"]) / (stats["std"] + 1e-10),
                    })
        return violations

    def save(self, dir_path):
        os.makedirs(dir_path, exist_ok=True)
        joblib.dump(self.isolation_forest, os.path.join(dir_path, "isolation_forest.joblib"))
        joblib.dump(self.ocsvm, os.path.join(dir_path, "ocsvm.joblib"))
        joblib.dump(self.feature_thresholds, os.path.join(dir_path, "thresholds.joblib"))
        joblib.dump(self.weights, os.path.join(dir_path, "ensemble_weights.joblib"))
        joblib.dump({
            "if_mean": getattr(self, "_if_mean", 0),
            "if_std": getattr(self, "_if_std", 1),
            "svm_mean": getattr(self, "_svm_mean", 0),
            "svm_std": getattr(self, "_svm_std", 1),
        }, os.path.join(dir_path, "score_params.joblib"))

    def load(self, dir_path):
        self.isolation_forest = joblib.load(os.path.join(dir_path, "isolation_forest.joblib"))
        self.ocsvm = joblib.load(os.path.join(dir_path, "ocsvm.joblib"))
        self.feature_thresholds = joblib.load(os.path.join(dir_path, "thresholds.joblib"))
        self.weights = joblib.load(os.path.join(dir_path, "ensemble_weights.joblib"))
        params_path = os.path.join(dir_path, "score_params.joblib")
        if os.path.exists(params_path):
            params = joblib.load(params_path)
            self._if_mean = params["if_mean"]
            self._if_std = params["if_std"]
            self._svm_mean = params["svm_mean"]
            self._svm_std = params["svm_std"]
