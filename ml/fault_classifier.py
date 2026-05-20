import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

FAULT_TYPES = {
    0: "Normal",
    1: "Inner Race Fault",
    2: "Outer Race Fault",
    3: "Ball/Rolling Element Fault",
    4: "Cage Fault",
    5: "Misalignment",
    6: "Imbalance",
    7: "Looseness",
}

FAULT_LABELS = {v: k for k, v in FAULT_TYPES.items()}


class DomainKnowledgeClassifier:
    def classify(self, features):
        bpfi_energy = sum(
            features.get(f"bpfi_{h}x_energy", 0) + features.get(f"env_bpfi_{h}x", 0)
            for h in range(1, 4)
        )
        bpfo_energy = sum(
            features.get(f"bpfo_{h}x_energy", 0) + features.get(f"env_bpfo_{h}x", 0)
            for h in range(1, 4)
        )
        bsf_energy = sum(
            features.get(f"bsf_{h}x_energy", 0) + features.get(f"env_bsf_{h}x", 0)
            for h in range(1, 4)
        )
        total = bpfi_energy + bpfo_energy + bsf_energy + 1e-10

        ratios = {
            "Inner Race Fault": bpfi_energy / total,
            "Outer Race Fault": bpfo_energy / total,
            "Ball/Rolling Element Fault": bsf_energy / total,
        }

        dominant = max(ratios, key=ratios.get)
        confidence = ratios[dominant]

        kurtosis = features.get("kurtosis", 0)
        crest = features.get("crest_factor", 0)

        if kurtosis > 6 and crest > 5:
            confidence = min(confidence + 0.15, 1.0)

        if confidence < 0.4:
            rms = features.get("rms", 0)
            if rms > 0 and kurtosis < 3 and crest < 4:
                return "Normal", 0.8
            return "Normal", 0.5

        return dominant, float(confidence)


class FaultClassifier:
    def __init__(self):
        self.rf = RandomForestClassifier(
            n_estimators=200, max_depth=20, random_state=42, class_weight="balanced"
        )
        self.gb = GradientBoostingClassifier(
            n_estimators=100, max_depth=5, random_state=42
        )
        self.domain_classifier = DomainKnowledgeClassifier()
        self.feature_names = None
        self.is_trained = False

    def fit(self, X, y, feature_names=None):
        self.feature_names = feature_names

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        self.rf.fit(X_train_res, y_train_res)
        self.gb.fit(X_train_res, y_train_res)
        self.is_trained = True

        y_pred = self.predict_classes(X_val)
        from sklearn.metrics import classification_report
        print("Fault Classifier Validation Report:")
        print(classification_report(y_val, y_pred, zero_division=0))

    def predict_proba(self, X):
        rf_proba = self.rf.predict_proba(X)
        gb_proba = self.gb.predict_proba(X)
        return 0.6 * rf_proba + 0.4 * gb_proba

    def predict_classes(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def predict(self, features_dict, features_array=None):
        dk_fault, dk_confidence = self.domain_classifier.classify(features_dict)

        if self.is_trained and features_array is not None:
            if features_array.ndim == 1:
                features_array = features_array.reshape(1, -1)
            proba = self.predict_proba(features_array)
            ml_class = int(np.argmax(proba[0]))
            ml_fault = FAULT_TYPES.get(ml_class, "Normal")
            ml_confidence = float(proba[0][ml_class])

            if dk_confidence > 0.55:
                return dk_fault, dk_confidence, dict(zip(
                    [FAULT_TYPES[i] for i in range(len(proba[0]))], proba[0].tolist()
                ))
            return ml_fault, ml_confidence, dict(zip(
                [FAULT_TYPES[i] for i in range(len(proba[0]))], proba[0].tolist()
            ))

        return dk_fault, dk_confidence, {}

    def save(self, dir_path):
        os.makedirs(dir_path, exist_ok=True)
        joblib.dump(self.rf, os.path.join(dir_path, "rf_classifier.joblib"))
        joblib.dump(self.gb, os.path.join(dir_path, "gb_classifier.joblib"))
        joblib.dump(self.feature_names, os.path.join(dir_path, "feature_names.joblib"))

    def load(self, dir_path):
        self.rf = joblib.load(os.path.join(dir_path, "rf_classifier.joblib"))
        self.gb = joblib.load(os.path.join(dir_path, "gb_classifier.joblib"))
        self.feature_names = joblib.load(os.path.join(dir_path, "feature_names.joblib"))
        self.is_trained = True
