import numpy as np
import os
import joblib
from ml.feature_extraction import extract_all_features, extract_features_from_csv_row
from ml.anomaly_detection import EnsembleAnomalyDetector
from ml.fault_classifier import FaultClassifier
from ml.severity_estimator import SeverityEstimator


class SuperModel:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.anomaly_detector = EnsembleAnomalyDetector()
        self.fault_classifier = FaultClassifier()
        self.severity_estimator = SeverityEstimator()
        self.scaler = None
        self.feature_names = None
        self.is_loaded = False

    def load(self):
        if os.path.exists(os.path.join(self.models_dir, "isolation_forest.joblib")):
            self.anomaly_detector.load(self.models_dir)
            self.fault_classifier.load(self.models_dir)
            self.severity_estimator.load(self.models_dir)
            self.scaler = joblib.load(os.path.join(self.models_dir, "feature_scaler.joblib"))
            self.feature_names = joblib.load(os.path.join(self.models_dir, "feature_names.joblib"))
            self.is_loaded = True
            return True
        return False

    def analyze_signal(self, signal, fs, dataset="IMS"):
        features = extract_all_features(signal, fs, dataset)
        return self._analyze_features(features)

    def analyze_csv_features(self, row_features):
        if self.is_loaded and self.feature_names:
            has_training_cols = any(name in row_features for name in self.feature_names)
            if has_training_cols:
                feat_array = np.array([[float(row_features.get(name, 0.0)) for name in self.feature_names]])
                feat_scaled = self.scaler.transform(feat_array)

                features = {name: float(row_features.get(name, 0.0)) for name in self.feature_names}
                basic = extract_features_from_csv_row(row_features)
                features.update(basic)

                return self._analyze_from_array(features, feat_scaled)

        features = extract_features_from_csv_row(row_features)
        return self._analyze_features(features)

    def _analyze_from_array(self, features, feat_scaled):
        is_anomaly, anomaly_scores = self.anomaly_detector.predict(feat_scaled)
        anomaly_score = float(anomaly_scores[0])
        is_anomalous = bool(is_anomaly[0])

        violations = self.anomaly_detector.get_threshold_violations(features)

        if is_anomalous:
            fault_type, fault_confidence, probabilities = self.fault_classifier.predict(
                features, feat_scaled[0]
            )
        else:
            fault_type = "Normal"
            fault_confidence = 1.0 - anomaly_score
            probabilities = {"Normal": 1.0 - anomaly_score}

        severity = self.severity_estimator.estimate(features, anomaly_score)

        diagnosis = generate_diagnosis(
            fault_type=fault_type,
            severity=severity,
            confidence=fault_confidence,
            features=features,
            violations=violations,
        )

        return {
            "features": {k: round(v, 6) if isinstance(v, float) else v for k, v in features.items()},
            "anomaly": {
                "is_anomalous": is_anomalous,
                "score": round(anomaly_score, 4),
                "threshold_violations": violations,
            },
            "fault": {
                "type": fault_type,
                "confidence": round(fault_confidence, 4),
                "probabilities": probabilities,
            },
            "severity": severity,
            "diagnosis": diagnosis,
        }

    def _analyze_features(self, features):
        if self.is_loaded and self.feature_names:
            feat_array = np.array([[features.get(name, 0.0) for name in self.feature_names]])
            feat_scaled = self.scaler.transform(feat_array)
        else:
            feat_values = list(features.values())
            feat_array = np.array([feat_values])
            feat_scaled = feat_array

        is_anomaly, anomaly_scores = self.anomaly_detector.predict(feat_scaled)
        anomaly_score = float(anomaly_scores[0])
        is_anomalous = bool(is_anomaly[0])

        violations = self.anomaly_detector.get_threshold_violations(features)

        if is_anomalous:
            fault_type, fault_confidence, probabilities = self.fault_classifier.predict(
                features, feat_scaled[0] if self.is_loaded else None
            )
        else:
            fault_type = "Normal"
            fault_confidence = 1.0 - anomaly_score
            probabilities = {"Normal": 1.0 - anomaly_score}

        severity = self.severity_estimator.estimate(features, anomaly_score)

        diagnosis = generate_diagnosis(
            fault_type=fault_type,
            severity=severity,
            confidence=fault_confidence,
            features=features,
            violations=violations,
        )

        return {
            "features": features,
            "anomaly": {
                "is_anomalous": is_anomalous,
                "score": round(anomaly_score, 4),
                "threshold_violations": violations,
            },
            "fault": {
                "type": fault_type,
                "confidence": round(fault_confidence, 4),
                "probabilities": probabilities,
            },
            "severity": severity,
            "diagnosis": diagnosis,
        }


FAULT_KNOWLEDGE = {
    "Inner Race Fault": {
        "component": "Bearing Inner Race",
        "likely_causes": [
            "Fatigue spalling from cyclic loading",
            "Inadequate lubrication causing metal-to-metal contact",
            "Contamination ingress (particles/moisture) in lubricant",
            "Excessive preload or shaft misalignment",
        ],
        "recommended_actions": [
            "Schedule bearing replacement within 2 weeks",
            "Increase monitoring frequency to daily",
            "Check lubrication system for blockages or degradation",
            "Inspect seal integrity and shaft alignment",
        ],
        "progression": "Inner race faults progress rapidly. Expect 2-4 weeks from first detection to failure if unchecked.",
    },
    "Outer Race Fault": {
        "component": "Bearing Outer Race",
        "likely_causes": [
            "Static overload or improper bearing installation",
            "Housing bore out-of-round causing localized stress",
            "Corrosion from moisture ingress through damaged seals",
            "Electrical erosion (fluting) from stray shaft currents",
        ],
        "recommended_actions": [
            "Inspect housing bore for damage and roundness",
            "Check sealing system for moisture ingress",
            "Install shaft grounding brush if electrical erosion suspected",
            "Schedule bearing and housing inspection",
        ],
        "progression": "Outer race faults are typically slower to progress than inner race. Monitor closely for 4-6 weeks.",
    },
    "Ball/Rolling Element Fault": {
        "component": "Rolling Elements (Balls/Rollers)",
        "likely_causes": [
            "Surface fatigue from prolonged high contact stress",
            "Lubricant film breakdown under high temperature operation",
            "Material inclusion or manufacturing defect in rolling element",
            "Skidding damage from inadequate preload",
        ],
        "recommended_actions": [
            "Schedule bearing replacement at next maintenance window",
            "Review operating temperature history for overheating",
            "Inspect for signs of lubricant degradation or contamination",
            "Verify bearing preload meets OEM specifications",
        ],
        "progression": "Ball defects can accelerate rapidly once surface spalling begins. Plan replacement within 3 weeks.",
    },
    "Cage Fault": {
        "component": "Bearing Cage/Retainer",
        "likely_causes": [
            "Cage wear from inadequate lubrication",
            "Excessive vibration causing cage fatigue cracking",
            "Improper bearing installation or handling damage",
            "Operating speed exceeding bearing rating",
        ],
        "recommended_actions": [
            "Immediate bearing replacement recommended",
            "Inspect adjacent components for secondary damage",
            "Review lubrication regime and lubricant compatibility",
            "Check for excessive vibration sources in drivetrain",
        ],
        "progression": "Cage failures are unpredictable and can lead to catastrophic bearing seizure. Treat as urgent.",
    },
    "Misalignment": {
        "component": "Shaft/Coupling Assembly",
        "likely_causes": [
            "Thermal expansion causing shaft centerline shift",
            "Foundation settlement or structural movement",
            "Improper coupling installation or worn coupling elements",
            "Soft foot condition at machine base",
        ],
        "recommended_actions": [
            "Perform laser shaft alignment check",
            "Inspect coupling elements for wear or damage",
            "Check and correct soft foot conditions",
            "Review thermal growth compensation settings",
        ],
        "progression": "Misalignment causes accelerated bearing wear. Correct within 1-2 weeks to prevent bearing damage.",
    },
    "Imbalance": {
        "component": "Rotor/Blade Assembly",
        "likely_causes": [
            "Ice accumulation on turbine blades",
            "Blade erosion or damage from debris impact",
            "Loss of balance weight or mass redistribution",
            "Manufacturing defect in rotor assembly",
        ],
        "recommended_actions": [
            "Visual inspection of blades for damage or ice",
            "Perform field balancing if accessible",
            "Check blade pitch mechanism for proper operation",
            "Schedule detailed blade inspection at next maintenance",
        ],
        "progression": "Imbalance increases bearing loads proportionally. Correct within 2-4 weeks.",
    },
    "Looseness": {
        "component": "Structural/Mounting Assembly",
        "likely_causes": [
            "Foundation bolt loosening from vibration fatigue",
            "Bearing housing fit degradation (spinning outer race)",
            "Cracked or damaged mounting structure",
            "Worn or failed anti-vibration mounts",
        ],
        "recommended_actions": [
            "Torque-check all foundation and mounting bolts",
            "Inspect bearing housing for fretting or wear marks",
            "Check structural integrity of tower and nacelle mounts",
            "Review vibration trends for progressive looseness pattern",
        ],
        "progression": "Looseness tends to worsen progressively. Address within 1-2 weeks to prevent cascading damage.",
    },
    "Normal": {
        "component": "No specific component",
        "likely_causes": [],
        "recommended_actions": ["Continue standard monitoring schedule"],
        "progression": "System operating within normal parameters.",
    },
}


def generate_diagnosis(fault_type, severity, confidence, features, violations):
    knowledge = FAULT_KNOWLEDGE.get(fault_type, FAULT_KNOWLEDGE["Normal"])

    if fault_type == "Normal":
        summary = (
            f"All vibration parameters are within normal operating limits. "
            f"System health score: {100 - severity['score']:.0f}/100. "
            f"No maintenance action required at this time."
        )
    else:
        summary = (
            f"Detected {fault_type} on {knowledge['component']}. "
            f"Severity: {severity['label']} (degradation index: {severity['degradation_index']:.2f}). "
            f"Detection confidence: {confidence:.1%}. "
            f"Urgency: {severity['urgency'].upper()}. "
        )
        if violations:
            violated_names = [v["feature"] for v in violations[:3]]
            summary += f"Key threshold violations: {', '.join(violated_names)}. "
        summary += (
            f"Key readings — RMS: {features.get('rms', 0):.4f}, "
            f"Kurtosis: {features.get('kurtosis', 0):.4f}, "
            f"Crest Factor: {features.get('crest_factor', 0):.4f}."
        )

    return {
        "summary": summary,
        "component": knowledge["component"],
        "likely_causes": knowledge["likely_causes"],
        "recommended_actions": knowledge["recommended_actions"],
        "progression": knowledge["progression"],
        "urgency": severity["urgency"],
    }
