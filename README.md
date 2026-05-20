# WindGuard AI — Wind Turbine Fault Detection & Maintenance System

A production-ready, AI-powered fault detection and predictive maintenance web application for offshore wind turbines. Built as an MSc AI final year project at the University of Stirling in partnership with CAVU Aerospace.

The system takes raw vibration sensor data, runs it through an intelligent ML pipeline, detects anomalies, classifies fault types, estimates severity, generates diagnostic reports, and notifies field workers through a web-based task management system.

---

## System Architecture

```
Raw Vibration Signal
        |
        v
+-------------------+
| Feature Extraction |  11 time-domain + 12 frequency-domain + 6 envelope features
+-------------------+
        |
        v
+-------------------+
| Anomaly Detection  |  Ensemble: Isolation Forest + One-Class SVM + Threshold
+-------------------+
        |
        v
+-------------------+
| Fault Classifier   |  Domain Knowledge + Random Forest + Gradient Boosting
+-------------------+
        |
        v
+-------------------+
| Severity Estimator |  Z-score based degradation index (Normal/Watch/Alert/Danger/Critical)
+-------------------+
        |
        v
+-------------------+
| Diagnosis Engine   |  Knowledge-base: causes, actions, progression, urgency
+-------------------+
        |
        v
+-------------------+     +-------------------+     +-------------------+
| Office Dashboard   | --> | Task Assignment   | --> | Worker Portal     |
| (Turbine fleet,    |     | (Create, assign,  |     | (Notifications,   |
|  fault alerts,     |     |  track tasks)     |     |  task status,     |
|  analytics)        |     |                   |     |  AI diagnosis)    |
+-------------------+     +-------------------+     +-------------------+
```

## Features

### ML Pipeline (SuperModel)
- **Expanded Feature Extraction**: 29 features per signal — RMS, Peak, Kurtosis, Crest Factor, Skewness, Shape Factor, Impulse Factor, Margin Factor, Energy, Spectral Centroid, Spectral Spread, Spectral Kurtosis, Dominant Frequency, plus band-energy at BPFI/BPFO/BSF harmonics (1x, 2x, 3x) and envelope spectrum features
- **Ensemble Anomaly Detection**: Isolation Forest + One-Class SVM + statistical threshold monitoring, with learned normalization from healthy baseline data
- **Multi-class Fault Classification**: Domain-knowledge classifier using characteristic frequency ratios (BPFI=inner race, BPFO=outer race, BSF=ball fault) combined with Random Forest + Gradient Boosting ensemble
- **Severity Estimation**: 5-level scale (Normal/Watch/Alert/Danger/Critical) based on degradation index computed from z-scores against healthy baseline
- **AI Diagnosis Engine**: Knowledge-base mapping fault types to components, likely causes, recommended maintenance actions, and urgency levels

### Web Application
- **Office Dashboard**: Fleet overview with color-coded turbine status grid, real-time fault alerts, severity distribution charts, worker availability table, active task list. Auto-refreshes every 30 seconds.
- **Signal Analysis Page**: Upload CSV signal data or run demo analysis. Displays full AI diagnostic report including anomaly gauge, severity indicator, feature table, likely causes, and recommended actions. One-click task creation.
- **Worker Portal**: Mobile-friendly interface for field technicians. Shows assigned task with full AI diagnosis, status update buttons (Start Working / Mark Complete), notification feed, task history.
- **Task Management**: Create tasks from fault analyses, assign to available workers, track status (Open → Assigned → In Progress → Completed), automatic notifications.
- **Authentication**: Role-based login (office admin vs field worker) with separate dashboards.

### Datasets
- **IMS Bearing Dataset** (NASA): 4 sensors, 20 kHz sampling, 984 run-to-failure signals. Characteristic frequencies: BPFI=290.86 Hz, BPFO=231.54 Hz, BSF=137.06 Hz.
- **PRONOSTIA Bearing Dataset** (FEMTO-ST): 25.6 kHz sampling, multiple bearing tests. Characteristic frequencies: BPFI=221.6 Hz, BPFO=168.3 Hz, BSF=107.7 Hz.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train ML Models
```bash
python train_models.py
```
This trains the anomaly detector, fault classifier, and severity estimator on the IMS dataset, saves model artifacts to `models/`.

### 3. Initialize Database
```bash
python init_db.py
```
Creates the SQLite database with demo data: 6 turbines, 24 sensors, 7 workers, 30 sample analyses, and 3 maintenance tasks.

### 4. Run the Application
```bash
python run.py
```
Open http://localhost:5000 in your browser.

### Demo Accounts
| Role | Email | Password |
|------|-------|----------|
| Office Admin | admin@windguard.com | admin123 |
| Field Worker | john@windguard.com | worker123 |

---

## Project Structure

```
MSc-AI-FaultDetection-WindTurbine/
├── app/                          # Flask web application
│   ├── __init__.py               # App factory
│   ├── config.py                 # Configuration
│   ├── models.py                 # SQLAlchemy database models
│   ├── routes/
│   │   ├── api.py                # REST API endpoints
│   │   ├── auth.py               # Authentication
│   │   ├── dashboard.py          # Office dashboard
│   │   └── worker.py             # Worker portal
│   ├── services/                 # Business logic
│   ├── static/
│   │   ├── css/style.css         # Dark theme styling
│   │   └── js/
│   │       ├── dashboard.js      # Dashboard charts & auto-refresh
│   │       └── worker.js         # Worker portal notifications
│   └── templates/
│       ├── base.html             # Base layout with nav
│       ├── login.html            # Authentication
│       ├── dashboard.html        # Office dashboard
│       ├── turbine_detail.html   # Turbine detail + trends
│       ├── analysis.html         # Signal analysis + AI report
│       ├── workers.html          # Worker management
│       └── worker_portal.html    # Worker task portal
├── ml/                           # Machine learning pipeline
│   ├── feature_extraction.py     # 29-feature extraction engine
│   ├── anomaly_detection.py      # Ensemble anomaly detector
│   ├── fault_classifier.py       # Multi-class fault classifier
│   ├── severity_estimator.py     # Severity level estimation
│   ├── supermodel.py             # Unified pipeline + diagnosis engine
│   └── training/
│       └── prepare_data.py       # Data preparation with proper splits
├── models/                       # Saved model artifacts (.joblib)
├── instance/                     # SQLite database
├── data/                         # Visualization outputs
├── cavu/                         # CAVU reference materials
├── run.py                        # App entry point
├── train_models.py               # Model training script
├── init_db.py                    # Database init + seed
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/analyze` | Upload CSV signal data → full analysis result |
| POST | `/api/demo/run` | Run demo analysis on existing dataset |
| GET | `/api/turbines` | List all turbines with status |
| GET | `/api/turbines/<id>` | Turbine detail with sensors and recent analyses |
| GET | `/api/analyses` | List analyses (filters: turbine_id, severity, anomalies_only) |
| GET | `/api/analyses/<id>` | Full analysis detail |
| GET | `/api/tasks` | List tasks (filters: status, worker_id) |
| POST | `/api/tasks` | Create task from analysis |
| PUT | `/api/tasks/<id>` | Update task status or assignment |
| GET | `/api/workers` | List workers with availability |
| PUT | `/api/workers/<id>/status` | Update worker availability |
| GET | `/api/notifications/<worker_id>` | Get worker notifications |
| GET | `/api/dashboard/stats` | Dashboard statistics |

## Database Schema

- **Turbine**: id, name, location, coordinates, status, maintenance dates
- **Sensor**: id, turbine_id, name, type, location_on_turbine, sampling_frequency
- **Analysis**: id, turbine_id, sensor_id, timestamp, features (JSON), anomaly results, fault classification, severity, diagnosis report
- **Task**: id, analysis_id, turbine_id, worker assignments, status workflow, priority, timestamps, notes
- **Worker**: id, name, email, role (office_admin/field_worker), specialization, availability
- **Notification**: id, worker_id, task_id, message, type, read status

## Key Methodological Improvements

This production system fixes several issues from the original research scripts:

1. **Eliminated circular labelling**: Original code used Isolation Forest/SVM labels as ground truth for Random Forest/CNN. The new system trains anomaly detectors on known-healthy data only and uses domain-knowledge (characteristic frequency analysis) for fault classification.

2. **Proper train/test separation**: SMOTE is now applied only to training data, after the train/test split, preventing data leakage.

3. **No outlier removal**: The original IQR-based outlier removal was counterproductive for fault detection — extreme values are the fault signatures. The new pipeline preserves all data.

4. **Expanded feature set**: From 4 basic time-domain features to 29 features including frequency-domain (spectral centroid, kurtosis, band energies) and envelope analysis around bearing characteristic frequencies.

5. **Production-grade scoring**: Anomaly scores are properly normalized using z-scores against healthy baseline statistics, enabling consistent single-sample predictions.

---

## Technologies

- **Backend**: Python, Flask, SQLAlchemy, SQLite
- **ML**: scikit-learn (Isolation Forest, One-Class SVM, Random Forest, Gradient Boosting), SciPy (FFT, Hilbert transform, signal processing)
- **Frontend**: Bootstrap 5, Chart.js, Jinja2 templates
- **Signal Processing**: FFT spectrum analysis, envelope spectrum, BPFI/BPFO/BSF characteristic frequency analysis

---

---

# Original Project Reference

> The content below is the original README from the initial research phase of this project.

---

# MSc AI Final Year Project – Fault Detection in Wind Turbines

This repository contains the source code and related materials for my MSc final year dissertation project for the CAVU Aerospace at the University of Stirling.

## Project Title
**AI-Powered Fault Detection and Predictive Maintenance System for Wind Turbines**

## Description

The aim of this project is to develop a machine learning-based system capable of detecting anomalies and predicting faults in wind turbines using vibration signal data. This work is crucial for enabling predictive maintenance strategies in renewable energy infrastructure, reducing downtime, and improving energy efficiency.

The project involves:
- Signal processing and feature extraction from vibration data.
- Anomaly detection using Isolation Forest, One-Class SVM, and Local Outlier Factor.
- Fault prediction using supervised models including Random Forest and Convolutional Neural Networks.
- Comparative performance analysis with noise-added scenarios.
- Integration of models into a workflow for practical applications.

This work was supervised by faculty at the University of Stirling and is based on both simulated and real industrial datasets.

## Technologies & Tools Used

- Python
- MATLAB
- Scikit-learn
- TensorFlow / Keras
- NumPy, Pandas
- Jupyter Notebooks
- Signal Processing Techniques


## Notes

- This repository includes both Python and MATLAB code.
- Some data files may be too large to upload to GitHub.
- Research papers included are for academic reference only.

## Author

**Jackson Stuwart**
MSc Artificial Intelligence
University of Stirling
jstuwart1820@gmail.com


> *"Do what you love" — Being passionate about both fitness and intelligent systems, this project reflects my curiosity for AI applications in real-world problems.*
