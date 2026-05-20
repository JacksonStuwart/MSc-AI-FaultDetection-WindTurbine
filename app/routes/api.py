import json
import os
import io
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Blueprint, request, jsonify
from app.models import Turbine, Sensor, Analysis, Task, Worker, Notification
from app import db

api_bp = Blueprint("api", __name__, url_prefix="/api")

_supermodel = None


def get_supermodel():
    global _supermodel
    if _supermodel is None:
        from ml.supermodel import SuperModel
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, "models")
        if not os.path.exists(os.path.join(models_dir, "isolation_forest.joblib")):
            models_dir = "models"
        _supermodel = SuperModel(models_dir=models_dir)
        _supermodel.load()
    return _supermodel


@api_bp.route("/analyze", methods=["POST"])
def analyze():
    model = get_supermodel()

    if "file" in request.files:
        file = request.files["file"]
        content = file.read().decode("utf-8")
        df = pd.read_csv(io.StringIO(content))

        results = []
        for _, row in df.head(10).iterrows():
            result = model.analyze_csv_features(row.to_dict())
            results.append(result)

        if results:
            worst = max(results, key=lambda r: r["anomaly"]["score"])
            return jsonify(worst)
        return jsonify({"error": "No data to analyze"}), 400

    data = request.get_json()
    if data and "signal" in data:
        signal = np.array(data["signal"])
        fs = data.get("sampling_rate", 20000)
        dataset = data.get("dataset", "IMS")
        result = model.analyze_signal(signal, fs, dataset)
        return jsonify(result)

    return jsonify({"error": "Provide a CSV file or JSON signal data"}), 400


@api_bp.route("/demo/run", methods=["POST"])
def demo_analysis():
    model = get_supermodel()
    turbine_id = request.json.get("turbine_id", 1) if request.is_json else 1

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "extracted_features.csv")
    if not os.path.exists(csv_path):
        csv_path = "extracted_features.csv"
    df = pd.read_csv(csv_path)

    sample_idx = np.random.randint(int(len(df) * 0.7), len(df))
    row = df.iloc[sample_idx]
    result = model.analyze_csv_features(row.to_dict())

    analysis = Analysis(
        turbine_id=turbine_id,
        timestamp=datetime.utcnow(),
        features_json=json.dumps(result["features"]),
        is_anomaly=result["anomaly"]["is_anomalous"],
        anomaly_score=result["anomaly"]["score"],
        fault_type=result["fault"]["type"],
        fault_confidence=result["fault"]["confidence"],
        severity_level=result["severity"]["label"],
        severity_score=result["severity"]["score"],
        diagnosis_summary=result["diagnosis"]["summary"],
        likely_causes=json.dumps(result["diagnosis"]["likely_causes"]),
        recommended_actions=json.dumps(result["diagnosis"]["recommended_actions"]),
        urgency=result["diagnosis"]["urgency"],
    )
    db.session.add(analysis)

    turbine = db.session.get(Turbine, turbine_id)
    if turbine and result["anomaly"]["is_anomalous"]:
        turbine.status = result["severity"]["label"]

    db.session.commit()

    result["analysis_id"] = analysis.id
    return jsonify(result)


@api_bp.route("/turbines", methods=["GET"])
def list_turbines():
    turbines = Turbine.query.all()
    return jsonify([t.to_dict() for t in turbines])


@api_bp.route("/turbines/<int:turbine_id>", methods=["GET"])
def get_turbine(turbine_id):
    turbine = db.session.get(Turbine, turbine_id)
    if not turbine:
        return jsonify({"error": "Not found"}), 404
    data = turbine.to_dict()
    data["sensors"] = [s.to_dict() for s in turbine.sensors.all()]
    data["recent_analyses"] = [a.to_dict() for a in turbine.analyses.limit(20).all()]
    return jsonify(data)


@api_bp.route("/analyses", methods=["GET"])
def list_analyses():
    query = Analysis.query.order_by(Analysis.timestamp.desc())

    turbine_id = request.args.get("turbine_id", type=int)
    if turbine_id:
        query = query.filter_by(turbine_id=turbine_id)

    severity = request.args.get("severity")
    if severity:
        query = query.filter_by(severity_level=severity)

    anomalies_only = request.args.get("anomalies_only")
    if anomalies_only == "true":
        query = query.filter_by(is_anomaly=True)

    analyses = query.limit(50).all()
    return jsonify([a.to_dict() for a in analyses])


@api_bp.route("/analyses/<int:analysis_id>", methods=["GET"])
def get_analysis(analysis_id):
    analysis = db.session.get(Analysis, analysis_id)
    if not analysis:
        return jsonify({"error": "Not found"}), 404
    return jsonify(analysis.to_dict())


@api_bp.route("/tasks", methods=["GET"])
def list_tasks():
    query = Task.query.order_by(Task.created_at.desc())

    status = request.args.get("status")
    if status:
        query = query.filter_by(status=status)

    worker_id = request.args.get("worker_id", type=int)
    if worker_id:
        query = query.filter_by(assigned_worker_id=worker_id)

    tasks = query.limit(50).all()
    return jsonify([t.to_dict() for t in tasks])


@api_bp.route("/tasks", methods=["POST"])
def create_task():
    data = request.get_json()
    analysis_id = data.get("analysis_id")
    worker_id = data.get("worker_id")

    analysis = db.session.get(Analysis, analysis_id) if analysis_id else None

    task = Task(
        analysis_id=analysis_id,
        turbine_id=data.get("turbine_id") or (analysis.turbine_id if analysis else None),
        assigned_worker_id=worker_id,
        title=data.get("title", f"Investigate {analysis.fault_type}" if analysis else "Manual Task"),
        description=data.get("description", analysis.diagnosis_summary if analysis else ""),
        fault_type=analysis.fault_type if analysis else data.get("fault_type"),
        severity=analysis.severity_level if analysis else data.get("severity"),
        status="Assigned" if worker_id else "Open",
        priority=data.get("priority", analysis.urgency if analysis else "routine"),
        assigned_at=datetime.utcnow() if worker_id else None,
    )
    db.session.add(task)
    db.session.flush()

    if worker_id:
        worker = db.session.get(Worker, worker_id)
        if worker:
            worker.is_available = False
            notification = Notification(
                worker_id=worker_id,
                task_id=task.id,
                analysis_id=analysis_id,
                message=f"New task assigned: {task.title} — {task.severity} severity on {task.turbine.name if task.turbine else 'Unknown'}",
                notification_type="task_assigned",
            )
            db.session.add(notification)

    db.session.commit()
    return jsonify(task.to_dict()), 201


@api_bp.route("/tasks/<int:task_id>", methods=["PUT"])
def update_task(task_id):
    task = db.session.get(Task, task_id)
    if not task:
        return jsonify({"error": "Not found"}), 404

    data = request.get_json()

    if "status" in data:
        task.status = data["status"]
        if data["status"] == "In Progress":
            task.started_at = datetime.utcnow()
        elif data["status"] == "Completed":
            task.completed_at = datetime.utcnow()
            if task.assigned_worker:
                task.assigned_worker.is_available = True

    if "assigned_worker_id" in data:
        task.assigned_worker_id = data["assigned_worker_id"]
        task.status = "Assigned"
        task.assigned_at = datetime.utcnow()
        worker = db.session.get(Worker, data["assigned_worker_id"])
        if worker:
            worker.is_available = False
            notification = Notification(
                worker_id=worker.id,
                task_id=task.id,
                message=f"Task assigned: {task.title}",
                notification_type="task_assigned",
            )
            db.session.add(notification)

    if "notes" in data:
        task.notes = data["notes"]

    db.session.commit()
    return jsonify(task.to_dict())


@api_bp.route("/workers", methods=["GET"])
def list_workers():
    workers = Worker.query.all()
    return jsonify([w.to_dict() for w in workers])


@api_bp.route("/workers/<int:worker_id>/status", methods=["PUT"])
def update_worker_status(worker_id):
    worker = db.session.get(Worker, worker_id)
    if not worker:
        return jsonify({"error": "Not found"}), 404

    data = request.get_json()
    if "is_available" in data:
        worker.is_available = data["is_available"]
    db.session.commit()
    return jsonify(worker.to_dict())


@api_bp.route("/notifications/<int:worker_id>", methods=["GET"])
def get_notifications(worker_id):
    query = Notification.query.filter_by(worker_id=worker_id).order_by(
        Notification.created_at.desc()
    )
    if request.args.get("unread_only") == "true":
        query = query.filter_by(is_read=False)
    notifications = query.limit(30).all()
    return jsonify([n.to_dict() for n in notifications])


@api_bp.route("/notifications/<int:notif_id>/read", methods=["PUT"])
def mark_notification_read(notif_id):
    notif = db.session.get(Notification, notif_id)
    if notif:
        notif.is_read = True
        db.session.commit()
    return jsonify({"ok": True})


@api_bp.route("/dashboard/stats", methods=["GET"])
def dashboard_stats():
    total_turbines = Turbine.query.count()
    active_faults = Analysis.query.filter_by(is_anomaly=True).filter(
        Analysis.severity_level.in_(["Alert", "Danger", "Critical"])
    ).count()
    open_tasks = Task.query.filter(Task.status.in_(["Open", "Assigned", "In Progress"])).count()
    available_workers = Worker.query.filter_by(role="field_worker", is_available=True).count()
    total_workers = Worker.query.filter_by(role="field_worker").count()

    severity_dist = {}
    for level in ["Normal", "Watch", "Alert", "Danger", "Critical"]:
        severity_dist[level] = Turbine.query.filter_by(status=level).count()

    recent = Analysis.query.filter_by(is_anomaly=True).order_by(
        Analysis.timestamp.desc()
    ).limit(5).all()

    return jsonify({
        "total_turbines": total_turbines,
        "active_faults": active_faults,
        "open_tasks": open_tasks,
        "available_workers": available_workers,
        "total_workers": total_workers,
        "severity_distribution": severity_dist,
        "recent_faults": [a.to_dict() for a in recent],
    })
