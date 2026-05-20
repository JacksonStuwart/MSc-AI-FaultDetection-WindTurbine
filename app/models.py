from datetime import datetime
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from app import db, login_manager


class Worker(UserMixin, db.Model):
    __tablename__ = "workers"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    phone = db.Column(db.String(20))
    role = db.Column(db.String(50), default="field_worker")
    specialization = db.Column(db.String(100))
    is_available = db.Column(db.Boolean, default=True)
    current_location = db.Column(db.String(200))
    password_hash = db.Column(db.String(256))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    tasks_assigned = db.relationship(
        "Task", foreign_keys="Task.assigned_worker_id", backref="assigned_worker", lazy="dynamic"
    )
    notifications = db.relationship("Notification", backref="worker", lazy="dynamic")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    @property
    def active_task(self):
        return self.tasks_assigned.filter(
            Task.status.in_(["Assigned", "In Progress"])
        ).first()

    def to_dict(self):
        active = self.active_task
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "role": self.role,
            "specialization": self.specialization,
            "is_available": self.is_available,
            "current_location": self.current_location,
            "active_task": active.to_dict() if active else None,
        }


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(Worker, int(user_id))


class Turbine(db.Model):
    __tablename__ = "turbines"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False, unique=True)
    location = db.Column(db.String(200))
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    status = db.Column(db.String(20), default="Normal")
    installed_date = db.Column(db.DateTime)
    last_maintenance = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    sensors = db.relationship("Sensor", backref="turbine", lazy="dynamic")
    analyses = db.relationship("Analysis", backref="turbine", lazy="dynamic", order_by="Analysis.timestamp.desc()")

    def to_dict(self):
        latest = self.analyses.first()
        return {
            "id": self.id,
            "name": self.name,
            "location": self.location,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "status": self.status,
            "last_maintenance": self.last_maintenance.isoformat() if self.last_maintenance else None,
            "sensor_count": self.sensors.count(),
            "latest_analysis": latest.to_dict() if latest else None,
        }


class Sensor(db.Model):
    __tablename__ = "sensors"
    id = db.Column(db.Integer, primary_key=True)
    turbine_id = db.Column(db.Integer, db.ForeignKey("turbines.id"), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    sensor_type = db.Column(db.String(50))
    location_on_turbine = db.Column(db.String(100))
    sampling_frequency = db.Column(db.Float)
    is_active = db.Column(db.Boolean, default=True)

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "sensor_type": self.sensor_type,
            "location_on_turbine": self.location_on_turbine,
            "sampling_frequency": self.sampling_frequency,
            "is_active": self.is_active,
        }


class Analysis(db.Model):
    __tablename__ = "analyses"
    id = db.Column(db.Integer, primary_key=True)
    turbine_id = db.Column(db.Integer, db.ForeignKey("turbines.id"), nullable=False)
    sensor_id = db.Column(db.Integer, db.ForeignKey("sensors.id"))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    features_json = db.Column(db.Text)
    is_anomaly = db.Column(db.Boolean, default=False)
    anomaly_score = db.Column(db.Float)
    fault_type = db.Column(db.String(50))
    fault_confidence = db.Column(db.Float)
    severity_level = db.Column(db.String(20))
    severity_score = db.Column(db.Float)
    diagnosis_summary = db.Column(db.Text)
    likely_causes = db.Column(db.Text)
    recommended_actions = db.Column(db.Text)
    urgency = db.Column(db.String(20))

    tasks = db.relationship("Task", backref="analysis", lazy="dynamic")

    def to_dict(self):
        import json
        return {
            "id": self.id,
            "turbine_id": self.turbine_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "is_anomaly": self.is_anomaly,
            "anomaly_score": self.anomaly_score,
            "fault_type": self.fault_type,
            "fault_confidence": self.fault_confidence,
            "severity_level": self.severity_level,
            "severity_score": self.severity_score,
            "diagnosis_summary": self.diagnosis_summary,
            "likely_causes": json.loads(self.likely_causes) if self.likely_causes else [],
            "recommended_actions": json.loads(self.recommended_actions) if self.recommended_actions else [],
            "urgency": self.urgency,
            "features": json.loads(self.features_json) if self.features_json else {},
        }


class Task(db.Model):
    __tablename__ = "tasks"
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("analyses.id"))
    turbine_id = db.Column(db.Integer, db.ForeignKey("turbines.id"))
    assigned_worker_id = db.Column(db.Integer, db.ForeignKey("workers.id"), nullable=True)
    assigned_by_id = db.Column(db.Integer, db.ForeignKey("workers.id"), nullable=True)
    title = db.Column(db.String(200))
    description = db.Column(db.Text)
    fault_type = db.Column(db.String(50))
    severity = db.Column(db.String(20))
    status = db.Column(db.String(30), default="Open")
    priority = db.Column(db.String(20))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    assigned_at = db.Column(db.DateTime)
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    notes = db.Column(db.Text)

    turbine = db.relationship("Turbine", backref="tasks")
    assigned_by = db.relationship("Worker", foreign_keys=[assigned_by_id])
    notifications = db.relationship("Notification", backref="task", lazy="dynamic")

    def to_dict(self):
        return {
            "id": self.id,
            "analysis_id": self.analysis_id,
            "turbine_id": self.turbine_id,
            "turbine_name": self.turbine.name if self.turbine else None,
            "assigned_worker_id": self.assigned_worker_id,
            "assigned_worker_name": self.assigned_worker.name if self.assigned_worker else None,
            "title": self.title,
            "description": self.description,
            "fault_type": self.fault_type,
            "severity": self.severity,
            "status": self.status,
            "priority": self.priority,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "assigned_at": self.assigned_at.isoformat() if self.assigned_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "notes": self.notes,
        }


class Notification(db.Model):
    __tablename__ = "notifications"
    id = db.Column(db.Integer, primary_key=True)
    worker_id = db.Column(db.Integer, db.ForeignKey("workers.id"), nullable=False)
    task_id = db.Column(db.Integer, db.ForeignKey("tasks.id"), nullable=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("analyses.id"), nullable=True)
    message = db.Column(db.Text)
    notification_type = db.Column(db.String(30))
    is_read = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "message": self.message,
            "notification_type": self.notification_type,
            "is_read": self.is_read,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "task_id": self.task_id,
        }
