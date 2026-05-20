from flask import Blueprint, render_template, redirect, url_for
from flask_login import login_required, current_user
from app.models import Turbine, Analysis, Task, Worker, Notification
from app import db

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
def home():
    if current_user.is_authenticated:
        if current_user.role == "office_admin":
            return redirect(url_for("dashboard.index"))
        return redirect(url_for("worker.portal"))
    return redirect(url_for("auth.login"))


@dashboard_bp.route("/dashboard")
@login_required
def index():
    turbines = Turbine.query.all()
    tasks = Task.query.filter(Task.status.in_(["Open", "Assigned", "In Progress"])).all()
    workers = Worker.query.filter_by(role="field_worker").all()
    recent_analyses = Analysis.query.filter_by(is_anomaly=True).order_by(
        Analysis.timestamp.desc()
    ).limit(10).all()

    stats = {
        "total_turbines": len(turbines),
        "active_faults": Analysis.query.filter_by(is_anomaly=True).filter(
            Analysis.severity_level.in_(["Alert", "Danger", "Critical"])
        ).count(),
        "open_tasks": Task.query.filter(Task.status.in_(["Open", "Assigned", "In Progress"])).count(),
        "available_workers": Worker.query.filter_by(role="field_worker", is_available=True).count(),
    }

    return render_template(
        "dashboard.html",
        turbines=turbines,
        tasks=tasks,
        workers=workers,
        recent_analyses=recent_analyses,
        stats=stats,
    )


@dashboard_bp.route("/turbine/<int:turbine_id>")
@login_required
def turbine_detail(turbine_id):
    turbine = db.session.get(Turbine, turbine_id)
    if not turbine:
        return redirect(url_for("dashboard.index"))

    analyses = Analysis.query.filter_by(turbine_id=turbine_id).order_by(
        Analysis.timestamp.desc()
    ).limit(50).all()
    tasks = Task.query.filter_by(turbine_id=turbine_id).order_by(
        Task.created_at.desc()
    ).limit(20).all()
    sensors = turbine.sensors.all()

    return render_template(
        "turbine_detail.html",
        turbine=turbine,
        analyses=analyses,
        tasks=tasks,
        sensors=sensors,
    )


@dashboard_bp.route("/analysis/<int:analysis_id>")
@login_required
def analysis_detail(analysis_id):
    analysis = db.session.get(Analysis, analysis_id)
    if not analysis:
        return redirect(url_for("dashboard.index"))

    turbine = db.session.get(Turbine, analysis.turbine_id)
    workers = Worker.query.filter_by(role="field_worker", is_available=True).all()

    return render_template(
        "analysis.html",
        analysis=analysis,
        turbine=turbine,
        workers=workers,
        mode="view",
    )


@dashboard_bp.route("/analyze")
@login_required
def analyze():
    turbines = Turbine.query.all()
    workers = Worker.query.filter_by(role="field_worker", is_available=True).all()
    return render_template("analysis.html", turbines=turbines, workers=workers, mode="upload")


@dashboard_bp.route("/workers")
@login_required
def workers_page():
    workers = Worker.query.all()
    tasks = Task.query.filter(Task.status.in_(["Open", "Assigned", "In Progress"])).all()
    return render_template("workers.html", workers=workers, tasks=tasks)
