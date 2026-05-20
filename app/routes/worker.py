from flask import Blueprint, render_template, redirect, url_for, request, flash
from flask_login import login_required, current_user
from datetime import datetime
from app.models import Task, Notification, Analysis
from app import db

worker_bp = Blueprint("worker", __name__)


@worker_bp.route("/portal")
@login_required
def portal():
    active_task = current_user.tasks_assigned.filter(
        Task.status.in_(["Assigned", "In Progress"])
    ).first()

    notifications = Notification.query.filter_by(
        worker_id=current_user.id
    ).order_by(Notification.created_at.desc()).limit(20).all()

    unread_count = Notification.query.filter_by(
        worker_id=current_user.id, is_read=False
    ).count()

    past_tasks = current_user.tasks_assigned.filter(
        Task.status.in_(["Completed", "Closed"])
    ).order_by(Task.completed_at.desc()).limit(10).all()

    analysis = None
    if active_task and active_task.analysis_id:
        analysis = db.session.get(Analysis, active_task.analysis_id)

    return render_template(
        "worker_portal.html",
        active_task=active_task,
        analysis=analysis,
        notifications=notifications,
        unread_count=unread_count,
        past_tasks=past_tasks,
    )


@worker_bp.route("/portal/task/<int:task_id>/update", methods=["POST"])
@login_required
def update_task(task_id):
    task = db.session.get(Task, task_id)
    if not task or task.assigned_worker_id != current_user.id:
        flash("Task not found or not assigned to you.", "danger")
        return redirect(url_for("worker.portal"))

    new_status = request.form.get("status")
    notes = request.form.get("notes", "")

    if new_status == "In Progress":
        task.status = "In Progress"
        task.started_at = datetime.utcnow()
    elif new_status == "Completed":
        task.status = "Completed"
        task.completed_at = datetime.utcnow()
        current_user.is_available = True

    if notes:
        task.notes = (task.notes or "") + f"\n[{datetime.utcnow().strftime('%Y-%m-%d %H:%M')}] {notes}"

    db.session.commit()
    flash(f"Task status updated to {new_status}.", "success")
    return redirect(url_for("worker.portal"))


@worker_bp.route("/portal/notifications/read-all", methods=["POST"])
@login_required
def read_all_notifications():
    Notification.query.filter_by(
        worker_id=current_user.id, is_read=False
    ).update({"is_read": True})
    db.session.commit()
    return redirect(url_for("worker.portal"))
