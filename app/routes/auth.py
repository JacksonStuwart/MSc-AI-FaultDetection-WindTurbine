from flask import Blueprint, render_template, redirect, url_for, request, flash
from flask_login import login_user, logout_user, login_required
from app.models import Worker

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()

        worker = Worker.query.filter_by(email=email).first()
        if worker and worker.check_password(password):
            login_user(worker)
            if worker.role == "office_admin":
                return redirect(url_for("dashboard.index"))
            return redirect(url_for("worker.portal"))

        flash("Invalid email or password.", "danger")
    return render_template("login.html")


@auth_bp.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("auth.login"))
