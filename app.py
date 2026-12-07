import os
import secrets

from flask import Flask, abort, flash, redirect, render_template, request, send_from_directory, url_for
from flask_login import LoginManager, login_required, login_user, logout_user
from flask_wtf.csrf import CSRFProtect, generate_csrf
from werkzeug.security import check_password_hash, generate_password_hash

from forms import LoginForm, RegisterForm
from models import Student, User, db


login_manager = LoginManager()
csrf = CSRFProtect()


def create_app(test_config=None):
    app = Flask(__name__, instance_relative_config=True)
    os.makedirs(app.instance_path, exist_ok=True)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        SQLALCHEMY_DATABASE_URI="sqlite:///" + os.path.join(app.instance_path, "app.db"),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)

    db.init_app(app)
    csrf.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "login"
    login_manager.login_message_category = "error"

    @login_manager.user_loader
    def load_user(user_id):
        try:
            return db.session.get(User, int(user_id))
        except (TypeError, ValueError):
            return None

    @app.route("/")
    def home():
        return render_template("home.html")

    @app.route("/about")
    def about():
        return render_template("about.html")

    @app.route("/contact")
    def contact():
        return render_template("contact.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        form = RegisterForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            existing_user = db.session.scalar(db.select(User).where(User.email == email))
            if existing_user:
                flash("An account with that email already exists.", "error")
                return render_template("register.html", form=form)

            user = User(
                email=email,
                password=generate_password_hash(form.password.data),
            )
            db.session.add(user)
            db.session.commit()
            flash("Registration successful!", "success")
            return redirect(url_for("login"))

        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        form = LoginForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            user = db.session.scalar(db.select(User).where(User.email == email))
            if user and check_password_hash(user.password, form.password.data):
                login_user(user)
                flash("Logged in successfully.", "success")
                return redirect(url_for("research"))

            flash("Invalid email or password.", "error")

        return render_template("login.html", form=form)

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        logout_user()
        flash("You have been logged out.", "success")
        return redirect(url_for("home"))

    @app.route("/students")
    @login_required
    def students():
        student_list = db.session.scalars(db.select(Student).order_by(Student.id)).all()
        return render_template("students.html", students=student_list, csrf_token=generate_csrf())

    @app.route("/add_student", methods=["POST"])
    @login_required
    def add_student():
        full_name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()

        if not full_name or not email:
            flash("Name and email are required.", "error")
            return redirect(url_for("students"))

        existing_student = db.session.scalar(db.select(Student).where(Student.email == email))
        if existing_student:
            flash("A student with that email already exists.", "error")
            return redirect(url_for("students"))

        db.session.add(Student(full_name=full_name, email=email))
        db.session.commit()
        flash("Student added successfully.", "success")
        return redirect(url_for("students"))

    @app.route("/delete_student/<int:id>", methods=["POST"])
    @login_required
    def delete_student(id):
        student = db.session.get(Student, id)
        if student:
            db.session.delete(student)
            db.session.commit()
            flash("Student deleted successfully.", "success")

        return redirect(url_for("students"))

    @app.route("/research")
    @login_required
    def research():
        from pathlib import Path
        import json

        metrics_path = Path(app.instance_path) / "research_outputs" / "metrics.json"
        if not metrics_path.exists():
            return render_template("research.html", metrics=None)
        with metrics_path.open(encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
        return render_template("research.html", metrics=metrics)

    @app.route("/research/animations")
    @login_required
    def research_animations():
        return render_template("research_animations.html")

    @app.route("/research/output/<path:filename>")
    @login_required
    def research_output(filename):
        from pathlib import Path

        output_dir = Path(app.instance_path) / "research_outputs"
        allowed_files = {
            "calibration_curve.png",
            "probability_distribution.png",
            "calibration_metrics.png",
            "reliability_animation.html",
            "fold_animation.html",
            "predictions.csv",
            "calibration_bins.csv",
        }
        if filename not in allowed_files:
            abort(404)
        return send_from_directory(output_dir, filename)

    with app.app_context():
        db.create_all()

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
