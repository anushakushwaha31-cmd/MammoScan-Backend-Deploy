"""
MammoScan AI — Breast Mammogram Patient Registration & AI Analysis System
=========================================================================
Run with:
    python app.py

Then open http://localhost:5000 in your browser.
"""

import os
import re
import json
import time
import hashlib
import secrets
import threading
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    Response,
    render_template,
    request,
    jsonify,
    redirect,
    url_for,
    flash,
    session,
    send_from_directory,
    send_file,
    abort,
    make_response,
)
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy import or_, text

from src.config import Config
from src.models import (
    db,
    User,
    PasswordResetToken,
    Patient,
    Analysis,
    ScanMedia,
    init_db,
    generate_user_uid,
    hash_reset_token,
    utcnow,
)
from src.storage import (
    validate_upload_file,
    save_uploaded_scan_securely,
    save_array_png_securely,
    safe_resolve_private_file,
    delete_private_file,
    encode_array_png_bytes,
    media_content_type,
)

# ── Project paths ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PLOTS_DIR = OUTPUTS_DIR / "plots"
HEATMAPS_DIR = OUTPUTS_DIR / "heatmaps"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
REPORTS_DIR = OUTPUTS_DIR / "reports"
EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"
IMPROVEMENT_DIR = OUTPUTS_DIR / "improvement"

# ── Flask app & database ─────────────────────────────────────────────────────
app = Flask(__name__)
app.config.from_object(Config)
db.init_app(app)
init_db(app)

from src.api import api_bp, _serialize_analysis  # noqa: E402
app.register_blueprint(api_bp)

# ── Lazy thread-safe AI pipeline loader ──────────────────────────────────────
_pipeline_instance = None
_pipeline_lock = threading.Lock()
_infer_lock = threading.Lock()


def get_pipeline():
    """Thread-safe lazy singleton loader for the ConvNeXt-Tiny inference pipeline."""
    global _pipeline_instance
    if _pipeline_instance is None:
        with _pipeline_lock:
            if _pipeline_instance is None:
                from src.inference import InferencePipeline

                print("[lazy-init] Loading MammoScan AI inference pipeline …")
                _pipeline_instance = InferencePipeline()
                print("[lazy-init] Model ready.")
    return _pipeline_instance


# ── CORS Support for Split Vercel Frontend <-> Render Backend ────────────────
def _allowed_cors_origin() -> str | None:
    origin = (request.headers.get("Origin") or "").strip().rstrip("/")
    configured = app.config.get("CORS_ORIGINS", [])
    if "*" in configured:
        return origin or "*"
    if origin and origin in configured:
        return origin
    return None


@app.before_request
def _handle_cors_preflight():
    if request.method == "OPTIONS" and (request.path.startswith("/api/") or request.path == "/health"):
        return ("", 204)


@app.after_request
def _attach_cors_headers(resp):
    if request.path.startswith("/api/") or request.path == "/health":
        allowed = _allowed_cors_origin()
        if allowed:
            resp.headers["Access-Control-Allow-Origin"] = allowed
            resp.headers["Vary"] = "Origin"
            resp.headers["Access-Control-Allow-Credentials"] = "true"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-CSRF-Token"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    return resp


@app.route("/health", methods=["GET"])
def health_check():
    """Lightweight Render/platform health check verifying DB & checkpoint availability."""
    db_ok = True
    try:
        db.session.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    ckpt_exists = (IMPROVEMENT_DIR / "ExpA_convnext_roi224_best.pt").exists()
    return jsonify({
        "status": "ok" if db_ok else "degraded",
        "db": "ok" if db_ok else "error",
        "model_loaded": _pipeline_instance is not None,
        "checkpoint_present": ckpt_exists,
        "use_db_media": bool(app.config.get("USE_DB_MEDIA", False)),
        "max_upload_mb": app.config.get("MAX_UPLOAD_MB", 25),
    }), 200 if db_ok else 503

# ── Validation patterns & login rate limiter ─────────────────────────────────
PHONE_RE = re.compile(r"^[+\d\s().-]{7,25}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")

_rate_lock = threading.Lock()
_LOGIN_ATTEMPTS: dict[tuple[str, str], list[float]] = {}


def _rate_limit_key(identifier: str) -> tuple[str, str]:
    ip = (request.remote_addr or "local").strip()
    return (ip, identifier.strip().lower())


def _is_rate_limited(key: tuple[str, str]) -> bool:
    window = int(app.config.get("LOGIN_RATE_LIMIT_WINDOW", 600))
    limit = int(app.config.get("LOGIN_RATE_LIMIT_MAX", 5))
    now = time.monotonic()
    with _rate_lock:
        timestamps = [t for t in _LOGIN_ATTEMPTS.get(key, []) if now - t < window]
        if timestamps:
            _LOGIN_ATTEMPTS[key] = timestamps
        else:
            _LOGIN_ATTEMPTS.pop(key, None)
        return len(timestamps) >= limit


def _record_failed_login(key: tuple[str, str]) -> None:
    window = int(app.config.get("LOGIN_RATE_LIMIT_WINDOW", 600))
    now = time.monotonic()
    with _rate_lock:
        timestamps = [t for t in _LOGIN_ATTEMPTS.get(key, []) if now - t < window]
        timestamps.append(now)
        _LOGIN_ATTEMPTS[key] = timestamps


def _clear_failed_logins(key: tuple[str, str]) -> None:
    with _rate_lock:
        _LOGIN_ATTEMPTS.pop(key, None)


def _validate_password_strength(pw: str) -> str | None:
    if len(pw) < 8:
        return "Password must be at least 8 characters long."
    if not any(c.isupper() for c in pw):
        return "Password must include at least one uppercase letter."
    if not any(c.islower() for c in pw):
        return "Password must include at least one lowercase letter."
    if not any(c.isdigit() for c in pw):
        return "Password must include at least one number."
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Security, Session & RBAC Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_csrf_token() -> str:
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(24)
    return session["_csrf_token"]


def _verify_csrf() -> bool:
    token = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
    expected = session.get("_csrf_token")
    return bool(token and expected and secrets.compare_digest(token, expected))


def _auth_serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="mammoscan-api-auth")


def _pw_version(user: User) -> str:
    return hashlib.sha256((user.password_hash or "").encode("utf-8")).hexdigest()[:16]


def issue_auth_token(user: User, remember_me: bool = False) -> str:
    return _auth_serializer().dumps({
        "uid": user.id,
        "ver": _pw_version(user),
        "rem": bool(remember_me),
    })


def verify_auth_token(token: str):
    if not token:
        return None
    max_age = int(app.config["PERMANENT_SESSION_LIFETIME"].total_seconds())
    try:
        data = _auth_serializer().loads(token, max_age=max_age)
    except (SignatureExpired, BadSignature, Exception):
        return None
    uid = data.get("uid")
    if not uid:
        return None
    user = db.session.get(User, uid)
    if user is None or not user.is_approved_active:
        return None
    if data.get("ver") != _pw_version(user):
        return None
    return user


def get_current_user():
    auth_header = (request.headers.get("Authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        bearer_token = auth_header[7:].strip()
        return verify_auth_token(bearer_token)
    uid = session.get("user_id")
    if not uid:
        return None
    user = db.session.get(User, uid)
    if user is None or not user.is_approved_active:
        session.clear()
        return None
    return user


def _is_api_request() -> bool:
    return request.path.startswith("/api/") or request.is_json or request.path == "/predict"


def login_required(view_fn):
    @wraps(view_fn)
    def wrapped(*args, **kwargs):
        user = get_current_user()
        if user is None:
            if _is_api_request():
                return jsonify({"success": False, "error": "Authentication required."}), 401
            flash("Please sign in to continue.", "info")
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        return view_fn(*args, **kwargs)
    return wrapped


def radiologist_required(view_fn):
    @wraps(view_fn)
    def wrapped(*args, **kwargs):
        user = get_current_user()
        if user is None:
            if _is_api_request():
                return jsonify({"success": False, "error": "Authentication required."}), 401
            flash("Please sign in to access patient records.", "info")
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        if user.role != "radiologist":
            if _is_api_request():
                return jsonify({"success": False, "error": "Clinician privileges required."}), 403
            abort(403)
        return view_fn(*args, **kwargs)
    return wrapped


def _owns_patient(patient: Patient, user: User) -> bool:
    if patient is None or user is None:
        return False
    return user.role == "radiologist" and patient.created_by_user_id == user.id


@app.context_processor
def inject_globals():
    return {
        "current_user": get_current_user(),
        "csrf_token": _get_csrf_token,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation & Dashboard Metric Helpers (Internal Routes Only)
# ─────────────────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return {}


def _plot_exists(name: str) -> str | None:
    return name if (PLOTS_DIR / name).exists() else None


def _load_dashboard_metrics() -> dict:
    m = {}
    impr_cfg_path = IMPROVEMENT_DIR / "final_model_config.json"
    impr_tst_path = IMPROVEMENT_DIR / "final_test_metrics.json"

    if impr_cfg_path.exists() and impr_tst_path.exists():
        mc = _load_json(impr_cfg_path)
        test = _load_json(impr_tst_path)
        raw_name = mc.get("model_name", "convnext_tiny")
        input_type = mc.get("input_type", "roi_crop")
        if raw_name == "convnext_tiny":
            m["model_name"] = "ConvNeXt-Tiny (ROI Crop 224×224)" if input_type == "roi_crop" else "ConvNeXt-Tiny"
        else:
            m["model_name"] = raw_name
        m["model_version"] = mc.get("source_experiment", "ExpA_convnext_roi224")
        m["timm_backbone"] = mc.get("timm_backbone", "convnext_tiny")
        m["input_type"] = input_type
        m["resolution"] = mc.get("resolution", "224x224")
        m["checkpoint"] = mc.get("checkpoint_path", "—")
        m["threshold"] = mc.get("threshold", 0.2830)
        m["val_auroc"] = mc.get("val_auroc", None)
        m["temperature"] = mc.get("temperature", 1.0)
        m["calibrated"] = True
        m["grad_cam"] = True
        m["test_auroc"] = test.get("auroc", None)
        m["test_pr_auc"] = test.get("pr_auc", None)
        m["test_accuracy"] = test.get("accuracy", None)
        m["test_balanced_accuracy"] = test.get("balanced_accuracy", None)
        m["test_sensitivity"] = test.get("sensitivity", None)
        m["test_specificity"] = test.get("specificity", None)
        m["test_brier"] = test.get("brier_score", None)
        m["test_ece"] = None
        m["test_n"] = test.get("n_test", 509)
        m["test_ci_lo"] = test.get("auroc_ci_lo", None)
        m["test_ci_hi"] = test.get("auroc_ci_hi", None)
        m["dataset_label"] = "CBIS-DDSM Lesion ROI Crops (224×224)"
    else:
        mc = _load_json(EXPERIMENTS_DIR / "selected_model_config.json")
        m["model_name"] = mc.get("model_name", "ConvNeXt-Tiny")
        m["model_version"] = mc.get("source_experiment", "exp1_class_weighted_bce")
        m["timm_backbone"] = mc.get("timm_backbone", "convnext_tiny")
        m["input_type"] = "full_mammogram"
        m["resolution"] = "224x224"
        m["checkpoint"] = mc.get("checkpoint_path", "—")
        m["threshold"] = mc.get("threshold_policies", {}).get("selected_youden_threshold", {}).get("threshold", 0.381)
        m["val_auroc"] = mc.get("validation_metrics", {}).get("auroc", None)
        cal = _load_json(EXPERIMENTS_DIR / "calibration_results.json")
        m["temperature"] = cal.get("optimal_temperature_T", None)
        m["calibrated"] = m["temperature"] is not None
        m["grad_cam"] = True
        test = _load_json(REPORTS_DIR / "test_metrics.json")
        pt = test.get("point_estimates", test)
        m["test_auroc"] = pt.get("auroc", None)
        m["test_pr_auc"] = pt.get("pr_auc", None)
        m["test_accuracy"] = pt.get("accuracy", None)
        m["test_balanced_accuracy"] = pt.get("balanced_accuracy", None)
        m["test_sensitivity"] = pt.get("sensitivity", None)
        m["test_specificity"] = pt.get("specificity", None)
        m["test_brier"] = pt.get("brier_score_calibrated", None)
        m["test_ece"] = pt.get("expected_calibration_error", None)
        m["test_n"] = test.get("sample_size_images", 464)
        m["dataset_label"] = "CBIS-DDSM Full Mammograms (224×224)"

    m["prob_metrics"] = _load_json(METRICS_DIR / "train_test_probability_metrics.json")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Authentication, Radiologist Registration & Password Reset Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login():
    current = get_current_user()
    if current is not None:
        return redirect(url_for("index"))

    error = None
    identifier_val = ""
    if request.method == "POST":
        if not _verify_csrf():
            error = "Invalid session token. Please reload the page and try again."
        else:
            identifier = request.form.get("identifier", "").strip()
            identifier_val = identifier
            password = request.form.get("password", "")
            remember_me = request.form.get("remember_me") == "on"
            rl_key = _rate_limit_key(identifier)

            if _is_rate_limited(rl_key):
                error = "Too many failed sign-in attempts. Please wait a few minutes before trying again."
                return render_template("login.html", error=error, identifier=identifier_val), 429

            ident_lower = identifier.lower()
            user = None
            if ident_lower:
                user = User.query.filter(
                    or_(
                        db.func.lower(User.email) == ident_lower,
                        db.func.lower(User.username) == ident_lower,
                    )
                ).first()

            if not user or not user.check_password(password):
                _record_failed_login(rl_key)
                error = "Invalid email/username or password."
            else:
                _clear_failed_logins(rl_key)
                session.clear()

                if not user.is_approved_active:
                    error = "This account is not active and cannot sign in."
                    return render_template("login.html", error=error, identifier=identifier_val), 403

                session["user_id"] = user.id
                session["user_role"] = user.role
                session.permanent = remember_me
                _get_csrf_token()
                flash("Signed in successfully.", "success")

                next_url = request.args.get("next", "")
                if next_url and next_url.startswith("/") and not next_url.startswith("//"):
                    return redirect(next_url)
                return redirect(url_for("index"))

    return render_template("login.html", error=error, identifier=identifier_val)


@app.route("/logout", methods=["POST", "GET"])
def logout():
    session.clear()
    flash("You have been signed out safely.", "info")
    return redirect(url_for("login"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    current = get_current_user()
    if current is not None:
        return redirect(url_for("index"))

    errors = {}
    form_data = {}

    if request.method == "POST":
        if not _verify_csrf():
            flash("Invalid form submission token. Please try again.", "error")
            return redirect(url_for("signup"))

        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        form_data = {
            "full_name": full_name,
            "username": username,
            "email": email,
        }

        if len(full_name) < 2 or len(full_name) > 150:
            errors["full_name"] = "Please enter your full name (2–150 characters)."
        if not username or not USERNAME_RE.match(username):
            errors["username"] = "Username must be 3–64 characters using letters, numbers, '.', '-', or '_'."
        if not email or len(email) > 150 or not EMAIL_RE.match(email):
            errors["email"] = "Please enter a valid email address."
        pw_err = _validate_password_strength(password)
        if pw_err:
            errors["password"] = pw_err
        if password != confirm_password:
            errors["confirm_password"] = "Password confirmation does not match."

        if not errors:
            existing_username = User.query.filter(db.func.lower(User.username) == username.lower()).first()
            if existing_username:
                errors["username"] = "This username is already taken. Please choose another."

            existing_email = User.query.filter(db.func.lower(User.email) == email).first()
            if existing_email:
                errors["email"] = "An account with this email address already exists."

        if not errors:
            try:
                user = User(
                    user_uid=generate_user_uid("radiologist"),
                    username=username,
                    full_name=full_name,
                    email=email,
                    role="radiologist",
                    terms_accepted=True,
                    account_status="approved",
                    verification_status="verified",
                    approved_at=utcnow(),
                )
                user.set_password(password)
                db.session.add(user)
                db.session.commit()
                flash("Account created successfully! Please sign in with your new credentials.", "success")
                return redirect(url_for("login"))
            except Exception:
                db.session.rollback()
                flash("Unable to complete registration at this time. Please try again.", "error")

    return render_template("signup.html", errors=errors, form_data=form_data)


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    submitted = False
    if request.method == "POST":
        if not _verify_csrf():
            flash("Invalid session token. Please try again.", "error")
            return redirect(url_for("forgot_password"))

        email = request.form.get("email", "").strip().lower()
        submitted = True
        if email and EMAIL_RE.match(email):
            user = User.query.filter(db.func.lower(User.email) == email).first()
            if user and user.is_approved_active:
                try:
                    expiry = int(app.config.get("RESET_TOKEN_EXPIRY_MINUTES", 30))
                    PasswordResetToken.issue_for_user(user, expiry_minutes=expiry)
                    db.session.commit()
                except Exception:
                    db.session.rollback()

    return render_template("forgot_password.html", submitted=submitted)


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    token_rec = PasswordResetToken.query.filter_by(token_hash=hash_reset_token(token)).first()
    if token_rec is None or not token_rec.is_valid:
        return render_template("reset_password.html", token_valid=False, errors={})

    errors = {}
    if request.method == "POST":
        if not _verify_csrf():
            flash("Invalid session token. Please try again.", "error")
            return redirect(url_for("reset_password", token=token))

        new_pw = request.form.get("new_password", "")
        confirm_pw = request.form.get("confirm_password", "")
        pw_err = _validate_password_strength(new_pw)
        if pw_err:
            errors["new_password"] = pw_err
        if new_pw != confirm_pw:
            errors["confirm_password"] = "Password confirmation does not match."

        if not errors:
            try:
                user = db.session.get(User, token_rec.user_id)
                if user is None or not user.is_approved_active:
                    return render_template("reset_password.html", token_valid=False, errors={})
                user.set_password(new_pw)
                token_rec.used = True
                db.session.commit()
                flash("Your password has been updated. Please sign in.", "success")
                return redirect(url_for("login"))
            except Exception:
                db.session.rollback()
                flash("Unable to update password. Please try again.", "error")

    return render_template("reset_password.html", token_valid=True, token=token, errors=errors)


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard Route
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    user = get_current_user()
    if user is not None:
        pt_q = Patient.query.filter_by(created_by_user_id=user.id)
        an_q = Analysis.query.filter_by(created_by_user_id=user.id)
        db_stats = {
            "total_patients": pt_q.count(),
            "total_analyses": an_q.count(),
            "confirmed_analyses": an_q.filter_by(analysis_status="confirmed").count(),
            "pending_analyses": an_q.filter(Analysis.analysis_status != "confirmed").count(),
        }
        recent_analyses = an_q.order_by(Analysis.created_at.desc()).limit(5).all()
        recent_patients = pt_q.order_by(Patient.created_at.desc()).limit(5).all()
        return render_template(
            "index.html",
            db_stats=db_stats,
            recent_analyses=recent_analyses,
            recent_patients=recent_patients,
        )

    # Logged-out public landing view (zero patient counts or records exposed)
    return render_template(
        "index.html",
        db_stats=None,
        recent_analyses=[],
        recent_patients=[],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Patient Registration Workflow
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/register", methods=["GET", "POST"])
@radiologist_required
def register_patient():
    user = get_current_user()
    errors = {}
    duplicate_patient = None
    form_data = {}

    if request.method == "POST":
        if not _verify_csrf():
            flash("Invalid form submission token. Please try again.", "error")
            return redirect(url_for("register_patient"))

        full_name = request.form.get("full_name", "").strip()
        age_raw = request.form.get("age", "").strip()
        phone = request.form.get("phone", "").strip()
        email = request.form.get("email", "").strip()
        hospital_id = request.form.get("hospital_patient_id", "").strip()
        clinical_notes = request.form.get("clinical_notes", "").strip()
        prev_history = request.form.get("previous_breast_history", "").strip()
        consent = request.form.get("consent_status") == "on"
        force_duplicate = request.form.get("force_duplicate") == "1"

        form_data = {
            "full_name": full_name,
            "age": age_raw,
            "phone": phone,
            "email": email,
            "hospital_patient_id": hospital_id,
            "clinical_notes": clinical_notes,
            "previous_breast_history": prev_history,
            "consent_status": consent,
        }

        if len(full_name) < 2 or len(full_name) > 150:
            errors["full_name"] = "Please enter the patient's full name (2–150 characters)."

        age = None
        try:
            age = int(age_raw)
            if age < 18 or age > 120:
                errors["age"] = "Age must be between 18 and 120."
        except ValueError:
            errors["age"] = "Please enter a valid numeric age."

        if phone and not PHONE_RE.match(phone):
            errors["phone"] = "Phone number format is invalid (7–25 digits/symbols)."

        if email and (len(email) > 150 or not EMAIL_RE.match(email)):
            errors["email"] = "Please enter a valid email address."

        if not consent:
            errors["consent_status"] = "Patient consent is required to store patient information and scan data."

        # Scoped duplicate check within the radiologist's own patients
        if not errors and not force_duplicate:
            owned_q = Patient.query.filter_by(created_by_user_id=user.id)
            if hospital_id:
                duplicate_patient = owned_q.filter(
                    db.func.lower(Patient.hospital_patient_id) == hospital_id.lower()
                ).first()
            if not duplicate_patient:
                duplicate_patient = owned_q.filter(
                    db.func.lower(Patient.full_name) == full_name.lower(),
                    Patient.age == age,
                ).first()

        if not errors and not duplicate_patient:
            try:
                patient = Patient(
                    created_by_user_id=user.id,
                    clinic_name=user.hospital_clinic,
                    full_name=full_name,
                    age=age,
                    phone=phone or None,
                    email=email or None,
                    hospital_patient_id=hospital_id or None,
                    clinical_notes=clinical_notes or None,
                    previous_breast_history=prev_history or None,
                    consent_status=True,
                )
                db.session.add(patient)
                db.session.commit()
                flash(f"Patient registered ({patient.patient_uid}). Proceed to mammogram upload.", "success")
                return redirect(url_for("analyze", patient_uid=patient.patient_uid))
            except Exception:
                db.session.rollback()
                flash("Database error while saving patient record. Please try again.", "error")

    return render_template(
        "register.html",
        errors=errors,
        form_data=form_data,
        duplicate_patient=duplicate_patient,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Mammogram Upload & AI Analysis (Approved Radiologists Only)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/upload")
@radiologist_required
def upload_scan():
    user = get_current_user()
    patient_uid = request.args.get("patient_uid", "").strip()
    patient = None
    if patient_uid:
        patient = Patient.query.filter_by(patient_uid=patient_uid).first()
        if patient and not _owns_patient(patient, user):
            abort(403)
        if not patient:
            flash("Selected patient record was not found.", "error")

    patients_list = (
        Patient.query.filter_by(created_by_user_id=user.id)
        .order_by(Patient.created_at.desc())
        .limit(50)
        .all()
    )
    return render_template(
        "analyze.html",
        patient=patient,
        patients_list=patients_list,
        page_mode="upload",
    )


@app.route("/analyze")
@radiologist_required
def analyze():
    user = get_current_user()
    patient_uid = request.args.get("patient_uid", "").strip()
    patient = None
    if patient_uid:
        patient = Patient.query.filter_by(patient_uid=patient_uid).first()
        if patient and not _owns_patient(patient, user):
            abort(403)
        if not patient:
            flash("Selected patient record was not found.", "error")

    patients_list = (
        Patient.query.filter_by(created_by_user_id=user.id)
        .order_by(Patient.created_at.desc())
        .limit(50)
        .all()
    )
    return render_template(
        "analyze.html",
        patient=patient,
        patients_list=patients_list,
        page_mode="inspect",
    )


def execute_scan_inspection(
    user: User,
    patient_uid: str,
    file_storage,
    image_mode: str = "auto",
    include_serialized: bool = False,
) -> tuple[dict, int]:
    """Shared scan upload, ConvNeXt-Tiny inference, Grad-CAM, and persistence workflow."""
    if not patient_uid:
        return {"success": False, "error": "A registered patient must be selected before analysis."}, 400

    patient = Patient.query.filter_by(patient_uid=patient_uid).first()
    if not patient:
        return {"success": False, "error": "Patient record not found."}, 404
    if not _owns_patient(patient, user):
        return {"success": False, "error": "You are not authorized to upload scans for this patient."}, 403
    if not patient.consent_status:
        return {"success": False, "error": "Patient consent is required before storing scan data."}, 403
    if file_storage is None:
        return {"success": False, "error": "No mammogram image file uploaded."}, 400

    is_valid, ext, err_msg = validate_upload_file(file_storage, app.config["MAX_CONTENT_LENGTH"])
    if not is_valid:
        status_code = 415 if err_msg and "Unsupported file type" in err_msg else 400
        return {"success": False, "error": err_msg}, status_code

    if image_mode not in ("auto", "roi_crop", "full_mammogram"):
        image_mode = "auto"

    scan_fname = None
    prep_fname = None
    cam_fname = None
    use_db_media = bool(app.config.get("USE_DB_MEDIA", False))
    try:
        scan_fname = save_uploaded_scan_securely(file_storage, ext, app.config["SCANS_DIR"])
        scan_path = app.config["SCANS_DIR"] / scan_fname

        active_pipeline = get_pipeline()
        with _infer_lock:
            result, _raw_gray, prep_rgb, cam_overlay = active_pipeline.predict_single(
                str(scan_path), generate_cam=True, image_mode=image_mode
            )

        is_mal_cam = result["predicted_class"] == "MALIGNANT" and cam_overlay is not None
        prep_fname = save_array_png_securely(prep_rgb, app.config["PREPROC_DIR"], "prep", is_gray=False)
        cam_fname = (
            save_array_png_securely(cam_overlay, app.config["GRADCAM_DIR"], "cam", is_gray=False)
            if is_mal_cam
            else None
        )

        analysis = Analysis(
            patient_id=patient.id,
            created_by_user_id=user.id,
            image_filename=f"upload.{ext}",
            secure_image_path=scan_fname,
            preprocessed_path=prep_fname,
            gradcam_path=cam_fname,
            image_type=result["image_type"],
            image_type_warning=result["image_type_warning"],
            predicted_class=result["predicted_class"],
            malignancy_probability=float(result["calibrated_malignancy_probability"]),
            raw_probability=float(result["raw_malignancy_probability"]),
            threshold=float(result["operating_threshold"]),
            temperature=float(result["calibration_temperature"]),
            model_name=result["model_name"],
            model_version=result["model_version"],
            preprocessing_version=result["preprocessing_version"],
            analysis_status="pending_review",
        )
        db.session.add(analysis)

        if use_db_media:
            db.session.flush()
            db.session.add(ScanMedia(
                analysis_id=analysis.id,
                kind="scan",
                content_type=media_content_type(ext),
                data=scan_path.read_bytes(),
            ))
            prep_bytes = encode_array_png_bytes(prep_rgb, is_gray=False)
            if prep_bytes:
                db.session.add(ScanMedia(
                    analysis_id=analysis.id,
                    kind="preprocessed",
                    content_type="image/png",
                    data=prep_bytes,
                ))
            if is_mal_cam:
                cam_bytes = encode_array_png_bytes(cam_overlay, is_gray=False)
                if cam_bytes:
                    db.session.add(ScanMedia(
                        analysis_id=analysis.id,
                        kind="gradcam",
                        content_type="image/png",
                        data=cam_bytes,
                    ))

        db.session.commit()

        payload = {
            "success": True,
            "analysis_uid": analysis.analysis_uid,
            "redirect_url": f"/results/{analysis.analysis_uid}",
        }
        if include_serialized:
            payload["analysis"] = _serialize_analysis(analysis, include_patient=True)
        return payload, 200

    except ValueError as e:
        db.session.rollback()
        delete_private_file(app.config["SCANS_DIR"], scan_fname)
        delete_private_file(app.config["PREPROC_DIR"], prep_fname)
        delete_private_file(app.config["GRADCAM_DIR"], cam_fname)
        return {"success": False, "error": str(e)}, 422
    except Exception:
        db.session.rollback()
        delete_private_file(app.config["SCANS_DIR"], scan_fname)
        delete_private_file(app.config["PREPROC_DIR"], prep_fname)
        delete_private_file(app.config["GRADCAM_DIR"], cam_fname)
        return {"success": False, "error": "An internal error occurred during scan inspection. Please try again."}, 500


@app.route("/predict", methods=["POST"])
@radiologist_required
def predict():
    user = get_current_user()
    if not _verify_csrf():
        return jsonify({"success": False, "error": "Invalid session token. Reload the page and retry."}), 403

    payload, status_code = execute_scan_inspection(
        user=user,
        patient_uid=request.form.get("patient_uid", "").strip(),
        file_storage=request.files.get("file"),
        image_mode=request.form.get("image_mode", "auto"),
        include_serialized=False,
    )
    return jsonify(payload), status_code


# ─────────────────────────────────────────────────────────────────────────────
# Results Page & Confirmation (Owner Radiologist Only)
# ─────────────────────────────────────────────────────────────────────────────

def _score_category(prob: float, threshold: float) -> dict:
    """Return an illustrative (non-clinical) model score band consistent with the validated threshold."""
    if prob < threshold:
        return {
            "label": "Lower Model Score Band",
            "chip_class": "chip-benign",
            "detail": f"Below the classification threshold ({threshold * 100:.1f}%).",
        }
    if prob < 0.60:
        return {
            "label": "Intermediate Model Score Band",
            "chip_class": "chip-warn",
            "detail": f"At or above the classification threshold ({threshold * 100:.1f}%–59.9%).",
        }
    return {
        "label": "Higher Model Score Band",
        "chip_class": "chip-malignant",
        "detail": "60.0% or higher model-estimated malignancy probability.",
    }


@app.route("/results/<analysis_uid>")
@radiologist_required
def view_result(analysis_uid):
    user = get_current_user()
    analysis = Analysis.query.filter_by(analysis_uid=analysis_uid).first_or_404()
    if not _owns_patient(analysis.patient, user):
        abort(403)
    score_band = _score_category(analysis.malignancy_probability, analysis.threshold)
    resp = make_response(
        render_template(
            "result.html",
            analysis=analysis,
            patient=analysis.patient,
            score_band=score_band,
        )
    )
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/results/<analysis_uid>/confirm", methods=["POST"])
@radiologist_required
def confirm_result(analysis_uid):
    user = get_current_user()
    if not _verify_csrf():
        flash("Invalid session token.", "error")
        return redirect(url_for("view_result", analysis_uid=analysis_uid))

    analysis = Analysis.query.filter_by(analysis_uid=analysis_uid).first_or_404()
    if not _owns_patient(analysis.patient, user):
        abort(403)
    notes = request.form.get("notes", "").strip()
    try:
        analysis.analysis_status = "confirmed"
        if notes:
            analysis.notes = notes
        db.session.commit()
        flash("Inspection report confirmed and saved to patient record.", "success")
    except Exception:
        db.session.rollback()
        flash("Database error while saving inspection report.", "error")
    return redirect(url_for("view_result", analysis_uid=analysis_uid))


# ─────────────────────────────────────────────────────────────────────────────
# Secure Private Scan Media Route (Authenticated & Owner-Authorized Only)
# ─────────────────────────────────────────────────────────────────────────────

def serve_private_media_response(user: User, analysis_uid: str, kind: str):
    """Serve private scan / preprocessed / malignant Grad-CAM media with RBAC & no-store headers."""
    analysis = Analysis.query.filter_by(analysis_uid=analysis_uid).first()
    if analysis is None:
        if _is_api_request():
            return jsonify({"success": False, "error": "Media record not found."}), 404
        abort(404)
    if not _owns_patient(analysis.patient, user):
        if _is_api_request():
            return jsonify({"success": False, "error": "Access denied."}), 403
        abort(403)

    if kind == "scan":
        target = safe_resolve_private_file(app.config["SCANS_DIR"], analysis.secure_image_path)
    elif kind == "preprocessed":
        target = safe_resolve_private_file(app.config["PREPROC_DIR"], analysis.preprocessed_path)
    elif kind == "gradcam":
        if analysis.predicted_class != "MALIGNANT":
            if _is_api_request():
                return jsonify({"success": False, "error": "Grad-CAM not available for benign scans."}), 404
            abort(404)
        target = safe_resolve_private_file(app.config["GRADCAM_DIR"], analysis.gradcam_path)
    else:
        if _is_api_request():
            return jsonify({"success": False, "error": "Invalid media type."}), 404
        abort(404)

    if target is not None:
        resp = send_file(str(target))
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return resp

    media = ScanMedia.query.filter_by(analysis_id=analysis.id, kind=kind).first()
    if media is None:
        if _is_api_request():
            return jsonify({"success": False, "error": "Media file unavailable."}), 404
        abort(404)

    resp = Response(media.data, mimetype=media.content_type)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/secure-media/<analysis_uid>/<kind>")
@radiologist_required
def secure_media(analysis_uid, kind):
    return serve_private_media_response(get_current_user(), analysis_uid, kind)


# ─────────────────────────────────────────────────────────────────────────────
# Patient Records Dashboard, Detail, Scan History & Deletion
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/patients")
@radiologist_required
def patients_dashboard():
    user = get_current_user()
    q = request.args.get("q", "").strip()
    page = request.args.get("page", 1, type=int)
    per_page = 10

    base_pt = Patient.query.filter_by(created_by_user_id=user.id)
    base_an = Analysis.query.filter_by(created_by_user_id=user.id)

    query = base_pt
    if q:
        like_q = f"%{q}%"
        query = query.filter(
            or_(
                Patient.full_name.ilike(like_q),
                Patient.patient_uid.ilike(like_q),
                Patient.hospital_patient_id.ilike(like_q),
            )
        )

    pagination = query.order_by(Patient.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    stats = {
        "total_patients": base_pt.count(),
        "total_analyses": base_an.count(),
        "confirmed_analyses": base_an.filter_by(analysis_status="confirmed").count(),
        "pending_analyses": base_an.filter(Analysis.analysis_status != "confirmed").count(),
    }
    recent_analyses = base_an.order_by(Analysis.created_at.desc()).limit(6).all()

    return render_template(
        "patients.html",
        pagination=pagination,
        patients=pagination.items,
        search_query=q,
        stats=stats,
        recent_analyses=recent_analyses,
    )


@app.route("/history")
@radiologist_required
def scan_history():
    user = get_current_user()
    q = request.args.get("q", "").strip()
    result_filter = request.args.get("result", "").strip().upper()
    status_filter = request.args.get("status", "").strip().lower()
    page = request.args.get("page", 1, type=int)
    per_page = 12

    base_an = Analysis.query.join(Patient).filter(Patient.created_by_user_id == user.id)
    query = base_an
    if q:
        like_q = f"%{q}%"
        query = query.filter(
            or_(
                Analysis.analysis_uid.ilike(like_q),
                Patient.full_name.ilike(like_q),
                Patient.patient_uid.ilike(like_q),
                Patient.hospital_patient_id.ilike(like_q),
            )
        )
    if result_filter in ("BENIGN", "MALIGNANT"):
        query = query.filter(Analysis.predicted_class == result_filter)
    if status_filter in ("confirmed", "pending_review"):
        query = query.filter(Analysis.analysis_status == status_filter)

    pagination = query.order_by(Analysis.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    stats = {
        "total_scans": base_an.count(),
        "saved_reports": base_an.filter(Analysis.analysis_status == "confirmed").count(),
        "pending_reviews": base_an.filter(Analysis.analysis_status != "confirmed").count(),
    }

    return render_template(
        "history.html",
        pagination=pagination,
        analyses=pagination.items,
        search_query=q,
        result_filter=result_filter,
        status_filter=status_filter,
        stats=stats,
    )


@app.route("/patients/<patient_uid>")
@radiologist_required
def patient_detail(patient_uid):
    user = get_current_user()
    patient = Patient.query.filter_by(patient_uid=patient_uid).first_or_404()
    if not _owns_patient(patient, user):
        abort(403)
    analyses = patient.analyses.all()
    return render_template("patient_detail.html", patient=patient, analyses=analyses)


@app.route("/patients/<patient_uid>/delete", methods=["POST"])
@radiologist_required
def delete_patient(patient_uid):
    user = get_current_user()
    if not _verify_csrf():
        flash("Invalid session token.", "error")
        return redirect(url_for("patient_detail", patient_uid=patient_uid))

    patient = Patient.query.filter_by(patient_uid=patient_uid).first_or_404()
    if not _owns_patient(patient, user):
        abort(403)
    analyses = patient.analyses.all()

    files_to_delete = [
        (a.secure_image_path, a.preprocessed_path, a.gradcam_path)
        for a in analyses
    ]

    try:
        db.session.delete(patient)
        db.session.commit()
    except Exception:
        db.session.rollback()
        flash("Database error while deleting patient record.", "error")
        return redirect(url_for("patient_detail", patient_uid=patient_uid))

    for scan_f, prep_f, cam_f in files_to_delete:
        delete_private_file(app.config["SCANS_DIR"], scan_f)
        delete_private_file(app.config["PREPROC_DIR"], prep_f)
        delete_private_file(app.config["GRADCAM_DIR"], cam_f)

    flash("Patient record and all associated scan files were permanently deleted.", "success")
    return redirect(url_for("patients_dashboard"))


# ─────────────────────────────────────────────────────────────────────────────
# Internal Quality Pages & Settings
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/performance")
def performance():
    metrics = _load_dashboard_metrics()
    return render_template("performance.html", metrics=metrics)


@app.route("/methodology")
def methodology():
    metrics = _load_dashboard_metrics()
    return render_template("methodology.html", metrics=metrics)


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    user = get_current_user()
    if request.method == "POST":
        if not _verify_csrf():
            flash("Invalid session token.", "error")
            return redirect(url_for("settings"))

        current_pw = request.form.get("current_password", "")
        new_pw = request.form.get("new_password", "")
        confirm_pw = request.form.get("confirm_password", "")
        pw_err = _validate_password_strength(new_pw)

        if not user.check_password(current_pw):
            flash("Current password is incorrect.", "error")
        elif pw_err:
            flash(pw_err, "error")
        elif new_pw != confirm_pw:
            flash("New password and confirmation do not match.", "error")
        else:
            user.set_password(new_pw)
            db.session.commit()
            flash("Password updated successfully.", "success")
        return redirect(url_for("settings"))

    return render_template("settings.html", user=user)


# ─────────────────────────────────────────────────────────────────────────────
# Error Handlers
# ─────────────────────────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(_e):
    max_mb = app.config.get("MAX_UPLOAD_MB", 25)
    mb_label = f"{int(max_mb)}" if float(max_mb).is_integer() else f"{float(max_mb):.1f}"
    return jsonify({"success": False, "error": f"File exceeds maximum upload size of {mb_label} MB."}), 413


@app.errorhandler(403)
def forbidden(_e):
    if _is_api_request():
        return jsonify({"success": False, "error": "Access denied."}), 403
    return render_template(
        "error.html",
        code=403,
        title="Access Restricted",
        message="You do not have permission to view this page or patient record.",
    ), 403


@app.errorhandler(404)
def not_found(_e):
    if _is_api_request():
        return jsonify({"success": False, "error": "Resource not found."}), 404
    return render_template(
        "error.html",
        code=404,
        title="Page Not Found",
        message="The requested page or record could not be found.",
    ), 404


@app.errorhandler(500)
def server_error(_e):
    if _is_api_request():
        return jsonify({"success": False, "error": "An unexpected server error occurred."}), 500
    return render_template(
        "error.html",
        code=500,
        title="Internal Server Error",
        message="An unexpected server error occurred. Please try again.",
    ), 500


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  MammoScan AI — Flask Backend & API Server")
    print("=" * 60)
    print("  Model     : ConvNeXt-Tiny (lazy-loaded on first prediction)")
    print("  URL       : http://localhost:5000")
    print("  Health    : http://localhost:5000/health")
    print("=" * 60)
    print()
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=False)
