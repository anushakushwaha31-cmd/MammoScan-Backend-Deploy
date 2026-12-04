"""
MammoScan AI — REST API Blueprint (/api/*)
Provides CORS-compatible JSON endpoints for the standalone Vercel frontend
while sharing all validation, RBAC, storage, and AI pipeline helpers with app.py.
"""

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy import or_

from src.models import Analysis, PasswordResetToken, Patient, User, db, utcnow

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _app_helpers():
    """Import shared helpers from app module lazily to avoid circular imports."""
    import app as app_mod

    return app_mod


def _serialize_user(user: User) -> dict:
    return {
        "user_uid": user.user_uid,
        "username": user.username,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
        "hospital_clinic": user.hospital_clinic,
        "account_status": user.account_status,
        "verification_status": user.verification_status,
    }


def _serialize_patient(patient: Patient, include_scan_count: bool = False) -> dict:
    data = {
        "patient_uid": patient.patient_uid,
        "full_name": patient.full_name,
        "age": patient.age,
        "phone": patient.phone,
        "email": patient.email,
        "hospital_patient_id": patient.hospital_patient_id,
        "clinic_name": patient.clinic_name,
        "clinical_notes": patient.clinical_notes,
        "previous_breast_history": patient.previous_breast_history,
        "consent_status": bool(patient.consent_status),
        "created_at": patient.created_at.isoformat() if patient.created_at else None,
    }
    if include_scan_count:
        data["scan_count"] = patient.analyses.count()
    return data


def _serialize_analysis(analysis: Analysis, include_patient: bool = True) -> dict:
    app_mod = _app_helpers()
    score_band = app_mod._score_category(analysis.malignancy_probability, analysis.threshold)
    data = {
        "analysis_uid": analysis.analysis_uid,
        "image_filename": analysis.image_filename,
        "image_type": analysis.image_type,
        "image_type_warning": analysis.image_type_warning,
        "predicted_class": analysis.predicted_class,
        "malignancy_probability": float(analysis.malignancy_probability),
        "raw_probability": float(analysis.raw_probability),
        "threshold": float(analysis.threshold),
        "temperature": float(analysis.temperature),
        "model_name": analysis.model_name,
        "model_version": analysis.model_version,
        "preprocessing_version": analysis.preprocessing_version,
        "analysis_status": analysis.analysis_status,
        "notes": analysis.notes,
        "has_gradcam": bool(analysis.predicted_class == "MALIGNANT" and analysis.gradcam_path),
        "score_band": score_band,
        "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
    }
    if include_patient and analysis.patient:
        data["patient"] = {
            "patient_uid": analysis.patient.patient_uid,
            "full_name": analysis.patient.full_name,
            "age": analysis.patient.age,
            "hospital_patient_id": analysis.patient.hospital_patient_id,
        }
    return data


# ── Authentication Endpoints ─────────────────────────────────────────────────

@api_bp.route("/auth/me", methods=["GET"])
def api_me():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"authenticated": False, "user": None}), 200
    return jsonify({"authenticated": True, "user": _serialize_user(user)}), 200


@api_bp.route("/auth/login", methods=["POST"])
def api_login():
    app_mod = _app_helpers()
    payload = request.get_json(silent=True) or {}
    identifier = str(payload.get("identifier", "")).strip()
    password = str(payload.get("password", ""))
    remember_me = bool(payload.get("remember_me", False))
    rl_key = app_mod._rate_limit_key(identifier)

    if app_mod._is_rate_limited(rl_key):
        return jsonify({
            "success": False,
            "error": "Too many failed sign-in attempts. Please wait a few minutes before trying again.",
        }), 429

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
        app_mod._record_failed_login(rl_key)
        return jsonify({"success": False, "error": "Invalid email/username or password."}), 401

    app_mod._clear_failed_logins(rl_key)
    if not user.is_approved_active:
        return jsonify({"success": False, "error": "This account is not active and cannot sign in."}), 403

    token = app_mod.issue_auth_token(user, remember_me=remember_me)
    return jsonify({
        "success": True,
        "token": token,
        "user": _serialize_user(user),
    }), 200


@api_bp.route("/auth/logout", methods=["POST"])
def api_logout():
    from flask import session

    session.clear()
    return jsonify({"success": True, "message": "Signed out safely."}), 200


@api_bp.route("/auth/signup", methods=["POST"])
def api_signup():
    app_mod = _app_helpers()
    payload = request.get_json(silent=True) or {}
    full_name = str(payload.get("full_name", "")).strip()
    username = str(payload.get("username", "")).strip()
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))
    confirm_password = str(payload.get("confirm_password", ""))

    errors = {}
    if len(full_name) < 2 or len(full_name) > 150:
        errors["full_name"] = "Please enter your full name (2–150 characters)."
    if not username or not app_mod.USERNAME_RE.match(username):
        errors["username"] = "Username must be 3–64 characters using letters, numbers, '.', '-', or '_'."
    if not email or len(email) > 150 or not app_mod.EMAIL_RE.match(email):
        errors["email"] = "Please enter a valid email address."
    pw_err = app_mod._validate_password_strength(password)
    if pw_err:
        errors["password"] = pw_err
    if password != confirm_password:
        errors["confirm_password"] = "Password confirmation does not match."

    if not errors:
        if User.query.filter(db.func.lower(User.username) == username.lower()).first():
            errors["username"] = "This username is already taken. Please choose another."
        if User.query.filter(db.func.lower(User.email) == email).first():
            errors["email"] = "An account with this email address already exists."

    if errors:
        return jsonify({"success": False, "errors": errors, "error": "Please correct the highlighted fields."}), 400

    try:
        user = User(
            user_uid=app_mod.generate_user_uid("radiologist"),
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
        return jsonify({
            "success": True,
            "message": "Account created successfully! Please sign in with your new credentials.",
            "user": _serialize_user(user),
        }), 201
    except Exception:
        db.session.rollback()
        return jsonify({"success": False, "error": "Unable to complete registration at this time."}), 500


@api_bp.route("/auth/forgot-password", methods=["POST"])
def api_forgot_password():
    app_mod = _app_helpers()
    payload = request.get_json(silent=True) or {}
    email = str(payload.get("email", "")).strip().lower()
    if email and app_mod.EMAIL_RE.match(email):
        user = User.query.filter(db.func.lower(User.email) == email).first()
        if user and user.is_approved_active:
            try:
                expiry = int(current_app.config.get("RESET_TOKEN_EXPIRY_MINUTES", 30))
                PasswordResetToken.issue_for_user(user, expiry_minutes=expiry)
                db.session.commit()
            except Exception:
                db.session.rollback()
    return jsonify({
        "success": True,
        "message": "If an active account matches that email address, password reset instructions have been processed.",
    }), 200


@api_bp.route("/auth/reset-password/<token>", methods=["GET", "POST"])
def api_reset_password(token):
    app_mod = _app_helpers()
    token_rec = PasswordResetToken.query.filter_by(token_hash=app_mod.hash_reset_token(token)).first()
    if token_rec is None or not token_rec.is_valid:
        return jsonify({"valid": False, "success": False, "error": "This password reset link is invalid or has expired."}), 400 if request.method == "POST" else 200

    if request.method == "GET":
        return jsonify({"valid": True}), 200

    payload = request.get_json(silent=True) or {}
    new_pw = str(payload.get("new_password", ""))
    confirm_pw = str(payload.get("confirm_password", ""))
    errors = {}
    pw_err = app_mod._validate_password_strength(new_pw)
    if pw_err:
        errors["new_password"] = pw_err
    if new_pw != confirm_pw:
        errors["confirm_password"] = "Password confirmation does not match."
    if errors:
        return jsonify({"valid": True, "success": False, "errors": errors}), 400

    try:
        user = db.session.get(User, token_rec.user_id)
        if user is None or not user.is_approved_active:
            return jsonify({"valid": False, "success": False, "error": "Account is unavailable."}), 400
        user.set_password(new_pw)
        token_rec.used = True
        db.session.commit()
        return jsonify({"success": True, "message": "Your password has been updated. Please sign in."}), 200
    except Exception:
        db.session.rollback()
        return jsonify({"success": False, "error": "Unable to update password."}), 500


# ── Dashboard & Clinical Workspace Endpoints ─────────────────────────────────

@api_bp.route("/dashboard", methods=["GET"])
def api_dashboard():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({
            "authenticated": False,
            "user": None,
            "db_stats": None,
            "recent_analyses": [],
            "recent_patients": [],
        }), 200

    pt_q = Patient.query.filter_by(created_by_user_id=user.id)
    an_q = Analysis.query.filter_by(created_by_user_id=user.id)
    db_stats = {
        "total_patients": pt_q.count(),
        "total_analyses": an_q.count(),
        "confirmed_analyses": an_q.filter_by(analysis_status="confirmed").count(),
        "pending_analyses": an_q.filter(Analysis.analysis_status != "confirmed").count(),
    }
    recent_analyses = [
        _serialize_analysis(a, include_patient=True)
        for a in an_q.order_by(Analysis.created_at.desc()).limit(5).all()
    ]
    recent_patients = [
        _serialize_patient(p)
        for p in pt_q.order_by(Patient.created_at.desc()).limit(5).all()
    ]
    return jsonify({
        "authenticated": True,
        "user": _serialize_user(user),
        "db_stats": db_stats,
        "recent_analyses": recent_analyses,
        "recent_patients": recent_patients,
    }), 200


@api_bp.route("/patients", methods=["GET", "POST"])
def api_patients():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    if user.role != "radiologist":
        return jsonify({"success": False, "error": "Clinician privileges required."}), 403

    if request.method == "GET":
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
        recent_analyses = [
            _serialize_analysis(a)
            for a in base_an.order_by(Analysis.created_at.desc()).limit(6).all()
        ]
        return jsonify({
            "patients": [_serialize_patient(p, include_scan_count=True) for p in pagination.items],
            "pagination": {
                "page": pagination.page,
                "pages": pagination.pages,
                "total": pagination.total,
                "has_prev": pagination.has_prev,
                "has_next": pagination.has_next,
                "prev_num": pagination.prev_num,
                "next_num": pagination.next_num,
            },
            "stats": stats,
            "recent_analyses": recent_analyses,
        }), 200

    # POST: register new patient
    payload = request.get_json(silent=True) or {}
    full_name = str(payload.get("full_name", "")).strip()
    age_raw = str(payload.get("age", "")).strip()
    phone = str(payload.get("phone", "")).strip()
    email = str(payload.get("email", "")).strip()
    hospital_id = str(payload.get("hospital_patient_id", "")).strip()
    clinical_notes = str(payload.get("clinical_notes", "")).strip()
    prev_history = str(payload.get("previous_breast_history", "")).strip()
    consent = bool(payload.get("consent_status"))
    force_duplicate = bool(payload.get("force_duplicate"))

    errors = {}
    if len(full_name) < 2 or len(full_name) > 150:
        errors["full_name"] = "Please enter the patient's full name (2–150 characters)."
    age = None
    try:
        age = int(age_raw)
        if age < 18 or age > 120:
            errors["age"] = "Age must be between 18 and 120."
    except ValueError:
        errors["age"] = "Please enter a valid numeric age."

    if phone and not app_mod.PHONE_RE.match(phone):
        errors["phone"] = "Phone number format is invalid (7–25 digits/symbols)."
    if email and (len(email) > 150 or not app_mod.EMAIL_RE.match(email)):
        errors["email"] = "Please enter a valid email address."
    if not consent:
        errors["consent_status"] = "Patient consent is required to store patient information and scan data."

    if errors:
        return jsonify({"success": False, "errors": errors}), 400

    if not force_duplicate:
        owned_q = Patient.query.filter_by(created_by_user_id=user.id)
        duplicate_patient = None
        if hospital_id:
            duplicate_patient = owned_q.filter(
                db.func.lower(Patient.hospital_patient_id) == hospital_id.lower()
            ).first()
        if not duplicate_patient:
            duplicate_patient = owned_q.filter(
                db.func.lower(Patient.full_name) == full_name.lower(),
                Patient.age == age,
            ).first()
        if duplicate_patient:
            return jsonify({
                "success": False,
                "error": "Possible duplicate patient found.",
                "duplicate_patient": _serialize_patient(duplicate_patient),
            }), 409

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
        return jsonify({
            "success": True,
            "message": f"Patient registered ({patient.patient_uid}). Proceed to mammogram upload.",
            "patient": _serialize_patient(patient),
        }), 201
    except Exception:
        db.session.rollback()
        return jsonify({"success": False, "error": "Database error while saving patient record."}), 500


@api_bp.route("/patients/<patient_uid>", methods=["GET", "DELETE"])
@api_bp.route("/patients/<patient_uid>/delete", methods=["POST"])
def api_patient_detail(patient_uid):
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    patient = Patient.query.filter_by(patient_uid=patient_uid).first()
    if patient is None:
        return jsonify({"success": False, "error": "Patient record not found."}), 404
    if not app_mod._owns_patient(patient, user):
        return jsonify({"success": False, "error": "Access denied."}), 403

    if request.method == "GET":
        analyses = [_serialize_analysis(a, include_patient=False) for a in patient.analyses.all()]
        return jsonify({
            "patient": _serialize_patient(patient),
            "analyses": analyses,
        }), 200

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
        return jsonify({"success": False, "error": "Database error while deleting patient record."}), 500

    for scan_f, prep_f, cam_f in files_to_delete:
        app_mod.delete_private_file(current_app.config["SCANS_DIR"], scan_f)
        app_mod.delete_private_file(current_app.config["PREPROC_DIR"], prep_f)
        app_mod.delete_private_file(current_app.config["GRADCAM_DIR"], cam_f)

    return jsonify({
        "success": True,
        "message": "Patient record and all associated scan files were permanently deleted.",
    }), 200


@api_bp.route("/history", methods=["GET"])
def api_history():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    if user.role != "radiologist":
        return jsonify({"success": False, "error": "Clinician privileges required."}), 403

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
    return jsonify({
        "analyses": [_serialize_analysis(a) for a in pagination.items],
        "pagination": {
            "page": pagination.page,
            "pages": pagination.pages,
            "total": pagination.total,
            "has_prev": pagination.has_prev,
            "has_next": pagination.has_next,
            "prev_num": pagination.prev_num,
            "next_num": pagination.next_num,
        },
        "stats": stats,
    }), 200


@api_bp.route("/analyze-context", methods=["GET"])
def api_analyze_context():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    if user.role != "radiologist":
        return jsonify({"success": False, "error": "Clinician privileges required."}), 403

    patient_uid = request.args.get("patient_uid", "").strip()
    patient = None
    if patient_uid:
        patient = Patient.query.filter_by(patient_uid=patient_uid).first()
        if patient and not app_mod._owns_patient(patient, user):
            return jsonify({"success": False, "error": "Access denied."}), 403

    patients_list = (
        Patient.query.filter_by(created_by_user_id=user.id)
        .order_by(Patient.created_at.desc())
        .limit(50)
        .all()
    )
    max_mb = current_app.config.get("MAX_UPLOAD_MB", 25)
    mb_label = f"{int(max_mb)}" if float(max_mb).is_integer() else f"{float(max_mb):.1f}"
    return jsonify({
        "patient": _serialize_patient(patient) if patient else None,
        "patients_list": [_serialize_patient(p) for p in patients_list],
        "max_upload_bytes": current_app.config.get("MAX_CONTENT_LENGTH", 25 * 1024 * 1024),
        "max_upload_mb": mb_label,
    }), 200


@api_bp.route("/predict", methods=["POST"])
def api_predict():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    if user.role != "radiologist":
        return jsonify({"success": False, "error": "Clinician privileges required."}), 403

    patient_uid = request.form.get("patient_uid", "").strip()
    image_mode = request.form.get("image_mode", "auto").strip()
    file = request.files.get("file")

    payload, status_code = app_mod.execute_scan_inspection(
        user=user,
        patient_uid=patient_uid,
        file_storage=file,
        image_mode=image_mode,
        include_serialized=True,
    )
    return jsonify(payload), status_code


@api_bp.route("/results/<analysis_uid>", methods=["GET"])
def api_view_result(analysis_uid):
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    analysis = Analysis.query.filter_by(analysis_uid=analysis_uid).first()
    if analysis is None:
        return jsonify({"success": False, "error": "Inspection report not found."}), 404
    if not app_mod._owns_patient(analysis.patient, user):
        return jsonify({"success": False, "error": "Access denied."}), 403

    resp = jsonify({
        "analysis": _serialize_analysis(analysis, include_patient=True),
        "patient": _serialize_patient(analysis.patient) if analysis.patient else None,
    })
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp, 200


@api_bp.route("/results/<analysis_uid>/confirm", methods=["POST"])
def api_confirm_result(analysis_uid):
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    analysis = Analysis.query.filter_by(analysis_uid=analysis_uid).first()
    if analysis is None:
        return jsonify({"success": False, "error": "Inspection report not found."}), 404
    if not app_mod._owns_patient(analysis.patient, user):
        return jsonify({"success": False, "error": "Access denied."}), 403

    payload = request.get_json(silent=True) or {}
    notes = str(payload.get("notes", "")).strip()
    try:
        analysis.analysis_status = "confirmed"
        if notes:
            analysis.notes = notes
        db.session.commit()
        return jsonify({
            "success": True,
            "message": "Inspection report confirmed and saved to patient record.",
            "analysis": _serialize_analysis(analysis, include_patient=True),
        }), 200
    except Exception:
        db.session.rollback()
        return jsonify({"success": False, "error": "Database error while saving inspection report."}), 500


@api_bp.route("/secure-media/<analysis_uid>/<kind>", methods=["GET"])
def api_secure_media(analysis_uid, kind):
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    return app_mod.serve_private_media_response(user, analysis_uid, kind)


@api_bp.route("/settings", methods=["GET"])
def api_settings():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    return jsonify({"user": _serialize_user(user)}), 200


@api_bp.route("/settings/password", methods=["POST"])
def api_update_password():
    app_mod = _app_helpers()
    user = app_mod.get_current_user()
    if user is None:
        return jsonify({"success": False, "error": "Authentication required."}), 401

    payload = request.get_json(silent=True) or {}
    current_pw = str(payload.get("current_password", ""))
    new_pw = str(payload.get("new_password", ""))
    confirm_pw = str(payload.get("confirm_password", ""))
    pw_err = app_mod._validate_password_strength(new_pw)

    if not user.check_password(current_pw):
        return jsonify({"success": False, "error": "Current password is incorrect."}), 400
    if pw_err:
        return jsonify({"success": False, "error": pw_err}), 400
    if new_pw != confirm_pw:
        return jsonify({"success": False, "error": "New password and confirmation do not match."}), 400

    try:
        user.set_password(new_pw)
        db.session.commit()
        new_token = app_mod.issue_auth_token(user, remember_me=True)
        return jsonify({
            "success": True,
            "message": "Password updated successfully.",
            "token": new_token,
        }), 200
    except Exception:
        db.session.rollback()
        return jsonify({"success": False, "error": "Database error while updating password."}), 500


@api_bp.route("/metrics", methods=["GET"])
def api_metrics():
    app_mod = _app_helpers()
    return jsonify({"metrics": app_mod._load_dashboard_metrics()}), 200
