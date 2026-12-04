"""
MammoScan AI — SQLAlchemy Database Models & Non-Destructive Schema Migration
"""

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()

VALID_ROLES = ("administrator", "radiologist")
VALID_ACCOUNT_STATUSES = ("pending_verification", "approved", "rejected", "suspended")
VALID_VERIFICATION_STATUSES = ("pending", "verified", "rejected")


def utcnow():
    return datetime.now(timezone.utc)


def generate_user_uid(role: str = "radiologist") -> str:
    stamp = utcnow().strftime("%Y%m%d")
    short = uuid.uuid4().hex[:6].upper()
    prefix = "MS-ADM" if role == "administrator" else "MS-RAD"
    return f"{prefix}-{stamp}-{short}"


def generate_patient_uid() -> str:
    stamp = utcnow().strftime("%Y%m%d")
    short = uuid.uuid4().hex[:6].upper()
    return f"MS-PT-{stamp}-{short}"


def generate_analysis_uid() -> str:
    stamp = utcnow().strftime("%Y%m%d")
    short = uuid.uuid4().hex[:6].upper()
    return f"MS-AN-{stamp}-{short}"


def hash_reset_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    user_uid = db.Column(db.String(32), unique=True, nullable=True, index=True, default=lambda: generate_user_uid("radiologist"))
    username = db.Column(db.String(64), unique=True, nullable=True, index=True)
    full_name = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=True, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(40), nullable=False, default="radiologist", index=True)

    # Professional verification fields
    medical_registration_number = db.Column(db.String(80), nullable=True, index=True)
    licensing_authority = db.Column(db.String(150), nullable=True)
    qualification = db.Column(db.String(150), nullable=True)
    hospital_clinic = db.Column(db.String(150), nullable=True)
    contact_number = db.Column(db.String(32), nullable=True)
    terms_accepted = db.Column(db.Boolean, nullable=False, default=False)

    # Account lifecycle status (immediately active on creation)
    account_status = db.Column(db.String(32), nullable=False, default="approved", index=True)
    verification_status = db.Column(db.String(32), nullable=False, default="verified", index=True)
    status_reason = db.Column(db.Text, nullable=True)

    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)
    approved_at = db.Column(db.DateTime(timezone=True), nullable=True)
    approved_by = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)

    approver = db.relationship("User", remote_side=[id], uselist=False)
    reset_tokens = db.relationship(
        "PasswordResetToken",
        backref="user",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        if not self.password_hash or not raw_password:
            return False
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_approved_active(self) -> bool:
        return self.account_status not in ("rejected", "suspended")


class PasswordResetToken(db.Model):
    __tablename__ = "password_reset_tokens"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_hash = db.Column(db.String(128), unique=True, nullable=False, index=True)
    expires_at = db.Column(db.DateTime(timezone=True), nullable=False)
    used = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)

    @classmethod
    def issue_for_user(cls, user: User, expiry_minutes: int = 30) -> str:
        # Invalidate previous unused tokens for this user
        cls.query.filter_by(user_id=user.id, used=False).update({"used": True})
        raw_token = secrets.token_urlsafe(32)
        rec = cls(
            user_id=user.id,
            token_hash=hash_reset_token(raw_token),
            expires_at=utcnow() + timedelta(minutes=expiry_minutes),
            used=False,
        )
        db.session.add(rec)
        return raw_token

    @property
    def is_valid(self) -> bool:
        exp = self.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return (not self.used) and (exp > utcnow())


class Patient(db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    patient_uid = db.Column(db.String(32), unique=True, nullable=False, index=True, default=generate_patient_uid)
    created_by_user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    clinic_name = db.Column(db.String(150), nullable=True)

    full_name = db.Column(db.String(150), nullable=False, index=True)
    age = db.Column(db.Integer, nullable=False)
    phone = db.Column(db.String(32), nullable=True)
    email = db.Column(db.String(150), nullable=True)
    hospital_patient_id = db.Column(db.String(64), nullable=True, index=True)
    clinical_notes = db.Column(db.Text, nullable=True)
    previous_breast_history = db.Column(db.Text, nullable=True)
    consent_status = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    owner = db.relationship("User", foreign_keys=[created_by_user_id])
    analyses = db.relationship(
        "Analysis",
        backref="patient",
        lazy="dynamic",
        cascade="all, delete-orphan",
        order_by="Analysis.created_at.desc()",
    )


class Analysis(db.Model):
    __tablename__ = "analyses"

    id = db.Column(db.Integer, primary_key=True)
    analysis_uid = db.Column(db.String(32), unique=True, nullable=False, index=True, default=generate_analysis_uid)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True)
    created_by_user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)

    image_filename = db.Column(db.String(120), nullable=False)
    secure_image_path = db.Column(db.String(255), nullable=False)
    preprocessed_path = db.Column(db.String(255), nullable=True)
    gradcam_path = db.Column(db.String(255), nullable=True)

    image_type = db.Column(db.String(32), nullable=False, default="roi_crop")
    image_type_warning = db.Column(db.Text, nullable=True)

    predicted_class = db.Column(db.String(20), nullable=False)
    malignancy_probability = db.Column(db.Float, nullable=False)
    raw_probability = db.Column(db.Float, nullable=False)
    threshold = db.Column(db.Float, nullable=False)
    temperature = db.Column(db.Float, nullable=False, default=1.0)

    model_name = db.Column(db.String(120), nullable=False)
    model_version = db.Column(db.String(80), nullable=False)
    preprocessing_version = db.Column(db.String(80), nullable=False)

    analysis_status = db.Column(db.String(32), nullable=False, default="pending_review")
    notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    media_items = db.relationship(
        "ScanMedia",
        backref="analysis",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )


class ScanMedia(db.Model):
    """Private binary media store (scans, preprocessed PNGs, Grad-CAMs) for persistent cloud deploys."""

    __tablename__ = "scan_media"

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(
        db.Integer,
        db.ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    kind = db.Column(db.String(20), nullable=False)
    content_type = db.Column(db.String(64), nullable=False, default="image/png")
    data = db.Column(db.LargeBinary, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (
        db.UniqueConstraint("analysis_id", "kind", name="uq_scan_media_analysis_kind"),
    )


def _existing_columns(table_name: str) -> set[str]:
    return {col["name"] for col in inspect(db.engine).get_columns(table_name)}


def _add_missing_columns(table_name: str, col_defs: list[tuple[str, str]]) -> None:
    existing = _existing_columns(table_name)
    for col_name, col_sql in col_defs:
        if col_name not in existing:
            db.session.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_sql}"))


def init_db(app) -> None:
    """
    Safely initialize and migrate the database schema without deleting
    existing patient records or analysis history.
    """
    with app.app_context():
        db.create_all()
        dialect = db.engine.dialect.name

        if dialect == "sqlite":
            _add_missing_columns("users", [
                ("user_uid", "VARCHAR(32)"),
                ("email", "VARCHAR(150)"),
                ("medical_registration_number", "VARCHAR(80)"),
                ("licensing_authority", "VARCHAR(150)"),
                ("qualification", "VARCHAR(150)"),
                ("hospital_clinic", "VARCHAR(150)"),
                ("contact_number", "VARCHAR(32)"),
                ("terms_accepted", "BOOLEAN NOT NULL DEFAULT 0"),
                ("account_status", "VARCHAR(32) NOT NULL DEFAULT 'approved'"),
                ("verification_status", "VARCHAR(32) NOT NULL DEFAULT 'verified'"),
                ("status_reason", "TEXT"),
                ("approved_at", "DATETIME"),
                ("approved_by", "INTEGER"),
            ])
            _add_missing_columns("patients", [
                ("created_by_user_id", "INTEGER"),
                ("clinic_name", "VARCHAR(150)"),
            ])
            _add_missing_columns("analyses", [
                ("created_by_user_id", "INTEGER"),
            ])

            db.session.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_user_uid ON users (user_uid)"))
            db.session.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_email ON users (email)"))

        # Seed or activate local default workspace user (hashed password, never plaintext)
        default_username = app.config.get("DEFAULT_USERNAME", "clinician").strip()
        default_password = app.config.get("DEFAULT_PASSWORD", "MammoScan2026!")
        default_user = User.query.filter(
            db.func.lower(User.username) == default_username.lower()
        ).first()

        if default_user is None:
            default_user = User(
                user_uid=generate_user_uid("radiologist"),
                username=default_username,
                full_name="Clinical Research User",
                email=f"{default_username}@mammoscan.local",
                role="radiologist",
                hospital_clinic="MammoScan Workspace",
                terms_accepted=True,
                account_status="approved",
                verification_status="verified",
                approved_at=utcnow(),
            )
            default_user.set_password(default_password)
            db.session.add(default_user)
            db.session.flush()
        else:
            if not default_user.user_uid:
                default_user.user_uid = generate_user_uid("radiologist")
            if not default_user.email:
                default_user.email = f"{default_username}@mammoscan.local"
            default_user.role = "radiologist"
            default_user.terms_accepted = True
            default_user.account_status = "approved"
            default_user.verification_status = "verified"
            default_user.status_reason = None
            default_user.approved_at = default_user.approved_at or utcnow()
            default_user.set_password(default_password)

        # Preserve and associate any legacy unowned records with the default workspace user
        Patient.query.filter(Patient.created_by_user_id.is_(None)).update(
            {"created_by_user_id": default_user.id}, synchronize_session=False
        )
        Analysis.query.filter(Analysis.created_by_user_id.is_(None)).update(
            {"created_by_user_id": default_user.id}, synchronize_session=False
        )

        db.session.commit()
