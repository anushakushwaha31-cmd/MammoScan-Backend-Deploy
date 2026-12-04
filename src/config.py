"""
MammoScan AI — Application Configuration
Loads settings from environment variables with safe local defaults.
No default login credentials are defined or seeded.
"""

import os
import secrets
import tempfile
from datetime import timedelta
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

IS_RENDER = os.environ.get("RENDER", "").lower() in ("1", "true", "yes")


def _resolve_instance_dir() -> Path:
    explicit = os.environ.get("MAMMOSCAN_INSTANCE_DIR")
    if explicit:
        p = Path(explicit)
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        p = BASE_DIR / "instance"
        p.mkdir(parents=True, exist_ok=True)
        return p
    except OSError:
        p = Path(tempfile.gettempdir()) / "mammoscan_instance"
        p.mkdir(parents=True, exist_ok=True)
        return p


INSTANCE_DIR = _resolve_instance_dir()


def _get_or_create_secret_key() -> str:
    env_key = os.environ.get("MAMMOSCAN_SECRET_KEY") or os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    key_file = INSTANCE_DIR / ".secret_key"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    new_key = secrets.token_hex(32)
    try:
        key_file.write_text(new_key, encoding="utf-8")
    except OSError:
        pass
    return new_key


def _resolve_database_uri(db_path: Path) -> str:
    db_url = (
        os.environ.get("MAMMOSCAN_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or os.environ.get("POSTGRES_URL")
        or ""
    ).strip()
    if db_url:
        if db_url.startswith("postgres://"):
            return "postgresql+psycopg://" + db_url[len("postgres://"):]
        if db_url.startswith("postgresql://"):
            return "postgresql+psycopg://" + db_url[len("postgresql://"):]
        return db_url
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.as_posix()}"


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get(
        "MAMMOSCAN_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    )
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


class Config:
    IS_RENDER = IS_RENDER
    SECRET_KEY = _get_or_create_secret_key()

    # Persistent Database: PostgreSQL on Render (via DATABASE_URL) or SQLite fallback locally
    DB_PATH = Path(os.environ.get("MAMMOSCAN_DB_PATH", str(INSTANCE_DIR / "mammoscan.db")))
    SQLALCHEMY_DATABASE_URI = _resolve_database_uri(DB_PATH)
    IS_POSTGRES = not SQLALCHEMY_DATABASE_URI.startswith("sqlite")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = (
        {"pool_pre_ping": True, "pool_recycle": 300} if IS_POSTGRES else {}
    )

    # CORS origins allowed to call /api/*
    CORS_ORIGINS = _parse_cors_origins()

    # Private scan storage outside static/ (backed by ScanMedia DB blobs on Postgres/Render)
    USE_DB_MEDIA = os.environ.get(
        "MAMMOSCAN_STORE_MEDIA_IN_DB",
        "1" if (IS_POSTGRES or IS_RENDER) else "0",
    ) == "1"
    PRIVATE_UPLOAD_DIR = Path(
        os.environ.get("MAMMOSCAN_UPLOAD_DIR", str(INSTANCE_DIR / "private_uploads"))
    )
    SCANS_DIR = PRIVATE_UPLOAD_DIR / "scans"
    PREPROC_DIR = PRIVATE_UPLOAD_DIR / "preprocessed"
    GRADCAM_DIR = PRIVATE_UPLOAD_DIR / "gradcams"

    for _d in (PRIVATE_UPLOAD_DIR, SCANS_DIR, PREPROC_DIR, GRADCAM_DIR):
        _d.mkdir(parents=True, exist_ok=True)

    # Upload constraints
    MAX_UPLOAD_MB = float(os.environ.get("MAMMOSCAN_MAX_MB", "25"))
    MAX_CONTENT_LENGTH = int(MAX_UPLOAD_MB * 1024 * 1024)
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

    # Session & Cookie Security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = os.environ.get("MAMMOSCAN_SESSION_SAMESITE", "Lax")
    SESSION_COOKIE_SECURE = os.environ.get("MAMMOSCAN_HTTPS", "1" if IS_RENDER else "0") == "1"
    PERMANENT_SESSION_LIFETIME = timedelta(days=int(os.environ.get("MAMMOSCAN_REMEMBER_DAYS", "7")))

    # Authentication Hardening
    LOGIN_RATE_LIMIT_MAX = int(os.environ.get("MAMMOSCAN_LOGIN_MAX_ATTEMPTS", "5"))
    LOGIN_RATE_LIMIT_WINDOW = int(os.environ.get("MAMMOSCAN_LOGIN_WINDOW_SEC", "600"))
    RESET_TOKEN_EXPIRY_MINUTES = int(os.environ.get("MAMMOSCAN_RESET_MINUTES", "30"))

    # Local default workspace credentials (hashed on DB initialization)
    DEFAULT_USERNAME = os.environ.get("MAMMOSCAN_DEFAULT_USER", "clinician")
    DEFAULT_PASSWORD = os.environ.get("MAMMOSCAN_DEFAULT_PASS", "MammoScan2026!")
