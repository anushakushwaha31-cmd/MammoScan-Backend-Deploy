"""
MammoScan AI — Secure One-Time Initial Administrator Setup
===========================================================
Creates an administrator account without any hardcoded credentials.

Usage (interactive prompt):
    python create_admin.py

Usage (non-interactive via environment variables):
    MAMMOSCAN_INIT_ADMIN_NAME="Dr. Admin"
    MAMMOSCAN_INIT_ADMIN_EMAIL="admin@hospital.org"
    MAMMOSCAN_INIT_ADMIN_PASS="<strong-password>"
    python create_admin.py
"""

import getpass
import os
import re
import sys

from app import app
from src.models import db, User, generate_user_uid, utcnow

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_strong_password(pw: str) -> str | None:
    if len(pw) < 10:
        return "Administrator password must be at least 10 characters long."
    if not any(c.isupper() for c in pw):
        return "Administrator password must include at least one uppercase letter."
    if not any(c.islower() for c in pw):
        return "Administrator password must include at least one lowercase letter."
    if not any(c.isdigit() for c in pw):
        return "Administrator password must include at least one digit."
    if not any(not c.isalnum() for c in pw):
        return "Administrator password must include at least one special character."
    return None


def create_initial_admin(full_name: str, email: str, password: str, target_app=None) -> User:
    email_clean = email.strip().lower()
    if len(full_name.strip()) < 2:
        raise ValueError("Full name must be at least 2 characters.")
    if not EMAIL_RE.match(email_clean):
        raise ValueError("Please provide a valid professional email address.")
    pw_err = validate_strong_password(password)
    if pw_err:
        raise ValueError(pw_err)

    flask_app = target_app if target_app is not None else app
    with flask_app.app_context():
        existing = User.query.filter(
            db.func.lower(User.email) == email_clean
        ).first()
        if existing is not None:
            raise ValueError(f"An account with email '{email_clean}' already exists.")

        admin = User(
            user_uid=generate_user_uid("administrator"),
            username=email_clean,
            full_name=full_name.strip(),
            email=email_clean,
            role="administrator",
            account_status="approved",
            verification_status="verified",
            terms_accepted=True,
            approved_at=utcnow(),
        )
        admin.set_password(password)
        db.session.add(admin)
        db.session.commit()
        return admin


def main():
    full_name = os.environ.get("MAMMOSCAN_INIT_ADMIN_NAME", "").strip()
    email = os.environ.get("MAMMOSCAN_INIT_ADMIN_EMAIL", "").strip()
    password = os.environ.get("MAMMOSCAN_INIT_ADMIN_PASS", "")

    if not full_name:
        full_name = input("Administrator Full Name: ").strip()
    if not email:
        email = input("Administrator Email: ").strip()
    if not password:
        password = getpass.getpass("Administrator Password (min 10 chars, upper/lower/digit/symbol): ")
        confirm = getpass.getpass("Confirm Administrator Password: ")
        if password != confirm:
            print("Error: Passwords do not match.", file=sys.stderr)
            sys.exit(1)

    try:
        admin = create_initial_admin(full_name, email, password)
        print(f"Administrator account created successfully ({admin.user_uid} — {admin.email}).")
    except ValueError as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
