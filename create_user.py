"""
MammoScan AI — Secure Workspace Account Creation CLI
====================================================
Creates an active workspace account with a user-chosen password
(no hardcoded credentials).

Usage (interactive prompt):
    python create_user.py

Usage (environment variables):
    MAMMOSCAN_USER_NAME="Dr. Name"
    MAMMOSCAN_USER_EMAIL="doctor@clinic.org"
    MAMMOSCAN_USER_PASS="<strong-password>"
    python create_user.py
"""

import getpass
import os
import re
import sys

from app import app, _validate_password_strength
from src.models import db, User, generate_user_uid, utcnow

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def create_workspace_user(full_name: str, email: str, password: str, clinic: str = "Primary Imaging Clinic") -> User:
    email_clean = email.strip().lower()
    if len(full_name.strip()) < 2:
        raise ValueError("Full name must be at least 2 characters.")
    if not EMAIL_RE.match(email_clean):
        raise ValueError("Please provide a valid email address.")
    pw_err = _validate_password_strength(password)
    if pw_err:
        raise ValueError(pw_err)

    with app.app_context():
        existing = User.query.filter(db.func.lower(User.email) == email_clean).first()
        if existing is not None:
            raise ValueError(f"An account with email '{email_clean}' already exists.")

        user = User(
            user_uid=generate_user_uid("radiologist"),
            username=email_clean,
            full_name=full_name.strip(),
            email=email_clean,
            role="radiologist",
            hospital_clinic=clinic.strip() or "Primary Imaging Clinic",
            terms_accepted=True,
            account_status="approved",
            verification_status="verified",
            approved_at=utcnow(),
        )
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        return user


def main():
    full_name = os.environ.get("MAMMOSCAN_USER_NAME", "").strip()
    email = os.environ.get("MAMMOSCAN_USER_EMAIL", "").strip()
    password = os.environ.get("MAMMOSCAN_USER_PASS", "")

    if not full_name:
        full_name = input("Full Name: ").strip()
    if not email:
        email = input("Email Address: ").strip()
    if not password:
        password = getpass.getpass("Password (min 8 chars, upper, lower, number): ")
        confirm = getpass.getpass("Confirm Password: ")
        if password != confirm:
            print("Error: Passwords do not match.", file=sys.stderr)
            sys.exit(1)

    try:
        user = create_workspace_user(full_name, email, password)
        print(f"Workspace account ready ({user.email}). Sign in at http://localhost:5000/login")
    except ValueError as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
