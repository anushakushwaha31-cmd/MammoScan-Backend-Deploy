"""
End-to-end verification tests for MammoScan AI Simplified Signup & Login,
Ownership RBAC, Patient Workflow, and Mammogram Analysis Workflows.
Uses an isolated temporary database and private upload directory so production data is untouched.
"""

import io
import sqlite3
import sys
import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))


@pytest.fixture()
def client_env(tmp_path, monkeypatch):
    db_file = tmp_path / "test_mammoscan.db"
    upload_dir = tmp_path / "private_uploads"
    monkeypatch.setenv("MAMMOSCAN_DB_PATH", str(db_file))
    monkeypatch.setenv("MAMMOSCAN_UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MAMMOSCAN_SECRET_KEY", "test-secret-key-not-for-prod-123456")

    import src.config as cfg
    importlib.reload(cfg)
    import app as app_mod
    importlib.reload(app_mod)

    app_mod.app.config["TESTING"] = True
    with app_mod._rate_lock:
        app_mod._LOGIN_ATTEMPTS.clear()
    client = app_mod.app.test_client()
    return client, app_mod, db_file, upload_dir


def _extract_csrf(html_bytes: bytes) -> str:
    text = html_bytes.decode("utf-8", errors="ignore")
    marker = 'name="csrf_token" value="'
    if marker in text:
        return text.split(marker, 1)[1].split('"', 1)[0]
    marker2 = 'id="csrf-token-input" value="'
    if marker2 in text:
        return text.split(marker2, 1)[1].split('"', 1)[0]
    return ""


def _login_user(client, identifier, password):
    r = client.get("/login")
    token = _extract_csrf(r.data)
    return client.post(
        "/login",
        data={"identifier": identifier, "password": password, "csrf_token": token},
        follow_redirects=True,
    )


def _signup_user(
    client,
    full_name="Dr. Asha Verma",
    username="ashaverma",
    email="asha.verma@clinic-test.org",
    password="RadStrong#2026",
    confirm_password=None,
):
    r = client.get("/signup")
    token = _extract_csrf(r.data)
    return client.post(
        "/signup",
        data={
            "csrf_token": token,
            "full_name": full_name,
            "username": username,
            "email": email,
            "password": password,
            "confirm_password": confirm_password if confirm_password is not None else password,
        },
        follow_redirects=True,
    )


def _make_png_bytes(w=224, h=224, dark_border=False) -> bytes:
    arr = np.random.randint(80, 210, (h, w), dtype=np.uint8)
    if dark_border:
        arr[:, :] = 5
        arr[h // 4 : 3 * h // 4, w // 6 : 2 * w // 3] = 160
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def test_default_login_and_unauth_blocked(client_env):
    client, app_mod, _db, _up = client_env

    # 1. Split-screen login & signup page checks (no verification/approval or ML metrics clutter)
    r = client.get("/login")
    assert r.status_code == 200
    assert b"AI-Assisted Mammogram Analysis" in r.data
    assert b"Welcome Back" in r.data
    assert b"Sign in to access MammoScan AI" in r.data
    assert b'name="identifier"' in r.data
    assert b'name="password"' in r.data
    assert b'data-pw-toggle="login-password"' in r.data
    assert b"Forgot password?" in r.data
    assert b"Sign Up" in r.data
    assert b"MammoScan" in r.data
    assert b"theme-toggle-btn" in r.data
    assert b"Register Radiologist" not in r.data
    assert b"AUROC" not in r.data

    s = client.get("/signup")
    assert s.status_code == 200
    assert b"Create Your Account" in s.data
    assert b"Get started with MammoScan AI" in s.data
    assert b'name="full_name"' in s.data
    assert b'name="username"' in s.data
    assert b'name="email"' in s.data
    assert b'name="password"' in s.data
    assert b'name="confirm_password"' in s.data
    assert b"licensing_authority" not in s.data
    assert b"medical_registration_number" not in s.data

    # 2. Protected routes must reject unauthenticated users
    for route in ["/register", "/upload", "/analyze", "/patients", "/history", "/settings"]:
        res = client.get(route)
        assert res.status_code == 302
        assert "/login" in res.headers["Location"]

    # 3. Public landing view exposes no patient records
    home = client.get("/")
    assert home.status_code == 200
    assert b"Registered Patients" not in home.data

    # 4. Invalid login shows clear error
    token = _extract_csrf(r.data)
    res_bad = client.post(
        "/login",
        data={"identifier": "clinician", "password": "WrongPassword1", "csrf_token": token},
        follow_redirects=True,
    )
    assert b"Invalid email/username or password" in res_bad.data
    assert b"Sign Out" not in res_bad.data

    # 5. Default credentials still work (hashed in DB) and redirect to dashboard
    with app_mod.app.app_context():
        u = app_mod.User.query.filter_by(username="clinician").first()
        assert u is not None
        assert u.password_hash != "MammoScan2026!"
        assert u.check_password("MammoScan2026!")

    r2 = client.get("/login")
    res_ok = client.post(
        "/login",
        data={"identifier": "clinician", "password": "MammoScan2026!", "csrf_token": _extract_csrf(r2.data)},
        follow_redirects=False,
    )
    assert res_ok.status_code == 302
    assert res_ok.headers["Location"].endswith("/")
    dash = client.get("/")
    assert dash.status_code == 200
    assert b"Sign Out" in dash.data

    # 6. Logout invalidates session
    client.get("/logout")
    assert client.get("/patients").status_code == 302


def test_simple_signup_immediate_login_validation_and_reset(client_env):
    client, app_mod, _db, _up = client_env

    # 1. Signup validation rejects password mismatch
    bad_pw = _signup_user(client, username="baduser", email="bad@clinic-test.org", confirm_password="Mismatch#1")
    assert b"Password confirmation does not match" in bad_pw.data

    # 2. Valid signup creates active account immediately with NO pending verification page
    reg_res = _signup_user(client)
    assert reg_res.status_code == 200
    assert b"Account created successfully" in reg_res.data
    assert b"Pending Verification" not in reg_res.data
    assert b"Awaiting Administrator Approval" not in reg_res.data

    with app_mod.app.app_context():
        user = app_mod.User.query.filter_by(username="ashaverma").first()
        assert user is not None
        assert user.email == "asha.verma@clinic-test.org"
        assert user.account_status == "approved"
        assert user.is_approved_active is True
        assert user.password_hash != "RadStrong#2026"
        assert user.check_password("RadStrong#2026")

    # 3. Duplicate username & email validation
    dup_res = _signup_user(client, username="ashaverma", email="asha.verma@clinic-test.org")
    assert b"already taken" in dup_res.data
    assert b"already exists" in dup_res.data

    # 4. Immediate login with newly created username -> redirects to dashboard
    r_login = client.get("/login")
    redir_res = client.post(
        "/login",
        data={"identifier": "ashaverma", "password": "RadStrong#2026", "csrf_token": _extract_csrf(r_login.data)},
        follow_redirects=False,
    )
    assert redir_res.status_code == 302
    assert redir_res.headers["Location"].endswith("/")
    dash = client.get("/")
    assert dash.status_code == 200
    assert b"Sign Out" in dash.data
    assert b"Dr. Asha Verma" in dash.data

    # 5. Logout & wrong password check
    client.get("/logout")
    assert client.get("/patients").status_code == 302
    wrong_pw = _login_user(client, "ashaverma", "IncorrectPass#1")
    assert b"Invalid email/username or password" in wrong_pw.data

    # 6. Password reset token flow still works
    forgot_res = client.post(
        "/forgot-password",
        data={"csrf_token": _extract_csrf(client.get("/forgot-password").data), "email": "unknown@no-such-domain.org"},
    )
    assert b"If an active account matches" in forgot_res.data

    with app_mod.app.app_context():
        u = app_mod.User.query.filter_by(email="asha.verma@clinic-test.org").first()
        raw_tok = app_mod.PasswordResetToken.issue_for_user(u, expiry_minutes=30)
        app_mod.db.session.commit()

    reset_page = client.get(f"/reset-password/{raw_tok}")
    assert reset_page.status_code == 200
    rcsr = _extract_csrf(reset_page.data)
    done_reset = client.post(
        f"/reset-password/{raw_tok}",
        data={"csrf_token": rcsr, "new_password": "NewRadPass#2026", "confirm_password": "NewRadPass#2026"},
        follow_redirects=True,
    )
    assert b"Your password has been updated" in done_reset.data
    assert b"invalid or has expired" in client.get(f"/reset-password/{raw_tok}").data

    # Login works with email + new password
    assert b"Sign Out" in _login_user(client, "asha.verma@clinic-test.org", "NewRadPass#2026").data


def test_login_rate_limiting_and_product_language(client_env):
    client, app_mod, _db, _up = client_env
    _signup_user(client, username="radrate", email="rad.rate@clinic-test.org")

    # Exceed failed login attempts -> 429 lockout
    for _ in range(5):
        tok = _extract_csrf(client.get("/login").data)
        client.post("/login", data={"identifier": "radrate", "password": "WrongPassword1", "csrf_token": tok})
    tok = _extract_csrf(client.get("/login").data)
    locked = client.post("/login", data={"identifier": "radrate", "password": "WrongPassword1", "csrf_token": tok})
    assert locked.status_code == 429
    assert b"Too many failed sign-in attempts" in locked.data

    with app_mod._rate_lock:
        app_mod._LOGIN_ATTEMPTS.clear()

    _login_user(client, "radrate", "RadStrong#2026")
    for route in ["/", "/register", "/upload", "/analyze", "/patients", "/history", "/settings", "/performance", "/methodology"]:
        res = client.get(route)
        assert res.status_code == 200, f"Route {route} failed"
        assert b"theme-toggle-btn" in res.data
        html_lower = res.data.decode("utf-8", errors="ignore").lower()
        for forbidden in ["auroc", "pr-auc", "convnext", "efficientnet", "brier", "rmse", "youden", "expa_convnext", "cbis-ddsm", "grad-cam", "clahe", "otsu"]:
            assert forbidden not in html_lower, f"Forbidden ML term '{forbidden}' found on {route}"


def test_patient_ownership_isolation_and_full_clinical_workflow(client_env):
    client, app_mod, _db, upload_dir = client_env

    _signup_user(client, full_name="Dr. Rad One", username="rad1", email="rad1@clinic-test.org")
    _signup_user(client, full_name="Dr. Rad Two", username="rad2", email="rad2@clinic-test.org")

    _login_user(client, "rad1", "RadStrong#2026")
    csrf = _extract_csrf(client.get("/register").data)
    res_reg = client.post(
        "/register",
        data={"csrf_token": csrf, "full_name": "Meera Rao", "age": "52", "hospital_patient_id": "HOSP-777", "consent_status": "on"},
        follow_redirects=True,
    )
    assert res_reg.status_code == 200
    with app_mod.app.app_context():
        pt = app_mod.Patient.query.filter_by(full_name="Meera Rao").first()
        assert pt is not None
        puid = pt.patient_uid

    acsr = _extract_csrf(client.get(f"/analyze?patient_uid={puid}").data)
    ok_pred = client.post(
        "/predict",
        data={"csrf_token": acsr, "patient_uid": puid, "image_mode": "roi_crop", "file": (io.BytesIO(_make_png_bytes()), "Meera_Rao_secret.png")},
        content_type="multipart/form-data",
    )
    assert ok_pred.status_code == 200
    auid = ok_pred.get_json()["analysis_uid"]

    with app_mod.app.app_context():
        an = app_mod.Analysis.query.filter_by(analysis_uid=auid).first()
        assert "Meera" not in an.secure_image_path
        scan_file = upload_dir / "scans" / an.secure_image_path
        assert scan_file.exists()
        cam_file = (upload_dir / "gradcams" / an.gradcam_path) if an.gradcam_path else None
        if an.predicted_class == "MALIGNANT":
            assert cam_file is not None and cam_file.exists()
        else:
            assert an.gradcam_path is None

    res_page = client.get(f"/results/{auid}")
    assert res_page.status_code == 200
    assert b"AI-Estimated Malignancy Probability" in res_page.data
    rcsr = _extract_csrf(res_page.data)
    conf = client.post(f"/results/{auid}/confirm", data={"csrf_token": rcsr, "notes": "Verified"}, follow_redirects=True)
    assert b"Saved Report" in conf.data
    assert client.get(f"/static/{an.secure_image_path}").status_code == 404
    assert client.get(f"/secure-media/{auid}/scan").status_code == 200

    # User 2 must NOT be able to access User 1's patient or scan
    client.get("/logout")
    _login_user(client, "rad2", "RadStrong#2026")
    assert b"Meera Rao" not in client.get("/patients").data
    assert client.get(f"/patients/{puid}").status_code == 403
    assert client.get(f"/results/{auid}").status_code == 403
    assert client.get(f"/secure-media/{auid}/scan").status_code == 403

    # User 1 deletes patient & files
    client.get("/logout")
    _login_user(client, "rad1", "RadStrong#2026")
    dcsr = _extract_csrf(client.get(f"/patients/{puid}").data)
    del_res = client.post(f"/patients/{puid}/delete", data={"csrf_token": dcsr}, follow_redirects=True)
    assert b"permanently deleted" in del_res.data
    assert not scan_file.exists()
    if cam_file is not None:
        assert not cam_file.exists()


def test_real_validation_benign_malignant_and_legacy_migration(client_env):
    import pandas as pd
    client, app_mod, db_file, upload_dir = client_env
    _signup_user(client, username="radval", email="rad.val@clinic-test.org")
    _login_user(client, "radval", "RadStrong#2026")

    manifest = BASE_DIR / "outputs" / "improvement" / "roi_manifest.csv"
    df = pd.read_csv(manifest)
    val = df[df["split"] == "val"]
    ben_path = BASE_DIR / val[val["patient_id"] == "P_01769"].iloc[0]["local_jpeg"]
    mal_high_path = BASE_DIR / val[val["patient_id"] == "P_01833"].iloc[0]["local_jpeg"]

    c = _extract_csrf(client.get("/register").data)
    client.post("/register", data={"csrf_token": c, "full_name": "Validation Case", "age": "55", "consent_status": "on"})
    with app_mod.app.app_context():
        puid = app_mod.Patient.query.filter_by(full_name="Validation Case").first().patient_uid

    def _run_scan(img_path):
        tok = _extract_csrf(client.get(f"/analyze?patient_uid={puid}").data)
        with open(img_path, "rb") as f:
            res = client.post(
                "/predict",
                data={"csrf_token": tok, "patient_uid": puid, "image_mode": "auto", "file": (f, img_path.name)},
                content_type="multipart/form-data",
            )
        assert res.status_code == 200
        return res.get_json()["analysis_uid"]

    uid_ben = _run_scan(ben_path)
    uid_mal = _run_scan(mal_high_path)

    with app_mod.app.app_context():
        a_ben = app_mod.Analysis.query.filter_by(analysis_uid=uid_ben).first()
        a_mal = app_mod.Analysis.query.filter_by(analysis_uid=uid_mal).first()
        assert a_ben.predicted_class == "BENIGN"
        assert a_ben.gradcam_path is None
        assert a_mal.predicted_class == "MALIGNANT"
        assert a_mal.malignancy_probability >= 0.60
        assert a_mal.gradcam_path is not None
        mal_cam_file = upload_dir / "gradcams" / a_mal.gradcam_path
        mal_scan_file = upload_dir / "scans" / a_mal.secure_image_path
        assert mal_cam_file.exists()
        with Image.open(mal_scan_file) as orig_im, Image.open(mal_cam_file) as cam_im:
            assert orig_im.size == cam_im.size

    ben_html = client.get(f"/results/{uid_ben}").data
    assert b"AI Attention Visualization" in ben_html
    assert b"No malignant-focused visualization is displayed for this scan." in ben_html
    assert f"/secure-media/{uid_ben}/gradcam".encode() not in ben_html
    assert client.get(f"/secure-media/{uid_ben}/scan").status_code == 200
    assert client.get(f"/secure-media/{uid_ben}/gradcam").status_code == 404

    mal_html = client.get(f"/results/{uid_mal}").data
    assert b"AI Attention Visualization" in mal_html
    assert b"This visualization highlights image regions that influenced the AI model. It is not a confirmed cancer boundary or medical diagnosis." in mal_html
    assert f"/secure-media/{uid_mal}/gradcam".encode() in mal_html
    assert client.get(f"/secure-media/{uid_mal}/scan").status_code == 200
    assert client.get(f"/secure-media/{uid_mal}/gradcam").status_code == 200

    app_mod.init_db(app_mod.app)
    conn = sqlite3.connect(str(db_file))
    assert conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0] == 2
    conn.close()
