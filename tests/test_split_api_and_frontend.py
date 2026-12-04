"""
End-to-end verification tests for the split Vercel Frontend + Render Flask REST API
inside MammoScan_Deployment. Uses isolated temporary SQLite/upload paths.
"""

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))


@pytest.fixture()
def api_env(tmp_path, monkeypatch):
    db_file = tmp_path / "split_api_test.db"
    upload_dir = tmp_path / "private_uploads"
    monkeypatch.setenv("MAMMOSCAN_DB_PATH", str(db_file))
    monkeypatch.setenv("MAMMOSCAN_UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MAMMOSCAN_SECRET_KEY", "split-api-test-secret-0123456789abcdef")
    monkeypatch.setenv("MAMMOSCAN_CORS_ORIGINS", "https://mammoscan.vercel.app,http://localhost:3000")
    monkeypatch.setenv("MAMMOSCAN_STORE_MEDIA_IN_DB", "1")

    import src.config as cfg
    importlib.reload(cfg)
    import app as app_mod
    importlib.reload(app_mod)

    app_mod.app.config["TESTING"] = True
    with app_mod._rate_lock:
        app_mod._LOGIN_ATTEMPTS.clear()
    client = app_mod.app.test_client()
    return client, app_mod, db_file, upload_dir


def _auth_header(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Origin": "https://mammoscan.vercel.app"}


def test_health_and_cors_preflight(api_env):
    client, app_mod, _db, _up = api_env
    assert app_mod._pipeline_instance is None

    h = client.get("/health", headers={"Origin": "https://mammoscan.vercel.app"})
    assert h.status_code == 200
    data = h.get_json()
    assert data["status"] == "ok"
    assert data["db"] == "ok"
    assert data["model_loaded"] is False
    assert data["checkpoint_present"] is True
    assert h.headers.get("Access-Control-Allow-Origin") == "https://mammoscan.vercel.app"
    assert h.headers.get("Access-Control-Allow-Credentials") == "true"

    pre = client.options("/api/auth/login", headers={"Origin": "https://mammoscan.vercel.app"})
    assert pre.status_code == 204
    assert pre.headers.get("Access-Control-Allow-Origin") == "https://mammoscan.vercel.app"
    assert "Authorization" in pre.headers.get("Access-Control-Allow-Headers", "")


def test_full_rest_api_clinical_workflow_and_rbac(api_env):
    client, app_mod, _db, upload_dir = api_env

    # 1. Unauthenticated /api/dashboard exposes zero patient records
    pub_dash = client.get("/api/dashboard")
    assert pub_dash.status_code == 200
    assert pub_dash.get_json()["authenticated"] is False

    # 2. Signup two clinicians
    for uname, email, fname in [
        ("radapi1", "radapi1@clinic.org", "Dr. One"),
        ("radapi2", "radapi2@clinic.org", "Dr. Two"),
    ]:
        s_res = client.post(
            "/api/auth/signup",
            json={
                "full_name": fname,
                "username": uname,
                "email": email,
                "password": "RadStrong#2026",
                "confirm_password": "RadStrong#2026",
            },
        )
        assert s_res.status_code == 201
        assert s_res.get_json()["success"] is True

    # 3. Login + Bearer token verification
    bad_login = client.post("/api/auth/login", json={"identifier": "radapi1", "password": "WrongPassword1"})
    assert bad_login.status_code == 401

    ok_login = client.post(
        "/api/auth/login",
        json={"identifier": "radapi1", "password": "RadStrong#2026", "remember_me": True},
        headers={"Origin": "https://mammoscan.vercel.app"},
    )
    assert ok_login.status_code == 200
    tok1 = ok_login.get_json()["token"]
    assert tok1
    assert ok_login.headers.get("Access-Control-Allow-Origin") == "https://mammoscan.vercel.app"

    me = client.get("/api/auth/me", headers=_auth_header(tok1))
    assert me.status_code == 200
    assert me.get_json()["authenticated"] is True
    assert me.get_json()["user"]["username"] == "radapi1"

    # Login user 2
    tok2 = client.post("/api/auth/login", json={"identifier": "radapi2", "password": "RadStrong#2026"}).get_json()["token"]

    # 4. Patient registration + duplicate check
    p_res = client.post(
        "/api/patients",
        headers=_auth_header(tok1),
        json={
            "full_name": "Kavita Nair",
            "age": "54",
            "hospital_patient_id": "MRN-API-101",
            "clinical_notes": "Screening recall",
            "consent_status": True,
        },
    )
    assert p_res.status_code == 201
    puid = p_res.get_json()["patient"]["patient_uid"]

    dup = client.post(
        "/api/patients",
        headers=_auth_header(tok1),
        json={"full_name": "Kavita Nair", "age": "54", "hospital_patient_id": "MRN-API-101", "consent_status": True},
    )
    assert dup.status_code == 409
    assert dup.get_json()["duplicate_patient"]["patient_uid"] == puid

    # 5. Analyze context & patient list
    ctx = client.get(f"/api/analyze-context?patient_uid={puid}", headers=_auth_header(tok1))
    assert ctx.status_code == 200
    assert ctx.get_json()["patient"]["patient_uid"] == puid

    plist = client.get("/api/patients?q=Kavita", headers=_auth_header(tok1))
    assert plist.status_code == 200
    assert len(plist.get_json()["patients"]) == 1

    # 6. Real benign & malignant predictions via /api/predict
    df = pd.read_csv(BASE_DIR / "outputs" / "improvement" / "roi_manifest.csv")
    val = df[df["split"] == "val"]
    ben_path = BASE_DIR / val[val["patient_id"] == "P_01769"].iloc[0]["local_jpeg"]
    mal_path = BASE_DIR / val[val["patient_id"] == "P_01833"].iloc[0]["local_jpeg"]

    with open(ben_path, "rb") as f:
        pred_b = client.post(
            "/api/predict",
            headers=_auth_header(tok1),
            data={"patient_uid": puid, "image_mode": "auto", "file": (f, ben_path.name)},
            content_type="multipart/form-data",
        )
    assert pred_b.status_code == 200
    uid_b = pred_b.get_json()["analysis_uid"]
    assert pred_b.get_json()["analysis"]["predicted_class"] == "BENIGN"
    assert pred_b.get_json()["analysis"]["has_gradcam"] is False

    with open(mal_path, "rb") as f:
        pred_m = client.post(
            "/api/predict",
            headers=_auth_header(tok1),
            data={"patient_uid": puid, "image_mode": "auto", "file": (f, mal_path.name)},
            content_type="multipart/form-data",
        )
    assert pred_m.status_code == 200
    uid_m = pred_m.get_json()["analysis_uid"]
    assert pred_m.get_json()["analysis"]["predicted_class"] == "MALIGNANT"
    assert pred_m.get_json()["analysis"]["malignancy_probability"] >= 0.60
    assert pred_m.get_json()["analysis"]["has_gradcam"] is True

    # 7. Private ScanMedia DB blobs + secure media routes
    assert client.get(f"/api/secure-media/{uid_b}/scan", headers=_auth_header(tok1)).status_code == 200
    assert client.get(f"/api/secure-media/{uid_b}/gradcam", headers=_auth_header(tok1)).status_code == 404
    cam_resp = client.get(f"/api/secure-media/{uid_m}/gradcam", headers=_auth_header(tok1))
    assert cam_resp.status_code == 200
    assert "no-store" in cam_resp.headers.get("Cache-Control", "")

    # 8. Confirm notes + history + dashboard + metrics
    conf = client.post(
        f"/api/results/{uid_m}/confirm",
        headers=_auth_header(tok1),
        json={"notes": "Suspicious spiculated region; biopsy correlation advised."},
    )
    assert conf.status_code == 200
    assert conf.get_json()["analysis"]["analysis_status"] == "confirmed"

    res_get = client.get(f"/api/results/{uid_m}", headers=_auth_header(tok1))
    assert res_get.status_code == 200
    assert "biopsy correlation" in res_get.get_json()["analysis"]["notes"]

    hist = client.get("/api/history?result=MALIGNANT&status=confirmed", headers=_auth_header(tok1))
    assert hist.status_code == 200
    assert hist.get_json()["stats"]["saved_reports"] == 1

    dash = client.get("/api/dashboard", headers=_auth_header(tok1))
    assert dash.status_code == 200
    assert dash.get_json()["db_stats"]["total_patients"] == 1
    assert dash.get_json()["db_stats"]["total_analyses"] == 2

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    assert "metrics" in metrics.get_json()

    # 9. Cross-clinician isolation checks
    assert client.get(f"/api/patients/{puid}", headers=_auth_header(tok2)).status_code == 403
    assert client.get(f"/api/results/{uid_m}", headers=_auth_header(tok2)).status_code == 403
    assert client.get(f"/api/secure-media/{uid_m}/gradcam", headers=_auth_header(tok2)).status_code == 403
    assert client.delete(f"/api/patients/{puid}", headers=_auth_header(tok2)).status_code == 403

    # 10. Settings & password change invalidates old token
    pw_upd = client.post(
        "/api/settings/password",
        headers=_auth_header(tok1),
        json={"current_password": "RadStrong#2026", "new_password": "NewRadStrong#2026", "confirm_password": "NewRadStrong#2026"},
    )
    assert pw_upd.status_code == 200
    new_tok1 = pw_upd.get_json()["token"]
    assert client.get("/api/settings", headers=_auth_header(tok1)).status_code == 401
    assert client.get("/api/settings", headers=_auth_header(new_tok1)).status_code == 200

    # 11. Forgot/reset password endpoints
    fp = client.post("/api/auth/forgot-password", json={"email": "radapi1@clinic.org"})
    assert fp.status_code == 200
    with app_mod.app.app_context():
        u1 = app_mod.User.query.filter_by(username="radapi1").first()
        raw_reset = app_mod.PasswordResetToken.issue_for_user(u1, expiry_minutes=30)
        app_mod.db.session.commit()
    assert client.get(f"/api/auth/reset-password/{raw_reset}").get_json()["valid"] is True
    rp = client.post(
        f"/api/auth/reset-password/{raw_reset}",
        json={"new_password": "ResetRad#2026", "confirm_password": "ResetRad#2026"},
    )
    assert rp.status_code == 200

    # 12. Owner deletion cascades to Analysis and ScanMedia
    tok1_reset = client.post("/api/auth/login", json={"identifier": "radapi1", "password": "ResetRad#2026"}).get_json()["token"]
    del_resp = client.delete(f"/api/patients/{puid}", headers=_auth_header(tok1_reset))
    assert del_resp.status_code == 200
    with app_mod.app.app_context():
        assert app_mod.Patient.query.count() == 0
        assert app_mod.Analysis.query.count() == 0
        assert app_mod.ScanMedia.query.count() == 0
    assert client.post("/api/auth/logout", headers=_auth_header(tok1_reset)).status_code == 200


def test_frontend_build_and_pages():
    frontend_dir = BASE_DIR / "frontend"
    env = {**os.environ, "VITE_API_BASE_URL": "https://mammoscan-api.example.onrender.com"}
    proc = subprocess.run(["node", "build.mjs"], cwd=str(frontend_dir), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    dist_dir = frontend_dir / "dist"
    cfg_js = (dist_dir / "config.js").read_text(encoding="utf-8")
    assert "https://mammoscan-api.example.onrender.com" in cfg_js

    expected_pages = [
        "index.html",
        "login.html",
        "signup.html",
        "forgot-password.html",
        "reset-password.html",
        "register.html",
        "analyze.html",
        "patients.html",
        "patient-detail.html",
        "history.html",
        "result.html",
        "settings.html",
        "performance.html",
        "methodology.html",
    ]
    for page in expected_pages:
        p = dist_dir / page
        assert p.exists(), f"Missing {page}"
        html = p.read_text(encoding="utf-8")
        assert "{{" not in html and "{%" not in html, f"Jinja template syntax found in {page}"

    analyze_html = (dist_dir / "analyze.html").read_text(encoding="utf-8")
    sel = re.search(r'<select[^>]*id="image-mode-select"[^>]*>(.*?)</select>', analyze_html, re.S).group(1)
    assert "Automatic Detection (Recommended)" in sel
    assert "Focused Lesion Crop (ROI)" not in sel
    assert "Full Mammogram Image" not in sel

    # Restore default local runtime config.js in dist/
    subprocess.run(["node", "build.mjs"], cwd=str(frontend_dir), capture_output=True, text=True)
