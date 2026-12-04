# MammoScan AI — Radiologist Mammogram Inspection & Patient Management System

A breast mammogram patient registration, secure record management, and AI-assisted inspection platform built with Flask, PyTorch, timm, and SQLAlchemy.

> ⚠️ **IMPORTANT MEDICAL DISCLAIMER**: MammoScan AI is an **experimental research prototype**. It is **NOT** a medical diagnostic device, has not been FDA-cleared or CE-marked, and must **never** be used alone to make clinical decisions or replace radiologist review. All outputs are AI-estimated probabilities and must be evaluated by qualified healthcare professionals.

---

## 🔒 Radiologist-Only Authentication & Initial Setup

MammoScan AI does **not** ship with default demo credentials. Access to patient records, scan uploads, and AI inspection tools requires an approved **Radiologist** account verified by an **Administrator**.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Create the Initial Administrator Account (One-Time Setup)
Run the secure setup script to create your administrator account (no credentials are hardcoded in source code):

```bash
python create_admin.py
```

Or provide credentials via environment variables:
```powershell
$env:MAMMOSCAN_INIT_ADMIN_NAME="Dr. Administrator"
$env:MAMMOSCAN_INIT_ADMIN_EMAIL="admin@hospital.org"
$env:MAMMOSCAN_INIT_ADMIN_PASS="StrongAdminPass#2026"
python create_admin.py
```

### 3. Start the Web Application
```bash
python app.py
```
Open **[http://localhost:5000](http://localhost:5000)** in your browser.

### 4. Radiologist Registration & Approval Workflow
1. A radiologist visits **`/register-radiologist`** and submits their full name, professional email, strong password, medical registration number, licensing authority, qualification, hospital/clinic, contact number, and terms acceptance.
2. The new account is created in **`pending_verification`** status and **cannot** access patient records or scan tools until approved.
3. The administrator signs in at **`/login`**, opens **Radiologist Approvals** (`/admin/radiologists`), verifies the submitted credentials, and clicks **Approve** (or **Reject** / **Suspend**).
4. Once approved, the radiologist signs in to access their isolated patient records, upload scans, inspect mammograms, and save/print reports.

---

## 🌟 Key Features

1. **Role-Based Access Control & Ownership Isolation**:
   - Separate **Administrator** (credential verification & account governance) and **Radiologist** (clinical patient workflows) roles.
   - Patient records and mammogram scans are strictly isolated to the approved radiologist account that registered them.
   - Password hashing via Werkzeug, CSRF token validation, login rate limiting, and expiring SHA-256 password-reset tokens.

2. **Patient Registration Workflow (`/register`)**:
   - Collects patient demographics, optional clinical history, and mandatory informed consent (`MS-PT-YYYYMMDD-XXXXXX`).
   - Duplicate detection scoped within the radiologist's patient directory.

3. **Mammogram Upload & Inspection (`/upload`, `/analyze`)**:
   - Accepts JPG, JPEG, and PNG scans (up to 25 MB) with image integrity verification.
   - Distinguishes between lesion-centered ROI scans and uncropped full mammograms, issuing an explicit notice when a full breast scan is uploaded.

4. **Inspection Reports & Scan History (`/results/<uid>`, `/history`)**:
   - Displays AI-estimated malignancy probability, Benign/Malignant prediction, illustrative model score band, uploaded scan, and visual explanation overlay.
   - Printable report layout (`@media print`), clinician observation notes, and longitudinal scan history.

5. **Private Storage & Cascading Deletion**:
   - Scans are stored in `instance/private_uploads/` outside `static/` using randomized UUID filenames and streamed only over owner-authorized routes.
   - Deleting a patient removes database entries and all associated physical scan files.

---

## 🧪 Automated Test Suite

Run the full security and clinical workflow verification suite:
```bash
python -m pytest tests
```
