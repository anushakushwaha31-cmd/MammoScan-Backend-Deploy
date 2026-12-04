/**
 * MammoScan AI — Standalone REST API Client & Page Controllers
 * Communicates with the Render Flask backend via VITE_API_BASE_URL (config.js).
 */
(function () {
  "use strict";

  const TOKEN_KEY = "mammoscan_auth_token";
  const USER_KEY = "mammoscan_auth_user";
  const FLASH_KEY = "mammoscan_flash";

  function getApiBaseUrl() {
    const injected =
      window.__MAMMOSCAN_CONFIG__ && typeof window.__MAMMOSCAN_CONFIG__.API_BASE_URL === "string"
        ? window.__MAMMOSCAN_CONFIG__.API_BASE_URL.trim().replace(/\/+$/, "")
        : "";
    if (injected) return injected;

    try {
      const override = (localStorage.getItem("mammoscan_api_base_url") || "").trim().replace(/\/+$/, "");
      if (override) return override;
    } catch (_) {}

    const host = window.location.hostname || "localhost";
    if (host === "localhost" || host === "127.0.0.1") {
      return `http://${host}:5000`;
    }
    return "";
  }

  function getAuthToken() {
    try {
      return localStorage.getItem(TOKEN_KEY) || sessionStorage.getItem(TOKEN_KEY) || "";
    } catch (_) {
      return "";
    }
  }

  function setAuthSession(token, user, remember) {
    try {
      localStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(TOKEN_KEY);
      const store = remember ? localStorage : sessionStorage;
      if (token) store.setItem(TOKEN_KEY, token);
      if (user) localStorage.setItem(USER_KEY, JSON.stringify(user));
    } catch (_) {}
  }

  function getCachedUser() {
    try {
      const raw = localStorage.getItem(USER_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_) {
      return null;
    }
  }

  function clearAuthSession() {
    try {
      localStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(TOKEN_KEY);
      localStorage.removeItem(USER_KEY);
    } catch (_) {}
  }

  function setFlash(category, message) {
    try {
      sessionStorage.setItem(FLASH_KEY, JSON.stringify({ category, message }));
    } catch (_) {}
  }

  function consumeFlash() {
    try {
      const raw = sessionStorage.getItem(FLASH_KEY);
      if (!raw) return null;
      sessionStorage.removeItem(FLASH_KEY);
      return JSON.parse(raw);
    } catch (_) {
      return null;
    }
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtDate(iso, includeTime) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const day = String(d.getUTCDate()).padStart(2, "0");
    const mon = months[d.getUTCMonth()];
    const yr = d.getUTCFullYear();
    if (!includeTime) return `${day} ${mon} ${yr}`;
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return `${day} ${mon} ${yr} at ${hh}:${mm} UTC`;
  }

  function redirectToLogin() {
    clearAuthSession();
    const next = window.location.pathname + window.location.search;
    window.location.href = `login.html?next=${encodeURIComponent(next)}`;
  }

  async function apiFetch(path, options = {}) {
    const base = getApiBaseUrl();
    const url = `${base}${path}`;
    const headers = new Headers(options.headers || {});
    const token = getAuthToken();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (options.json !== undefined) {
      headers.set("Content-Type", "application/json");
      options.body = JSON.stringify(options.json);
      delete options.json;
    }
    const resp = await fetch(url, {
      ...options,
      headers,
      credentials: "include",
    });

    if (resp.status === 401 && !options.skipAuthRedirect) {
      redirectToLogin();
      throw new Error("Authentication required.");
    }

    const ct = resp.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await resp.json() : null;
    return { ok: resp.ok, status: resp.status, data, resp };
  }

  async function loadPrivateImage(imgEl, analysisUid, kind) {
    if (!imgEl || !analysisUid) return;
    const base = getApiBaseUrl();
    const token = getAuthToken();
    const headers = {};
    if (token) headers["Authorization"] = `Bearer ${token}`;

    try {
      const resp = await fetch(
        `${base}/api/secure-media/${encodeURIComponent(analysisUid)}/${encodeURIComponent(kind)}`,
        { headers, credentials: "include" }
      );
      if (!resp.ok) return;
      const blob = await resp.blob();
      const objUrl = URL.createObjectURL(blob);
      imgEl.src = objUrl;
    } catch (_) {}
  }

  function renderFlashHost() {
    const host = document.getElementById("flash-container");
    if (!host) return;
    const flash = consumeFlash();
    if (!flash || !flash.message) return;
    const cat = ["success", "error", "warning", "info"].includes(flash.category) ? flash.category : "info";
    host.innerHTML = `<div class="alert alert-${cat}"><span>${esc(flash.message)}</span></div>`;
  }

  function showInlineAlert(containerId, category, msg) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const cat = ["success", "error", "warning", "info"].includes(category) ? category : "info";
    el.innerHTML = `<div class="alert alert-${cat}" role="alert"><span>${esc(msg)}</span></div>`;
  }

  function renderAppShell(activePage, isAuthenticated) {
    const nav = document.getElementById("app-navbar");
    if (nav) {
      const authedLinks = isAuthenticated
        ? `
          <a href="register.html" class="${activePage === "register" ? "active" : ""}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="8.5" cy="7" r="4"/><line x1="20" y1="8" x2="20" y2="14"/><line x1="23" y1="11" x2="17" y2="11"/></svg>
            <span>Register Patient</span>
          </a>
          <a href="analyze.html?mode=upload" class="${activePage === "upload" ? "active" : ""}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            <span>Upload Scan</span>
          </a>
          <a href="analyze.html" class="${activePage === "analyze" ? "active" : ""}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
            <span>Inspect Mammogram</span>
          </a>
          <a href="patients.html" class="${activePage === "patients" || activePage === "patient-detail" ? "active" : ""}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
            <span>Patient Records</span>
          </a>
          <a href="history.html" class="${activePage === "history" || activePage === "result" ? "active" : ""}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/></svg>
            <span>Scan History</span>
          </a>
        `
        : "";

      const settingsBtn = isAuthenticated
        ? `<a href="settings.html" class="nav-settings-link ${activePage === "settings" ? "active" : ""}" title="Settings">
             <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
               <circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
             </svg>
             <span class="nav-settings-label">Settings</span>
           </a>`
        : "";

      const authBtn = isAuthenticated
        ? `<button type="button" id="nav-signout-btn" class="nav-signout-btn" title="Sign Out">
             <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
               <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/>
             </svg>
             <span>Sign Out</span>
           </button>`
        : `<a href="login.html" class="btn btn-primary btn-sm">Sign In</a>`;

      nav.innerHTML = `
        <div class="navbar-inner">
          <a class="nav-brand" href="index.html">
            <span class="brand-badge" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 21s-7-4.35-9.33-8.35C.8 9.45 2.4 5 6.5 5c2.2 0 3.9 1.25 5.5 3.1C13.6 6.25 15.3 5 17.5 5 21.6 5 23.2 9.45 21.33 12.65 19 16.65 12 21 12 21z"/>
                <path d="M12 9v6M9 12h6"/>
              </svg>
            </span>
            <span>Mammo<span class="brand-accent">Scan</span> AI</span>
          </a>
          <button class="nav-toggle" id="nav-toggle" type="button" aria-label="Toggle navigation" aria-expanded="false">☰</button>
          <div class="nav-links" id="nav-links">
            <a href="index.html" class="${activePage === "index" ? "active" : ""}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>
              <span>Dashboard</span>
            </a>
            ${authedLinks}
          </div>
          <div class="nav-actions">
            ${settingsBtn}
            <button class="theme-toggle" id="theme-toggle-btn" type="button" title="Switch light or dark theme">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
              </svg>
              <span data-theme-label>Dark Mode</span>
            </button>
            ${authBtn}
          </div>
        </div>
      `;

      const signOutBtn = document.getElementById("nav-signout-btn");
      if (signOutBtn) {
        signOutBtn.addEventListener("click", async () => {
          try {
            await apiFetch("/api/auth/logout", { method: "POST", skipAuthRedirect: true });
          } catch (_) {}
          clearAuthSession();
          setFlash("info", "You have been signed out safely.");
          window.location.href = "login.html";
        });
      }
    }

    const footer = document.getElementById("app-footer");
    if (footer) {
      const links = isAuthenticated
        ? `&nbsp;|&nbsp; <a href="analyze.html?mode=upload">Upload Scan</a>
           &nbsp;|&nbsp; <a href="patients.html">Patient Records</a>
           &nbsp;|&nbsp; <a href="history.html">Scan History</a>
           &nbsp;|&nbsp; <a href="settings.html">Settings</a>`
        : "";
      footer.innerHTML = `
        <div class="container">
          <p>
            <strong>MammoScan AI</strong> — Breast Health Imaging &amp; AI-Assisted Scan Review.
            Experimental AI-assisted research tool; not a medical diagnosis.
            ${links}
          </p>
        </div>
      `;
    }

    if (window.MammoScanUI) {
      window.MammoScanUI.bindThemeControls();
      window.MammoScanUI.bindNavbarDrawer();
    }
  }

  function queryParam(name) {
    return new URLSearchParams(window.location.search).get(name) || "";
  }

  function pathSegmentAfter(prefix) {
    const parts = window.location.pathname.split("/").filter(Boolean);
    const idx = parts.indexOf(prefix);
    if (idx !== -1 && parts[idx + 1] && !parts[idx + 1].endsWith(".html")) {
      return decodeURIComponent(parts[idx + 1]);
    }
    return "";
  }

  async function requireAuthOrRedirect() {
    const token = getAuthToken();
    const { ok, data } = await apiFetch("/api/auth/me", { skipAuthRedirect: true });
    if (!ok || !data || !data.authenticated) {
      if (token || !data || !data.authenticated) {
        redirectToLogin();
        return null;
      }
    }
    try {
      localStorage.setItem(USER_KEY, JSON.stringify(data.user));
    } catch (_) {}
    return data.user;
  }

  // ── Page Controllers ──────────────────────────────────────────────────────

  async function initLoginPage() {
    renderFlashHost();
    if (getAuthToken()) {
      try {
        const me = await apiFetch("/api/auth/me", { skipAuthRedirect: true });
        if (me.ok && me.data && me.data.authenticated) {
          window.location.href = "index.html";
          return;
        }
      } catch (_) {}
    }

    const form = document.getElementById("login-form");
    if (!form) return;
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("login-submit-btn");
      const identifier = (document.getElementById("identifier").value || "").trim();
      const password = document.getElementById("login-password").value || "";
      const rememberEl = document.getElementById("remember_me");
      const remember = rememberEl ? rememberEl.checked : true;
      btn.disabled = true;
      try {
        const { ok, data } = await apiFetch("/api/auth/login", {
          method: "POST",
          skipAuthRedirect: true,
          json: { identifier, password, remember_me: remember },
        });
        if (!ok || !data || !data.success) {
          showInlineAlert("login-alert", "error", (data && data.error) || "Sign in failed.");
          btn.disabled = false;
          return;
        }
        setAuthSession(data.token, data.user, remember);
        setFlash("success", "Signed in successfully.");
        const next = queryParam("next");
        if (next && next.startsWith("/") && !next.startsWith("//") && !next.includes("://")) {
          window.location.href = next;
        } else {
          window.location.href = "index.html";
        }
      } catch (err) {
        showInlineAlert("login-alert", "error", "Cannot connect to backend API: " + err.message);
        btn.disabled = false;
      }
    });
  }

  function initSignupPage() {
    renderFlashHost();
    const form = document.getElementById("signup-form");
    if (!form) return;
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      ["full_name", "username", "email", "password", "confirm_password"].forEach((k) => {
        const el = document.getElementById(`err-${k}`);
        if (el) el.textContent = "";
      });
      const payload = {
        full_name: document.getElementById("full_name").value,
        username: document.getElementById("username").value,
        email: document.getElementById("email").value,
        password: document.getElementById("reg-password").value,
        confirm_password: document.getElementById("reg-confirm").value,
      };
      const btn = document.getElementById("signup-submit-btn");
      btn.disabled = true;
      try {
        const { ok, data } = await apiFetch("/api/auth/signup", {
          method: "POST",
          skipAuthRedirect: true,
          json: payload,
        });
        if (!ok || !data || !data.success) {
          if (data && data.errors) {
            Object.entries(data.errors).forEach(([field, msg]) => {
              const el = document.getElementById(`err-${field}`);
              if (el) el.textContent = msg;
            });
          } else {
            showInlineAlert("signup-alert", "error", (data && data.error) || "Unable to create account.");
          }
          btn.disabled = false;
          return;
        }
        setFlash("success", data.message || "Account created successfully! Please sign in.");
        window.location.href = "login.html";
      } catch (err) {
        showInlineAlert("signup-alert", "error", "Network error: " + err.message);
        btn.disabled = false;
      }
    });
  }

  function initForgotPasswordPage() {
    const form = document.getElementById("forgot-form");
    if (!form) return;
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const email = document.getElementById("email").value;
      const { data } = await apiFetch("/api/auth/forgot-password", {
        method: "POST",
        skipAuthRedirect: true,
        json: { email },
      });
      showInlineAlert(
        "forgot-alert",
        "info",
        (data && data.message) || "If an active account matches that email address, password reset instructions have been processed."
      );
    });
  }

  async function initResetPasswordPage() {
    const token = queryParam("token") || pathSegmentAfter("reset-password");
    const container = document.getElementById("reset-body");
    if (!token) {
      container.innerHTML = `<div class="alert alert-error"><span>This password reset link is invalid or has expired.</span></div><a href="forgot-password.html" class="btn btn-primary" style="width:100%;">Request New Link</a>`;
      return;
    }
    const check = await apiFetch(`/api/auth/reset-password/${encodeURIComponent(token)}`, { skipAuthRedirect: true });
    if (!check.data || !check.data.valid) {
      container.innerHTML = `<div class="alert alert-error"><span>This password reset link is invalid or has expired.</span></div><a href="forgot-password.html" class="btn btn-primary" style="width:100%;">Request New Link</a>`;
      return;
    }

    const form = document.getElementById("reset-form");
    form.style.display = "block";
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      document.getElementById("err-new_password").textContent = "";
      document.getElementById("err-confirm_password").textContent = "";
      const { ok, data } = await apiFetch(`/api/auth/reset-password/${encodeURIComponent(token)}`, {
        method: "POST",
        skipAuthRedirect: true,
        json: {
          new_password: document.getElementById("new_password").value,
          confirm_password: document.getElementById("confirm_password").value,
        },
      });
      if (!ok || !data || !data.success) {
        if (data && data.errors) {
          if (data.errors.new_password) document.getElementById("err-new_password").textContent = data.errors.new_password;
          if (data.errors.confirm_password) document.getElementById("err-confirm_password").textContent = data.errors.confirm_password;
        } else {
          showInlineAlert("reset-alert", "error", (data && data.error) || "Unable to update password.");
        }
        return;
      }
      setFlash("success", data.message || "Your password has been updated. Please sign in.");
      window.location.href = "login.html";
    });
  }

  async function initDashboardPage() {
    renderFlashHost();
    let payload = { authenticated: false, user: null };
    try {
      const { ok, data } = await apiFetch("/api/dashboard", { skipAuthRedirect: true });
      if (ok && data) payload = data;
    } catch (_) {}

    renderAppShell("index", !!payload.authenticated);
    const root = document.getElementById("dashboard-content");
    if (!payload.authenticated) {
      root.innerHTML = `
        <div class="dash-hero" style="margin-top:8px;">
          <svg class="dash-hero-bg" viewBox="0 0 360 280" fill="none" aria-hidden="true">
            <circle cx="230" cy="140" r="115" stroke="#5eead4" stroke-width="1" stroke-dasharray="5 7"/>
            <circle cx="230" cy="140" r="78" stroke="#7dd3fc" stroke-width="1"/>
            <circle cx="230" cy="140" r="40" stroke="#5eead4" stroke-width="1.2"/>
            <path d="M230 15V265 M105 140H355" stroke="#7dd3fc" stroke-width="0.9"/>
          </svg>
          <div class="dash-hero-copy">
            <span class="dash-hero-kicker">Clinical Breast Imaging Decision Support</span>
            <h1>MammoScan AI Clinical Workspace</h1>
            <p>A focused radiology platform for structured patient intake, mammogram quality inspection, calibrated malignancy risk estimation, and clinician-confirmed reporting.</p>
          </div>
          <div class="dash-hero-actions">
            <a href="login.html" class="btn btn-hero-light btn-lg">Sign In to Workspace →</a>
            <a href="signup.html" class="btn btn-hero-teal btn-lg">Create Account</a>
          </div>
        </div>
        <div class="grid-3">
          <div class="card">
            <div class="stat-icon teal" style="margin-bottom:14px;"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="8.5" cy="7" r="4"/><line x1="20" y1="8" x2="20" y2="14"/><line x1="23" y1="11" x2="17" y2="11"/></svg></div>
            <h3 style="font-size:16px;font-weight:700;margin-bottom:6px;">Structured Patient Intake</h3>
            <p style="font-size:13.5px;color:var(--text-sec);">Record patient demographics, hospital identifiers, clinical context, and verified patient consent prior to imaging.</p>
          </div>
          <div class="card">
            <div class="stat-icon navy" style="margin-bottom:14px;"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg></div>
            <h3 style="font-size:16px;font-weight:700;margin-bottom:6px;">AI Mammogram Inspection</h3>
            <p style="font-size:13.5px;color:var(--text-sec);">Upload mammogram images with automatic framing detection for quantitative malignancy probability estimation and visual attention review.</p>
          </div>
          <div class="card">
            <div class="stat-icon green" style="margin-bottom:14px;"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg></div>
            <h3 style="font-size:16px;font-weight:700;margin-bottom:6px;">Clinician-Confirmed Reports</h3>
            <p style="font-size:13.5px;color:var(--text-sec);">Document radiology observations, print formal inspection reports, and track longitudinal scan history securely.</p>
          </div>
        </div>`;
      return;
    }

    const s = payload.db_stats || {};
    const totalPatients = s.total_patients || 0;
    const totalScans = s.total_analyses || 0;
    const confirmedScans = s.confirmed_analyses || 0;
    const pendingScans = s.pending_analyses || 0;
    const completionPct = totalScans > 0 ? Math.round((confirmedScans * 100) / totalScans) : 0;
    const pendingPct = totalScans > 0 ? 100 - completionPct : 0;
    const circ = 263.89;
    const offset = ((circ * (100 - completionPct)) / 100).toFixed(2);

    const recentAnalysesHtml = (payload.recent_analyses || []).length
      ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>Patient &amp; Scan</th><th>Prediction</th><th>Probability</th><th>Status</th><th style="text-align:right;">Report</th></tr></thead><tbody>${payload.recent_analyses.map((a) => {
          const pVal = (a.malignancy_probability * 100).toFixed(1);
          const isMal = a.predicted_class === "MALIGNANT";
          return `<tr>
            <td><div class="cell-truncate" style="font-weight:700;color:var(--text-primary);">${esc(a.patient ? a.patient.full_name : "Patient")}</div><div style="font-size:11.5px;color:var(--text-muted);">${esc(a.analysis_uid)}</div></td>
            <td><span class="chip ${isMal ? "chip-malignant" : "chip-benign"}">${isMal ? "Malignant" : "Benign"}</span></td>
            <td><div class="mini-prob-cell"><span>${pVal}%</span><span class="mini-prob-track"><span class="mini-prob-fill" style="width:${pVal}%;background:${isMal ? "var(--malignant)" : "var(--teal)"};"></span></span></div></td>
            <td><span class="chip ${a.analysis_status === "confirmed" ? "chip-teal" : "chip-warn"}">${a.analysis_status === "confirmed" ? "Saved" : "Pending"}</span></td>
            <td style="text-align:right;"><a href="result.html?analysis_uid=${encodeURIComponent(a.analysis_uid)}" class="btn btn-outline btn-sm">Open</a></td>
          </tr>`;
        }).join("")}</tbody></table></div>`
      : `<div class="empty-state"><p>No mammogram inspections completed yet.</p><a href="analyze.html" class="btn btn-teal btn-sm" style="margin-top:10px;">Inspect Mammogram</a></div>`;

    const recentPatientsHtml = (payload.recent_patients || []).length
      ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>Patient</th><th>Age</th><th>Registered</th><th style="text-align:right;">Action</th></tr></thead><tbody>${payload.recent_patients.map((p) => `
          <tr>
            <td><div style="display:flex;align-items:center;gap:10px;"><div class="avatar-badge" style="width:32px;height:32px;font-size:11.5px;border-radius:8px;">${esc((p.full_name || "PT").slice(0, 2).toUpperCase())}</div><div><div class="cell-truncate" style="font-weight:700;color:var(--text-primary);"><a href="patient-detail.html?patient_uid=${encodeURIComponent(p.patient_uid)}">${esc(p.full_name)}</a></div><div style="font-size:11.5px;color:var(--text-muted);">${esc(p.patient_uid)}</div></div></div></td>
            <td>${esc(p.age)} yrs</td>
            <td style="font-size:12.5px;color:var(--text-muted);">${fmtDate(p.created_at, false)}</td>
            <td style="text-align:right;"><a href="analyze.html?patient_uid=${encodeURIComponent(p.patient_uid)}" class="btn btn-outline btn-sm">Inspect</a></td>
          </tr>`).join("")}</tbody></table></div>`
      : `<div class="empty-state"><p>No patients registered yet.</p><a href="register.html" class="btn btn-primary btn-sm" style="margin-top:10px;">Register First Patient</a></div>`;

    root.innerHTML = `
      <div class="dash-hero">
        <svg class="dash-hero-bg" viewBox="0 0 360 280" fill="none" aria-hidden="true">
          <circle cx="230" cy="140" r="115" stroke="#5eead4" stroke-width="1" stroke-dasharray="5 7"/>
          <circle cx="230" cy="140" r="78" stroke="#7dd3fc" stroke-width="1"/>
          <circle cx="230" cy="140" r="40" stroke="#5eead4" stroke-width="1.2"/>
          <path d="M230 15V265 M105 140H355" stroke="#7dd3fc" stroke-width="0.9"/>
        </svg>
        <div class="dash-hero-split">
          <div class="dash-hero-copy">
            <span class="dash-hero-kicker">Clinical Radiology Workspace</span>
            <h1>Welcome back, ${esc(payload.user.full_name)}</h1>
            <p>Streamline patient registration, evaluate mammogram scans with AI malignancy estimation, and confirm radiology reports from one unified command view.</p>
            <div class="dash-hero-actions" style="margin-top:1.25rem;">
              <a href="register.html" class="btn btn-hero-light btn-lg">+ Register Patient</a>
              <a href="analyze.html" class="btn btn-hero-teal btn-lg">Inspect Mammogram →</a>
            </div>
          </div>
          <div class="dash-hero-glass chart-interactive-wrap">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:0.85rem;">
              <div><div style="font-size:0.9rem;font-weight:700;color:#ffffff;">Report Completion</div><div style="font-size:0.74rem;color:rgba(226,240,249,0.75);">Hover to inspect sign-off breakdown</div></div>
              <span class="chip" style="background:rgba(45,212,191,0.2);color:#7ef4e1;">${completionPct}% Saved</span>
            </div>
            <div class="ring-card" style="gap:1rem;">
              <div class="ring-wrap" tabindex="0" data-chart-tip="Saved: ${confirmedScans} (${completionPct}%) · Pending: ${pendingScans} (${pendingPct}%)">
                <svg class="ring-svg" viewBox="0 0 104 104" width="96" height="96" style="width:96px;height:96px;">
                  <circle class="ring-track" cx="52" cy="52" r="42" stroke-width="9"></circle>
                  <circle class="ring-fill" cx="52" cy="52" r="42" stroke="#2dd4bf" stroke-width="9" stroke-dasharray="${circ}" stroke-dashoffset="${circ}" data-ring-offset="${offset}" transform="rotate(-90 52 52)"></circle>
                  <text x="52" y="50" text-anchor="middle" fill="#ffffff" font-size="20" font-weight="800">${completionPct}%</text>
                  <text x="52" y="66" text-anchor="middle" fill="#94d8d1" font-size="9" font-weight="700" letter-spacing="0.6">SAVED</text>
                </svg>
              </div>
              <div style="flex:1;min-width:155px;display:flex;flex-direction:column;gap:0.55rem;">
                <div class="progress-row" tabindex="0" data-chart-tip="Saved Reports: ${confirmedScans} of ${totalScans} total scans">
                  <div class="progress-row-head" style="margin-bottom:0.35rem;font-size:0.78rem;"><span style="color:#e2edf8;">Saved Reports</span><span style="color:#5eead4;font-weight:700;">${confirmedScans} / ${totalScans}</span></div>
                  <div class="progress-track-sm"><div class="progress-fill-sm" style="width:0%;background:#2dd4bf;" data-bar-width="${completionPct}%"></div></div>
                </div>
                <div class="progress-row" tabindex="0" data-chart-tip="Pending Review: ${pendingScans} of ${totalScans} scans awaiting review">
                  <div class="progress-row-head" style="margin-bottom:0.35rem;font-size:0.78rem;"><span style="color:#e2edf8;">Pending Review</span><span style="color:#fbbf24;font-weight:700;">${pendingScans} / ${totalScans}</span></div>
                  <div class="progress-track-sm"><div class="progress-fill-sm" style="width:0%;background:#fbbf24;" data-bar-width="${pendingPct}%"></div></div>
                </div>
              </div>
            </div>
            <div style="margin-top:0.85rem;padding-top:0.65rem;border-top:1px solid rgba(255,255,255,0.12);display:flex;justify-content:space-between;align-items:center;font-size:0.76rem;color:rgba(226,240,249,0.78);">
              <span>Review pending imaging findings</span>
              <a href="history.html?status=pending_review" style="color:#7ef4e1;font-weight:700;">Open Queue →</a>
            </div>
          </div>
        </div>
      </div>

      <div class="kpi-ribbon">
        <div class="kpi-segment"><div class="stat-card-top"><span class="stat-label">Registered Patients</span><span class="stat-icon navy">PT</span></div><div style="display:flex;align-items:baseline;justify-content:space-between;gap:8px;"><div class="stat-value" data-countup="${totalPatients}">${totalPatients}</div><span class="stat-ratio-pill">Active profiles</span></div><div class="stat-sub"><a href="patients.html">Patient directory →</a></div></div>
        <div class="kpi-segment teal"><div class="stat-card-top"><span class="stat-label">Scans Inspected</span><span class="stat-icon teal">SC</span></div><div style="display:flex;align-items:baseline;justify-content:space-between;gap:8px;"><div class="stat-value" data-countup="${totalScans}">${totalScans}</div><span class="stat-ratio-pill">Total scans</span></div><div class="stat-sub"><a href="history.html">Scan history →</a></div></div>
        <div class="kpi-segment benign"><div class="stat-card-top"><span class="stat-label">Saved Reports</span><span class="stat-icon green">OK</span></div><div style="display:flex;align-items:baseline;justify-content:space-between;gap:8px;"><div class="stat-value" data-countup="${confirmedScans}">${confirmedScans}</div><span class="stat-ratio-pill">${completionPct}% saved</span></div><div class="stat-sub"><a href="history.html?status=confirmed">Confirmed reports →</a></div></div>
        <div class="kpi-segment warning"><div class="stat-card-top"><span class="stat-label">Pending Review</span><span class="stat-icon amber">PR</span></div><div style="display:flex;align-items:baseline;justify-content:space-between;gap:8px;"><div class="stat-value" data-countup="${pendingScans}">${pendingScans}</div><span class="stat-ratio-pill">${pendingPct}% queue</span></div><div class="stat-sub"><a href="history.html?status=pending_review">Review queue →</a></div></div>
      </div>

      <div class="action-rail">
        <a href="register.html" class="quick-action-tile"><div class="action-icon navy">+</div><div><div style="font-size:14px;font-weight:700;color:var(--text-primary);">Register Patient</div><div style="font-size:12px;color:var(--text-sec);">Intake &amp; consent</div></div><span class="quick-action-tile-arrow">→</span></a>
        <a href="analyze.html?mode=upload" class="quick-action-tile"><div class="action-icon teal">↑</div><div><div style="font-size:14px;font-weight:700;color:var(--text-primary);">Upload Scan</div><div style="font-size:12px;color:var(--text-sec);">Select patient &amp; frame</div></div><span class="quick-action-tile-arrow">→</span></a>
        <a href="analyze.html" class="quick-action-tile"><div class="action-icon green">AI</div><div><div style="font-size:14px;font-weight:700;color:var(--text-primary);">Inspect Mammogram</div><div style="font-size:12px;color:var(--text-sec);">AI risk &amp; attention</div></div><span class="quick-action-tile-arrow">→</span></a>
        <a href="patients.html" class="quick-action-tile"><div class="action-icon navy">DB</div><div><div style="font-size:14px;font-weight:700;color:var(--text-primary);">Patient Records</div><div style="font-size:12px;color:var(--text-sec);">Directory &amp; history</div></div><span class="quick-action-tile-arrow">→</span></a>
      </div>

      <div class="grid-2-asym">
        <div class="card"><div class="card-head"><div><div class="card-title">Recent Scan Activity</div><div class="card-sub">Latest AI evaluations and report statuses</div></div><a href="history.html" class="btn btn-outline btn-sm">View All</a></div>${recentAnalysesHtml}</div>
        <div class="card"><div class="card-head"><div><div class="card-title">Recent Patient Registrations</div><div class="card-sub">Latest consented patient profiles</div></div><a href="patients.html" class="btn btn-outline btn-sm">View All</a></div>${recentPatientsHtml}</div>
      </div>`;
    window.MammoScanUI.initDynamicVisuals();
  }

  async function initRegisterPage() {
    renderFlashHost();
    const user = await requireAuthOrRedirect();
    if (!user) return;
    renderAppShell("register", true);

    const form = document.getElementById("register-patient-form");
    const dupAlert = document.getElementById("duplicate-alert");
    const submitBtn = document.getElementById("register-submit-btn");
    const forceBtn = document.getElementById("force-duplicate-btn");

    async function submitPatient(forceDuplicate) {
      ["full_name", "age", "phone", "email", "consent_status"].forEach((k) => {
        const el = document.getElementById(`err-${k}`);
        if (el) el.textContent = "";
      });
      dupAlert.style.display = "none";

      const payload = {
        full_name: document.getElementById("full_name").value,
        age: document.getElementById("age").value,
        hospital_patient_id: document.getElementById("hospital_patient_id").value,
        phone: document.getElementById("phone").value,
        email: document.getElementById("email").value,
        previous_breast_history: document.getElementById("previous_breast_history").value,
        clinical_notes: document.getElementById("clinical_notes").value,
        consent_status: document.getElementById("consent_status").checked,
        force_duplicate: forceDuplicate,
      };
      submitBtn.disabled = true;
      try {
        const { ok, status, data } = await apiFetch("/api/patients", {
          method: "POST",
          json: payload,
        });
        if (status === 409 && data && data.duplicate_patient) {
          const dp = data.duplicate_patient;
          dupAlert.innerHTML = `
            <div>
              <strong>Possible Duplicate Patient Found</strong>
              <div style="margin-top:4px;font-size:13px;">An existing patient record matches these details: <strong>${esc(dp.full_name)}</strong> (${esc(dp.patient_uid)}, Age ${esc(dp.age)}).</div>
              <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap;">
                <a href="patient-detail.html?patient_uid=${encodeURIComponent(dp.patient_uid)}" class="btn btn-outline btn-sm">Open Existing Record</a>
                <a href="analyze.html?patient_uid=${encodeURIComponent(dp.patient_uid)}" class="btn btn-teal btn-sm">Inspect Scan for Existing Patient</a>
              </div>
            </div>`;
          dupAlert.style.display = "flex";
          forceBtn.style.display = "inline-flex";
          submitBtn.disabled = false;
          return;
        }
        if (!ok || !data || !data.success) {
          if (data && data.errors) {
            Object.entries(data.errors).forEach(([k, v]) => {
              const el = document.getElementById(`err-${k}`);
              if (el) el.textContent = v;
            });
          } else {
            showInlineAlert("register-alert", "error", (data && data.error) || "Unable to save patient record.");
          }
          submitBtn.disabled = false;
          return;
        }
        setFlash("success", data.message || "Patient registered.");
        window.location.href = `analyze.html?patient_uid=${encodeURIComponent(data.patient.patient_uid)}`;
      } catch (err) {
        showInlineAlert("register-alert", "error", "Error saving patient: " + err.message);
        submitBtn.disabled = false;
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      submitPatient(false);
    });
    if (forceBtn) {
      forceBtn.addEventListener("click", () => submitPatient(true));
    }
  }

  async function initAnalyzePage() {
    renderFlashHost();
    const user = await requireAuthOrRedirect();
    if (!user) return;
    const isUploadMode = queryParam("mode") === "upload" || window.location.pathname.endsWith("/upload");
    renderAppShell(isUploadMode ? "upload" : "analyze", true);

    if (isUploadMode) {
      document.getElementById("analyze-page-title").textContent = "Upload Mammogram Scan";
      document.getElementById("analyze-page-desc").textContent =
        "Attach a mammogram image to a consented patient profile and proceed directly to AI-assisted inspection.";
      document.getElementById("analyze-breadcrumb-label").textContent = "Upload Scan";
    }

    const puidParam = queryParam("patient_uid");
    const ctxResp = await apiFetch(
      `/api/analyze-context${puidParam ? `?patient_uid=${encodeURIComponent(puidParam)}` : ""}`
    );
    const ctx = ctxResp.data || {};
    const patientSelect = document.getElementById("patient-uid-input");
    const patientsList = ctx.patients_list || [];
    const selectedPatient = ctx.patient || null;
    const patientBanner = document.getElementById("selected-patient-banner");
    const patientPicker = document.getElementById("patient-selector-wrap");
    const noPatientBox = document.getElementById("no-patient-box");

    if (selectedPatient) {
      patientBanner.style.display = "flex";
      patientBanner.innerHTML = `
        <div>
          <strong style="font-size:15px;color:var(--text-primary);">${esc(selectedPatient.full_name)}</strong>
          <div style="font-size:12.5px;color:var(--text-muted);margin-top:2px;">
            ${esc(selectedPatient.patient_uid)} · Age ${esc(selectedPatient.age)}${selectedPatient.hospital_patient_id ? ` · MRN: ${esc(selectedPatient.hospital_patient_id)}` : ""}
          </div>
        </div>
        <a href="analyze.html" class="btn btn-outline btn-sm">Switch Patient</a>`;
      patientSelect.innerHTML = `<option value="${esc(selectedPatient.patient_uid)}" selected>${esc(selectedPatient.full_name)}</option>`;
      patientPicker.style.display = "none";
    } else if (patientsList.length > 0) {
      patientPicker.style.display = "block";
      patientSelect.innerHTML =
        `<option value="">— Choose a registered patient —</option>` +
        patientsList
          .map(
            (p) =>
              `<option value="${esc(p.patient_uid)}">${esc(p.full_name)} (${esc(p.patient_uid)} · Age ${esc(p.age)})</option>`
          )
          .join("");
    } else {
      noPatientBox.style.display = "block";
    }

    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    const previewStrip = document.getElementById("preview-strip");
    const previewThumb = document.getElementById("preview-thumb");
    const previewName = document.getElementById("preview-name");
    const previewSize = document.getElementById("preview-size");
    const previewDims = document.getElementById("preview-dims");
    const removeBtn = document.getElementById("remove-btn");
    const replaceBtn = document.getElementById("replace-btn");
    const fileError = document.getElementById("file-error");
    const analyzeBtn = document.getElementById("analyze-btn");
    const loader = document.getElementById("loader");
    const imageModeSelect = document.getElementById("image-mode-select");

    const maxBytes = ctx.max_upload_bytes || 25 * 1024 * 1024;
    const maxMbLabel = ctx.max_upload_mb || "25";
    const maxLabelEl = document.getElementById("max-upload-label");
    if (maxLabelEl) maxLabelEl.textContent = `Supports PNG, JPG, JPEG · Maximum file size ${maxMbLabel} MB`;

    let selectedFile = null;
    const ALLOWED_TYPES = ["image/jpeg", "image/png"];
    const ALLOWED_EXT = /\.(jpe?g|png)$/i;

    const fmtBytes = (b) => (b < 1024 ? b + " B" : b < 1048576 ? (b / 1024).toFixed(1) + " KB" : (b / 1048576).toFixed(1) + " MB");
    const showError = (msg) => {
      fileError.textContent = msg;
      fileError.style.display = "flex";
    };
    const clearError = () => {
      fileError.style.display = "none";
      fileError.textContent = "";
    };
    const updateAnalyzeState = () => {
      analyzeBtn.disabled = !(selectedFile && patientSelect && patientSelect.value.trim().length > 0);
    };
    const validateFile = (file) => {
      if (!file) return "No file selected.";
      if (!(ALLOWED_TYPES.includes(file.type) || ALLOWED_EXT.test(file.name))) {
        return "Unsupported file type. Upload a JPG, JPEG, or PNG mammogram image.";
      }
      if (file.size <= 0) return "Selected file is empty.";
      if (file.size > maxBytes) return `File exceeds maximum allowed size of ${maxMbLabel} MB.`;
      return null;
    };
    const setFile = (file) => {
      const err = validateFile(file);
      if (err) {
        showError(err);
        selectedFile = null;
        previewStrip.style.display = "none";
        updateAnalyzeState();
        return;
      }
      clearError();
      selectedFile = file;
      previewName.textContent = file.name;
      previewSize.textContent = fmtBytes(file.size);
      previewDims.textContent = "Reading dimensions...";
      const reader = new FileReader();
      reader.onload = (ev) => {
        previewThumb.src = ev.target.result;
        const probe = new Image();
        probe.onload = () => {
          previewDims.textContent = `${probe.naturalWidth} × ${probe.naturalHeight} px`;
        };
        probe.onerror = () => {
          previewDims.textContent = "Image preview ready";
        };
        probe.src = ev.target.result;
      };
      reader.readAsDataURL(file);
      previewStrip.style.display = "flex";
      dropzone.style.display = "none";
      updateAnalyzeState();
    };
    const clearFile = () => {
      selectedFile = null;
      fileInput.value = "";
      previewThumb.src = "";
      previewStrip.style.display = "none";
      dropzone.style.display = "block";
      clearError();
      updateAnalyzeState();
    };

    dropzone.addEventListener("click", (e) => {
      if (e.target !== fileInput) fileInput.click();
    });
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) setFile(fileInput.files[0]);
    });
    ["dragenter", "dragover"].forEach((ev) =>
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      })
    );
    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) setFile(files[0]);
    });
    removeBtn.addEventListener("click", clearFile);
    replaceBtn.addEventListener("click", () => fileInput.click());
    patientSelect.addEventListener("change", updateAnalyzeState);

    const defaultBtnText = analyzeBtn.textContent.trim();
    analyzeBtn.addEventListener("click", async () => {
      if (!selectedFile) return showError("Please select a mammogram image first.");
      const puid = patientSelect.value.trim();
      if (!puid) return showError("Please register or select a patient before starting scan inspection.");
      clearError();
      loader.classList.add("active");
      analyzeBtn.disabled = true;
      analyzeBtn.textContent = "Inspecting Mammogram...";

      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("patient_uid", puid);
      formData.append("image_mode", imageModeSelect ? imageModeSelect.value : "auto");

      try {
        const { ok, data } = await apiFetch("/api/predict", {
          method: "POST",
          body: formData,
        });
        loader.classList.remove("active");
        if (ok && data && data.success && data.analysis_uid) {
          window.location.href = `result.html?analysis_uid=${encodeURIComponent(data.analysis_uid)}`;
        } else {
          analyzeBtn.disabled = false;
          analyzeBtn.textContent = defaultBtnText;
          showError((data && data.error) || "Scan inspection failed. Please check the uploaded image.");
        }
      } catch (err) {
        loader.classList.remove("active");
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = defaultBtnText;
        showError("Network error while inspecting scan: " + err.message);
      }
    });
    updateAnalyzeState();
  }

  async function initPatientsPage() {
    renderFlashHost();
    const user = await requireAuthOrRedirect();
    if (!user) return;
    renderAppShell("patients", true);

    const q = queryParam("q");
    const page = queryParam("page") || "1";
    const searchInput = document.getElementById("patients-search-input");
    const clearBtn = document.getElementById("patients-clear-btn");
    if (searchInput) searchInput.value = q;
    if (clearBtn) clearBtn.style.display = q ? "inline-flex" : "none";

    document.getElementById("patients-search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const val = searchInput.value.trim();
      window.location.href = val ? `patients.html?q=${encodeURIComponent(val)}` : "patients.html";
    });

    const { ok, data } = await apiFetch(
      `/api/patients?page=${encodeURIComponent(page)}${q ? `&q=${encodeURIComponent(q)}` : ""}`
    );
    if (!ok || !data) return;

    const st = data.stats || {};
    document.getElementById("kpi-total-patients").setAttribute("data-countup", st.total_patients || 0);
    document.getElementById("kpi-total-patients").textContent = st.total_patients || 0;
    document.getElementById("kpi-total-analyses").setAttribute("data-countup", st.total_analyses || 0);
    document.getElementById("kpi-total-analyses").textContent = st.total_analyses || 0;
    document.getElementById("kpi-confirmed").setAttribute("data-countup", st.confirmed_analyses || 0);
    document.getElementById("kpi-confirmed").textContent = st.confirmed_analyses || 0;
    document.getElementById("kpi-pending").setAttribute("data-countup", st.pending_analyses || 0);
    document.getElementById("kpi-pending").textContent = st.pending_analyses || 0;

    const dirWrap = document.getElementById("patients-table-container");
    const pts = data.patients || [];
    if (pts.length) {
      dirWrap.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Patient</th><th>Age</th><th>Hospital MRN</th><th>Scans</th><th>Registered</th><th style="text-align:right;">Actions</th></tr></thead><tbody>${pts.map((p) => `
        <tr>
          <td><div style="display:flex;align-items:center;gap:10px;"><div class="avatar-badge" style="width:34px;height:34px;font-size:12px;">${esc((p.full_name || "PT").slice(0, 2).toUpperCase())}</div><div><div class="cell-truncate" style="font-weight:700;color:var(--text-primary);"><a href="patient-detail.html?patient_uid=${encodeURIComponent(p.patient_uid)}">${esc(p.full_name)}</a></div><div style="font-size:11.5px;color:var(--text-muted);">${esc(p.patient_uid)}</div></div></div></td>
          <td>${esc(p.age)} yrs</td>
          <td>${esc(p.hospital_patient_id || "—")}</td>
          <td><span class="chip chip-blue">${p.scan_count || 0} scan${(p.scan_count || 0) === 1 ? "" : "s"}</span></td>
          <td style="font-size:12.5px;color:var(--text-muted);">${fmtDate(p.created_at, false)}</td>
          <td style="text-align:right;"><div style="display:inline-flex;gap:6px;"><a href="patient-detail.html?patient_uid=${encodeURIComponent(p.patient_uid)}" class="btn btn-outline btn-sm">Record</a><a href="analyze.html?patient_uid=${encodeURIComponent(p.patient_uid)}" class="btn btn-teal btn-sm">+ Inspect</a></div></td>
        </tr>`).join("")}</tbody></table></div>`;
    } else {
      dirWrap.innerHTML = `<div class="empty-state"><p>${q ? "No patient records matched your search query." : "No patient records found yet."}</p><a href="register.html" class="btn btn-primary btn-sm" style="margin-top:10px;">+ Register New Patient</a></div>`;
    }

    const pg = data.pagination || {};
    const pagEl = document.getElementById("patients-pagination");
    if (pg.pages > 1) {
      pagEl.innerHTML = `
        ${pg.has_prev ? `<a href="patients.html?page=${pg.prev_num}${q ? `&q=${encodeURIComponent(q)}` : ""}" class="btn btn-outline btn-sm">← Prev</a>` : ""}
        <span style="font-size:13px;color:var(--text-muted);padding:0 10px;">Page ${pg.page} of ${pg.pages}</span>
        ${pg.has_next ? `<a href="patients.html?page=${pg.next_num}${q ? `&q=${encodeURIComponent(q)}` : ""}" class="btn btn-outline btn-sm">Next →</a>` : ""}`;
    }

    const recentWrap = document.getElementById("patients-recent-analyses");
    const rec = data.recent_analyses || [];
    if (rec.length) {
      recentWrap.style.display = "block";
      document.getElementById("patients-recent-body").innerHTML = rec.map((a) => {
        const pVal = (a.malignancy_probability * 100).toFixed(1);
        const isMal = a.predicted_class === "MALIGNANT";
        return `<tr>
          <td style="font-weight:600;">${esc(a.analysis_uid)}</td>
          <td><div class="cell-truncate">${esc(a.patient ? a.patient.full_name : "—")}</div></td>
          <td><span class="chip ${isMal ? "chip-malignant" : "chip-benign"}">${isMal ? "Malignant" : "Benign"}</span></td>
          <td><div class="mini-prob-cell"><span>${pVal}%</span><span class="mini-prob-track"><span class="mini-prob-fill" style="width:${pVal}%;background:${isMal ? "var(--malignant)" : "var(--teal)"};"></span></span></div></td>
          <td><span class="chip ${a.analysis_status === "confirmed" ? "chip-teal" : "chip-warn"}">${a.analysis_status === "confirmed" ? "Saved" : "Pending"}</span></td>
          <td style="text-align:right;"><a href="result.html?analysis_uid=${encodeURIComponent(a.analysis_uid)}" class="btn btn-outline btn-sm">Open</a></td>
        </tr>`;
      }).join("");
    }
    window.MammoScanUI.initDynamicVisuals();
  }

  async function initPatientDetailPage() {
    renderFlashHost();
    const user = await requireAuthOrRedirect();
    if (!user) return;
    renderAppShell("patient-detail", true);

    const puid = queryParam("patient_uid") || pathSegmentAfter("patients");
    if (!puid) {
      window.location.href = "patients.html";
      return;
    }

    const { ok, status, data } = await apiFetch(`/api/patients/${encodeURIComponent(puid)}`);
    if (!ok || !data) {
      showInlineAlert("detail-alert", "error", (data && data.error) || `Unable to load patient record (${status}).`);
      return;
    }
    const p = data.patient;
    const analyses = data.analyses || [];

    document.getElementById("bc-patient-uid").textContent = p.patient_uid;
    document.getElementById("pt-initials").textContent = (p.full_name || "PT").slice(0, 2).toUpperCase();
    document.getElementById("pt-full-name").textContent = p.full_name;
    document.getElementById("pt-meta-line").textContent =
      `${p.patient_uid} · ${p.age} years old${p.hospital_patient_id ? ` · Hospital MRN: ${p.hospital_patient_id}` : ""} · Registered ${fmtDate(p.created_at, false)}`;
    document.getElementById("pt-inspect-top").href = `analyze.html?patient_uid=${encodeURIComponent(p.patient_uid)}`;
    document.getElementById("pt-inspect-history").href = `analyze.html?patient_uid=${encodeURIComponent(p.patient_uid)}`;
    document.getElementById("kv-uid").textContent = p.patient_uid;
    document.getElementById("kv-age").textContent = `${p.age} years`;
    document.getElementById("kv-phone").textContent = p.phone || "Not provided";
    document.getElementById("kv-email").textContent = p.email || "Not provided";
    document.getElementById("kv-mrn").textContent = p.hospital_patient_id || "Not recorded";
    document.getElementById("kv-clinic").textContent = p.clinic_name || "MammoScan Workspace";
    document.getElementById("kv-history").textContent = p.previous_breast_history || "No prior breast history recorded.";
    document.getElementById("kv-notes").textContent = p.clinical_notes || "No referral notes recorded.";
    document.getElementById("history-subtitle").textContent = `All AI evaluations linked to ${p.full_name}`;
    document.getElementById("delete-modal-desc").innerHTML = `This action will permanently remove <strong>${esc(p.full_name)}</strong> (${esc(p.patient_uid)}) along with all associated mammogram scans and AI inspection reports. This cannot be undone.`;

    const wrap = document.getElementById("patient-analyses-wrap");
    if (analyses.length) {
      wrap.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Report ID</th><th>Evaluated</th><th>Framing</th><th>Prediction</th><th>Probability</th><th>Status</th><th style="text-align:right;">Action</th></tr></thead><tbody>${analyses.map((a) => {
        const pVal = (a.malignancy_probability * 100).toFixed(1);
        const isMal = a.predicted_class === "MALIGNANT";
        return `<tr>
          <td style="font-weight:700;">${esc(a.analysis_uid)}</td>
          <td style="font-size:12.5px;color:var(--text-muted);">${fmtDate(a.created_at, false)}</td>
          <td>${a.image_type === "full_mammogram" ? "Full Mammogram" : "Focused ROI"}</td>
          <td><span class="chip ${isMal ? "chip-malignant" : "chip-benign"}">${isMal ? "Malignant" : "Benign"}</span></td>
          <td><div class="mini-prob-cell"><span>${pVal}%</span><span class="mini-prob-track"><span class="mini-prob-fill" style="width:${pVal}%;background:${isMal ? "var(--malignant)" : "var(--teal)"};"></span></span></div></td>
          <td><span class="chip ${a.analysis_status === "confirmed" ? "chip-teal" : "chip-warn"}">${a.analysis_status === "confirmed" ? "Saved Report" : "Pending Review"}</span></td>
          <td style="text-align:right;"><a href="result.html?analysis_uid=${encodeURIComponent(a.analysis_uid)}" class="btn btn-outline btn-sm">View Report</a></td>
        </tr>`;
      }).join("")}</tbody></table></div>`;
    } else {
      wrap.innerHTML = `<div class="empty-state"><p>No mammogram inspections have been completed for this patient yet.</p><a href="analyze.html?patient_uid=${encodeURIComponent(p.patient_uid)}" class="btn btn-primary btn-sm" style="margin-top:10px;">Upload &amp; Inspect First Scan</a></div>`;
    }

    document.getElementById("confirm-delete-patient-btn").addEventListener("click", async () => {
      const delResp = await apiFetch(`/api/patients/${encodeURIComponent(p.patient_uid)}`, { method: "DELETE" });
      if (delResp.ok && delResp.data && delResp.data.success) {
        setFlash("success", delResp.data.message || "Patient deleted.");
        window.location.href = "patients.html";
      } else {
        showInlineAlert("detail-alert", "error", (delResp.data && delResp.data.error) || "Failed to delete patient.");
      }
    });
  }

  async function initHistoryPage() {
    renderFlashHost();
    const user = await requireAuthOrRedirect();
    if (!user) return;
    renderAppShell("history", true);

    const q = queryParam("q");
    const result = queryParam("result");
    const status = queryParam("status");
    const page = queryParam("page") || "1";

    document.getElementById("history-q").value = q;
    document.getElementById("history-result").value = result;
    document.getElementById("history-status").value = status;
    document.getElementById("history-reset-btn").style.display = q || result || status ? "inline-flex" : "none";

    document.getElementById("history-filter-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const params = new URLSearchParams();
      const nq = document.getElementById("history-q").value.trim();
      const nr = document.getElementById("history-result").value;
      const ns = document.getElementById("history-status").value;
      if (nq) params.set("q", nq);
      if (nr) params.set("result", nr);
      if (ns) params.set("status", ns);
      const qs = params.toString();
      window.location.href = qs ? `history.html?${qs}` : "history.html";
    });

    const apiParams = new URLSearchParams();
    apiParams.set("page", page);
    if (q) apiParams.set("q", q);
    if (result) apiParams.set("result", result);
    if (status) apiParams.set("status", status);

    const { ok, data } = await apiFetch(`/api/history?${apiParams.toString()}`);
    if (!ok || !data) return;

    const st = data.stats || {};
    document.getElementById("hist-total").textContent = st.total_scans || 0;
    document.getElementById("hist-total").setAttribute("data-countup", st.total_scans || 0);
    document.getElementById("hist-saved").textContent = st.saved_reports || 0;
    document.getElementById("hist-saved").setAttribute("data-countup", st.saved_reports || 0);
    document.getElementById("hist-pending").textContent = st.pending_reviews || 0;
    document.getElementById("hist-pending").setAttribute("data-countup", st.pending_reviews || 0);

    const wrap = document.getElementById("history-table-wrap");
    const items = data.analyses || [];
    if (items.length) {
      wrap.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Report ID</th><th>Patient</th><th>Date</th><th>Framing</th><th>Prediction</th><th>Probability</th><th>Status</th><th style="text-align:right;">Action</th></tr></thead><tbody>${items.map((a) => {
        const pVal = (a.malignancy_probability * 100).toFixed(1);
        const isMal = a.predicted_class === "MALIGNANT";
        return `<tr>
          <td style="font-weight:700;">${esc(a.analysis_uid)}</td>
          <td>${a.patient ? `<div class="cell-truncate" style="font-weight:600;color:var(--text-primary);"><a href="patient-detail.html?patient_uid=${encodeURIComponent(a.patient.patient_uid)}">${esc(a.patient.full_name)}</a></div><div style="font-size:11.5px;color:var(--text-muted);">${esc(a.patient.patient_uid)}</div>` : "—"}</td>
          <td style="font-size:12.5px;color:var(--text-muted);">${fmtDate(a.created_at, false)}</td>
          <td>${a.image_type === "full_mammogram" ? "Full Mammogram" : "Focused ROI"}</td>
          <td><span class="chip ${isMal ? "chip-malignant" : "chip-benign"}">${isMal ? "Malignant" : "Benign"}</span></td>
          <td><div class="mini-prob-cell"><span>${pVal}%</span><span class="mini-prob-track"><span class="mini-prob-fill" style="width:${pVal}%;background:${isMal ? "var(--malignant)" : "var(--teal)"};"></span></span></div></td>
          <td><span class="chip ${a.analysis_status === "confirmed" ? "chip-teal" : "chip-warn"}">${a.analysis_status === "confirmed" ? "Saved Report" : "Pending Review"}</span></td>
          <td style="text-align:right;"><a href="result.html?analysis_uid=${encodeURIComponent(a.analysis_uid)}" class="btn btn-outline btn-sm">View Report</a></td>
        </tr>`;
      }).join("")}</tbody></table></div>`;
    } else {
      wrap.innerHTML = `<div class="empty-state"><p>${q || result || status ? "No scans matched your active filters." : "No mammogram inspections recorded yet."}</p><a href="analyze.html" class="btn btn-teal btn-sm" style="margin-top:10px;">Inspect First Mammogram</a></div>`;
    }

    const pg = data.pagination || {};
    const pagEl = document.getElementById("history-pagination");
    if (pg.pages > 1) {
      const linkFor = (pnum) => {
        const p = new URLSearchParams();
        p.set("page", String(pnum));
        if (q) p.set("q", q);
        if (result) p.set("result", result);
        if (status) p.set("status", status);
        return `history.html?${p.toString()}`;
      };
      pagEl.innerHTML = `
        ${pg.has_prev ? `<a href="${linkFor(pg.prev_num)}" class="btn btn-outline btn-sm">← Prev</a>` : ""}
        <span style="font-size:13px;color:var(--text-muted);padding:0 10px;">Page ${pg.page} of ${pg.pages}</span>
        ${pg.has_next ? `<a href="${linkFor(pg.next_num)}" class="btn btn-outline btn-sm">Next →</a>` : ""}`;
    }
    window.MammoScanUI.initDynamicVisuals();
  }

  async function initResultPage() {
    renderFlashHost();
    const user = await requireAuthOrRedirect();
    if (!user) return;
    renderAppShell("result", true);

    const auid = queryParam("analysis_uid") || pathSegmentAfter("results");
    if (!auid) {
      window.location.href = "history.html";
      return;
    }

    const { ok, status, data } = await apiFetch(`/api/results/${encodeURIComponent(auid)}`);
    if (!ok || !data) {
      showInlineAlert("result-alert", "error", (data && data.error) || `Unable to load report (${status}).`);
      return;
    }

    const a = data.analysis;
    const pt = data.patient;
    const isMal = a.predicted_class === "MALIGNANT";
    const probPct = (a.malignancy_probability * 100).toFixed(1);
    const band = a.score_band || {};

    document.getElementById("res-header-meta").innerHTML = `Report ID <strong>${esc(a.analysis_uid)}</strong> · Evaluated ${fmtDate(a.created_at, true)}`;
    if (pt) {
      const bc = document.getElementById("res-bc-patient");
      bc.href = `patient-detail.html?patient_uid=${encodeURIComponent(pt.patient_uid)}`;
      bc.textContent = pt.full_name;
      bc.style.display = "inline";
      document.getElementById("res-bc-sep").style.display = "inline";
      document.getElementById("res-back-patient").href = bc.href;
      document.getElementById("res-back-patient").style.display = "inline-flex";
      document.getElementById("res-open-profile").href = bc.href;
      document.getElementById("res-open-profile").style.display = "inline-flex";
      document.getElementById("res-inspect-another").href = `analyze.html?patient_uid=${encodeURIComponent(pt.patient_uid)}`;
    }
    document.getElementById("res-bc-uid").textContent = `Report ${a.analysis_uid}`;

    if (a.image_type_warning || a.image_type === "full_mammogram") {
      document.getElementById("full-mammo-notice").style.display = "flex";
    }

    const resultCard = document.getElementById("res-prediction-card");
    resultCard.style.borderTop = `3px solid ${isMal ? "var(--malignant)" : "var(--benign)"}`;
    document.getElementById("res-chips").innerHTML = `
      <span class="chip ${isMal ? "chip-malignant" : "chip-benign"}" style="font-size:12.5px;padding:5px 12px;">Prediction: ${isMal ? "Malignant" : "Benign"}</span>
      <span class="chip ${a.analysis_status === "confirmed" ? "chip-teal" : "chip-warn"}" id="res-status-chip">${a.analysis_status === "confirmed" ? "Saved Report" : "Pending Review"}</span>`;
    document.getElementById("res-prob-value").textContent = `${probPct}%`;
    document.getElementById("res-prob-value").style.color = isMal ? "var(--malignant)" : "var(--benign)";
    document.getElementById("res-score-band").className = `chip ${band.chip_class || "chip-teal"}`;
    document.getElementById("res-score-band").textContent = band.label || "";
    const barEl = document.getElementById("res-prob-bar");
    barEl.style.background = isMal ? "var(--malignant)" : "var(--teal)";
    barEl.setAttribute("data-bar-width", `${probPct}%`);
    document.getElementById("res-interp").innerHTML = `<strong style="color:var(--text-primary);">Interpretation:</strong> ${esc(band.detail || "")}`;

    document.getElementById("res-pt-name").textContent = pt ? pt.full_name : "Unknown Patient";
    document.getElementById("res-pt-uid").textContent = pt ? pt.patient_uid : "—";
    document.getElementById("res-pt-age").textContent = pt ? `${pt.age} years` : "—";
    document.getElementById("res-pt-mrn").textContent = pt && pt.hospital_patient_id ? pt.hospital_patient_id : "Not recorded";
    document.getElementById("res-framing").textContent =
      a.image_type === "full_mammogram" ? "Full Mammogram Image" : a.image_type === "roi_crop" ? "Focused Lesion Crop (ROI)" : "Standardized Input";
    document.getElementById("res-status-text").textContent =
      a.analysis_status === "confirmed" ? "Saved Report (Confirmed)" : "Pending Clinician Review";
    document.getElementById("res-clinical-note").textContent = isMal
      ? "Elevated malignancy risk warrants thorough radiological review and correlation with clinical findings."
      : "A benign AI prediction does not confirm absence of malignancy; correlate with full clinical examination.";

    const vizChip = document.getElementById("res-viz-chip");
    const vizHost = document.getElementById("res-viz-body");
    if (isMal) {
      vizChip.className = "chip chip-malignant";
      vizChip.textContent = "Malignant Attention Overlay Active";
      vizHost.innerHTML = `
        <div class="img-viewer-bar no-print">
          <div class="img-tabs" role="tablist" aria-label="Imaging view modes">
            <button type="button" class="img-tab active" data-panel="panel-duo">Side-by-Side Comparison</button>
            <button type="button" class="img-tab" data-panel="panel-scan">Uploaded Mammogram</button>
            <button type="button" class="img-tab" data-panel="panel-attention">AI Attention Overlay</button>
          </div>
          <div class="img-zoom-controls"><button type="button" class="zoom-btn active" data-zoom-level="1">1×</button><button type="button" class="zoom-btn" data-zoom-level="1.5">1.5×</button><button type="button" class="zoom-btn" data-zoom-level="2">2×</button><button type="button" class="zoom-btn" id="expand-scan-btn">Expand</button></div>
        </div>
        <div id="panel-duo" class="img-panel active"><div class="img-duo">
          <div class="img-preview-box"><div class="img-preview-stage"><img data-secure-kind="scan" alt="Uploaded mammogram scan"></div><div class="img-caption">Uploaded Mammogram</div></div>
          <div class="img-preview-box"><div class="img-preview-stage"><img data-secure-kind="gradcam" alt="AI attention visualization highlighting regions influencing malignant prediction"></div><div class="img-caption">AI Attention Visualization (Malignant Focus)</div></div>
        </div></div>
        <div id="panel-scan" class="img-panel"><div class="img-preview-box" style="max-width:560px;margin:0 auto;"><div class="img-preview-stage"><img data-secure-kind="scan" alt="Uploaded mammogram scan"></div><div class="img-caption">Uploaded Mammogram</div></div></div>
        <div id="panel-attention" class="img-panel"><div class="img-preview-box" style="max-width:560px;margin:0 auto;"><div class="img-preview-stage"><img data-secure-kind="gradcam" alt="AI attention visualization"></div><div class="img-caption">AI Attention Visualization (Malignant Focus)</div></div></div>
        <div class="alert alert-info" style="margin-top:16px;margin-bottom:0;"><div><strong>Interpretation Notice:</strong> This visualization highlights image regions that influenced the AI model. It is not a confirmed cancer boundary or medical diagnosis.</div></div>`;
      vizHost.querySelectorAll("img[data-secure-kind='scan']").forEach((img) => loadPrivateImage(img, a.analysis_uid, "scan"));
      vizHost.querySelectorAll("img[data-secure-kind='gradcam']").forEach((img) => loadPrivateImage(img, a.analysis_uid, "gradcam"));
    } else {
      vizChip.className = "chip chip-teal";
      vizChip.textContent = "Standard Review View";
      vizHost.innerHTML = `
        <div class="img-viewer-bar no-print"><div style="font-size:13px;font-weight:600;color:var(--text-sec);">Uploaded Mammogram Inspection</div><div class="img-zoom-controls"><button type="button" class="zoom-btn active" data-zoom-level="1">1×</button><button type="button" class="zoom-btn" data-zoom-level="1.5">1.5×</button><button type="button" class="zoom-btn" data-zoom-level="2">2×</button><button type="button" class="zoom-btn" id="expand-scan-btn">Expand</button></div></div>
        <div class="grid-2" style="gap:20px;align-items:center;">
          <div class="img-preview-box" style="max-width:460px;"><div class="img-preview-stage"><img data-secure-kind="scan" alt="Uploaded mammogram scan"></div><div class="img-caption">Uploaded Mammogram</div></div>
          <div style="padding:20px;background:var(--bg-surface-alt);border:1px solid var(--border);border-radius:var(--radius-sm);"><div style="font-size:15px;font-weight:700;color:var(--text-primary);margin-bottom:8px;">No malignant-focused visualization is displayed for this scan.</div><p style="font-size:13.5px;color:var(--text-sec);line-height:1.6;">Malignant attention overlays are displayed strictly for malignant predictions. A benign prediction does not confirm that cancer is absent and must be evaluated alongside complete clinical history and standard imaging review.</p></div>
        </div>`;
      vizHost.querySelectorAll("img[data-secure-kind='scan']").forEach((img) => loadPrivateImage(img, a.analysis_uid, "scan"));
    }

    const notesEl = document.getElementById("clinician-notes");
    const savedBox = document.getElementById("saved-observations-body");
    const confirmBtn = document.getElementById("confirm-notes-btn");
    notesEl.value = a.notes || "";
    const renderSavedNotes = (an) => {
      confirmBtn.textContent = an.analysis_status === "confirmed" ? "Update Saved Report & Notes" : "Confirm & Save Report to Patient Record";
      document.getElementById("saved-badge").style.display = an.analysis_status === "confirmed" ? "inline-flex" : "none";
      if (an.notes) {
        savedBox.innerHTML = `<div style="padding:14px 16px;background:var(--bg-surface-alt);border:1px solid var(--border);border-radius:var(--radius-sm);font-size:13.5px;line-height:1.65;color:var(--text-primary);white-space:pre-line;">${esc(an.notes)}</div>`;
      } else {
        savedBox.innerHTML = `<div class="empty-state" style="padding:26px 16px;"><p>No clinician notes have been saved for this inspection yet.</p></div>`;
      }
    };
    renderSavedNotes(a);

    document.getElementById("confirm-result-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const resp = await apiFetch(`/api/results/${encodeURIComponent(a.analysis_uid)}/confirm`, {
        method: "POST",
        json: { notes: notesEl.value },
      });
      if (resp.ok && resp.data && resp.data.success) {
        showInlineAlert("result-alert", "success", resp.data.message);
        document.getElementById("res-status-chip").className = "chip chip-teal";
        document.getElementById("res-status-chip").textContent = "Saved Report";
        document.getElementById("res-status-text").textContent = "Saved Report (Confirmed)";
        renderSavedNotes(resp.data.analysis);
      } else {
        showInlineAlert("result-alert", "error", (resp.data && resp.data.error) || "Error saving notes.");
      }
    });

    window.MammoScanUI.initDynamicVisuals();
    window.MammoScanUI.initReportViewer();
  }

  async function initSettingsPage() {
    renderFlashHost();
    const user = await requireAuthOrRedirect();
    if (!user) return;
    renderAppShell("settings", true);

    const { ok, data } = await apiFetch("/api/settings");
    const u = (ok && data && data.user) || user;
    document.getElementById("set-role").textContent = u.role || "Radiologist";
    document.getElementById("set-initials").textContent = (u.full_name || "CL").slice(0, 2).toUpperCase();
    document.getElementById("set-name-head").textContent = u.full_name;
    document.getElementById("set-email-head").textContent = u.email || "";
    document.getElementById("set-username").textContent = u.username;
    document.getElementById("set-email").textContent = u.email || "Not provided";
    document.getElementById("set-full-name").textContent = u.full_name;

    document.getElementById("password-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const resp = await apiFetch("/api/settings/password", {
        method: "POST",
        json: {
          current_password: document.getElementById("current_password").value,
          new_password: document.getElementById("new_password").value,
          confirm_password: document.getElementById("confirm_password").value,
        },
      });
      if (resp.ok && resp.data && resp.data.success) {
        if (resp.data.token) setAuthSession(resp.data.token, u, true);
        showInlineAlert("settings-alert", "success", resp.data.message || "Password updated.");
        e.target.reset();
      } else {
        showInlineAlert("settings-alert", "error", (resp.data && resp.data.error) || "Unable to update password.");
      }
    });
  }

  async function initPublicInfoPage(pageName) {
    renderFlashHost();
    let authed = false;
    try {
      const { ok, data } = await apiFetch("/api/auth/me", { skipAuthRedirect: true });
      authed = !!(ok && data && data.authenticated);
    } catch (_) {
      authed = !!getCachedUser() && !!getAuthToken();
    }
    renderAppShell(pageName, authed);
  }

  window.MammoScanAPI = {
    getApiBaseUrl,
    apiFetch,
    loadPrivateImage,
  };

  document.addEventListener("DOMContentLoaded", () => {
    const page = document.body.dataset.page || "";
    if (page === "login") initLoginPage();
    else if (page === "signup") initSignupPage();
    else if (page === "forgot-password") initForgotPasswordPage();
    else if (page === "reset-password") initResetPasswordPage();
    else if (page === "index") initDashboardPage();
    else if (page === "register") initRegisterPage();
    else if (page === "analyze") initAnalyzePage();
    else if (page === "patients") initPatientsPage();
    else if (page === "patient-detail") initPatientDetailPage();
    else if (page === "history") initHistoryPage();
    else if (page === "result") initResultPage();
    else if (page === "settings") initSettingsPage();
    else if (page === "performance" || page === "methodology") initPublicInfoPage(page);
  });
})();
