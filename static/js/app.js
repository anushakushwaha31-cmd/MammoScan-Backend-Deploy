/**
 * MammoScan AI — Frontend Application Script
 * Handles theme persistence, collapsible/mobile sidebar nav, count-up metrics,
 * animated SVG progress rings & hover tooltips, upload validation, pixel metadata,
 * dynamic mode hints, AJAX inspection, scan zoom/lightbox, report tabs, print, and modals.
 */
(function () {
  "use strict";

  const prefersReducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ── Theme Toggle & Persistence ────────────────────────────────────────────
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("mammoscan_theme", theme);
    } catch (_) {}
    document.querySelectorAll("[data-theme-label]").forEach((el) => {
      el.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
    });
    document.querySelectorAll("[data-theme-radio]").forEach((el) => {
      el.checked = el.value === theme;
    });
  }

  const savedTheme = (() => {
    try {
      return localStorage.getItem("mammoscan_theme") || "light";
    } catch (_) {
      return "light";
    }
  })();
  applyTheme(savedTheme);

  const navThemeBtn = document.getElementById("theme-toggle-btn");
  if (navThemeBtn) {
    navThemeBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  document.querySelectorAll("[data-theme-radio]").forEach((radio) => {
    radio.addEventListener("change", (e) => {
      if (e.target.checked) applyTheme(e.target.value);
    });
  });

  // ── Horizontal Mobile Navigation Drawer ───────────────────────────────────
  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("nav-links");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });
    document.addEventListener("click", (e) => {
      if (navLinks.classList.contains("open") && !navLinks.contains(e.target) && !navToggle.contains(e.target)) {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  // ── Dashboard Number Count-Up & Animated Progress Indicators ──────────────
  document.querySelectorAll("[data-countup]").forEach((el) => {
    const target = parseInt(el.getAttribute("data-countup"), 10);
    if (isNaN(target) || target <= 0 || prefersReducedMotion) {
      if (!isNaN(target)) el.textContent = String(target);
      return;
    }
    const duration = 520;
    const start = performance.now();
    function tick(now) {
      const progress = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = String(Math.round(target * eased));
      if (progress < 1) requestAnimationFrame(tick);
      else el.textContent = String(target);
    }
    requestAnimationFrame(tick);
  });

  document.querySelectorAll("[data-ring-offset]").forEach((circle) => {
    const targetOffset = circle.getAttribute("data-ring-offset");
    if (!targetOffset || prefersReducedMotion) {
      if (targetOffset) circle.setAttribute("stroke-dashoffset", targetOffset);
      return;
    }
    requestAnimationFrame(() => {
      setTimeout(() => circle.setAttribute("stroke-dashoffset", targetOffset), 60);
    });
  });

  document.querySelectorAll("[data-bar-width]").forEach((bar) => {
    const targetW = bar.getAttribute("data-bar-width");
    if (!targetW || prefersReducedMotion) {
      if (targetW) bar.style.width = targetW;
      return;
    }
    requestAnimationFrame(() => {
      setTimeout(() => {
        bar.style.width = targetW;
      }, 80);
    });
  });

  // ── Interactive Chart / Progress Hover Tooltips ───────────────────────────
  const tipTargets = document.querySelectorAll("[data-chart-tip]");
  if (tipTargets.length > 0) {
    const tooltip = document.createElement("div");
    tooltip.className = "chart-tooltip";
    tooltip.setAttribute("role", "tooltip");
    document.body.appendChild(tooltip);

    tipTargets.forEach((node) => {
      const showTip = (e) => {
        const text = node.getAttribute("data-chart-tip");
        if (!text) return;
        tooltip.textContent = text;
        const rect = node.getBoundingClientRect();
        const x = e.clientX ? e.clientX : rect.left + rect.width / 2;
        const y = e.clientY ? e.clientY : rect.top;
        tooltip.style.left = Math.max(80, Math.min(window.innerWidth - 80, x)) + "px";
        tooltip.style.top = y + "px";
        tooltip.classList.add("visible");
      };
      node.addEventListener("mouseenter", showTip);
      node.addEventListener("mousemove", showTip);
      node.addEventListener("mouseleave", () => tooltip.classList.remove("visible"));
      node.addEventListener("focus", showTip);
      node.addEventListener("blur", () => tooltip.classList.remove("visible"));
    });
  }

  // ── Report Image View Tabs, Zoom & Lightbox ───────────────────────────────
  document.querySelectorAll(".img-tabs").forEach((bar) => {
    bar.addEventListener("click", (e) => {
      const btn = e.target.closest(".img-tab");
      if (!btn) return;
      const target = btn.dataset.panel;
      bar.querySelectorAll(".img-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".img-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const pane = document.getElementById(target);
      if (pane) pane.classList.add("active");
    });
  });

  const zoomButtons = document.querySelectorAll("[data-zoom-level]");
  const zoomStages = document.querySelectorAll(".img-preview-stage");
  if (zoomButtons.length && zoomStages.length) {
    const setZoom = (level) => {
      zoomButtons.forEach((b) => b.classList.toggle("active", b.dataset.zoomLevel === level));
      zoomStages.forEach((stage) => {
        stage.classList.remove("zoom-15", "zoom-20");
        if (level === "1.5") stage.classList.add("zoom-15");
        if (level === "2") stage.classList.add("zoom-20");
      });
    };
    zoomButtons.forEach((btn) => {
      btn.addEventListener("click", () => setZoom(btn.dataset.zoomLevel));
    });
  }

  const lightboxModal = document.getElementById("img-lightbox-modal");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCaption = document.getElementById("lightbox-caption");
  const closeLightboxBtn = document.getElementById("close-lightbox-btn");
  const expandActiveBtn = document.getElementById("expand-scan-btn");

  function openLightbox(src, caption) {
    if (!lightboxModal || !lightboxImg || !src) return;
    lightboxImg.src = src;
    if (lightboxCaption) lightboxCaption.textContent = caption || "Mammogram Inspection Image";
    lightboxModal.classList.add("open");
  }
  function closeLightbox() {
    if (lightboxModal) lightboxModal.classList.remove("open");
  }

  if (lightboxModal) {
    document.querySelectorAll(".img-preview-stage img").forEach((img) => {
      img.addEventListener("click", () => {
        const box = img.closest(".img-preview-box");
        const cap = box ? box.querySelector(".img-caption") : null;
        openLightbox(img.src, cap ? cap.textContent : img.alt);
      });
    });
    if (expandActiveBtn) {
      expandActiveBtn.addEventListener("click", () => {
        const activeImg = document.querySelector(".img-panel.active .img-preview-box img, .img-preview-stage img");
        if (!activeImg) return;
        const box = activeImg.closest(".img-preview-box");
        const cap = box ? box.querySelector(".img-caption") : null;
        openLightbox(activeImg.src, cap ? cap.textContent : activeImg.alt);
      });
    }
    if (closeLightboxBtn) closeLightboxBtn.addEventListener("click", closeLightbox);
    lightboxModal.addEventListener("click", (e) => {
      if (e.target === lightboxModal) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && lightboxModal.classList.contains("open")) closeLightbox();
    });
  }

  // ── Print Report Button ───────────────────────────────────────────────────
  const printReportBtn = document.getElementById("print-report-btn");
  if (printReportBtn) {
    printReportBtn.addEventListener("click", () => window.print());
  }

  // ── Show / Hide Password Toggles ──────────────────────────────────────────
  document.querySelectorAll("[data-pw-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-pw-toggle");
      const input = targetId ? document.getElementById(targetId) : null;
      if (!input) return;
      const isHidden = input.type === "password";
      input.type = isHidden ? "text" : "password";
      btn.textContent = isHidden ? "Hide" : "Show";
      btn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
    });
  });

  // ── Confirmation Modal (Patient Deletion) ─────────────────────────────────
  const deleteTrigger = document.getElementById("delete-patient-btn");
  const deleteModal = document.getElementById("delete-modal");
  const cancelDelete = document.getElementById("cancel-delete-btn");
  if (deleteTrigger && deleteModal) {
    deleteTrigger.addEventListener("click", () => deleteModal.classList.add("open"));
    if (cancelDelete) {
      cancelDelete.addEventListener("click", () => deleteModal.classList.remove("open"));
    }
    deleteModal.addEventListener("click", (e) => {
      if (e.target === deleteModal) deleteModal.classList.remove("open");
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && deleteModal.classList.contains("open")) {
        deleteModal.classList.remove("open");
      }
    });
  }

  // ── Mammogram Upload & Scan Inspection (/upload, /analyze) ────────────────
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
  const patientSelect = document.getElementById("patient-uid-input");
  const imageModeSelect = document.getElementById("image-mode-select");
  const modeHint = document.querySelector("[data-mode-hint]");
  const csrfInput = document.getElementById("csrf-token-input");

  if (imageModeSelect && modeHint) {
    const MODE_HINTS = {
      auto: "Automatic Detection (Recommended): automatically distinguishes focused lesion crops from full-field mammograms.",
    };
    const updateModeHint = () => {
      modeHint.textContent = MODE_HINTS[imageModeSelect.value] || MODE_HINTS.auto;
    };
    imageModeSelect.addEventListener("change", updateModeHint);
    updateModeHint();
  }

  if (!dropzone || !fileInput) return;

  const ALLOWED_TYPES = ["image/jpeg", "image/png"];
  const ALLOWED_EXT = /\.(jpe?g|png)$/i;
  const MAX_BYTES = 25 * 1024 * 1024;
  let selectedFile = null;

  function fmtBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(1) + " MB";
  }

  function showError(msg) {
    if (!fileError) return;
    fileError.textContent = msg;
    fileError.style.display = "flex";
  }

  function clearError() {
    if (!fileError) return;
    fileError.style.display = "none";
    fileError.textContent = "";
  }

  function updateAnalyzeState() {
    const hasPatient = patientSelect && patientSelect.value.trim().length > 0;
    if (analyzeBtn) analyzeBtn.disabled = !(selectedFile && hasPatient);
  }

  function validateFile(file) {
    if (!file) return "No file selected.";
    const typeOk = ALLOWED_TYPES.includes(file.type) || ALLOWED_EXT.test(file.name);
    if (!typeOk) return "Unsupported file type. Upload a JPG, JPEG, or PNG mammogram image.";
    if (file.size <= 0) return "Selected file is empty.";
    if (file.size > MAX_BYTES) return "File exceeds maximum allowed size of 25 MB.";
    return null;
  }

  function setFile(file) {
    const err = validateFile(file);
    if (err) {
      showError(err);
      return;
    }
    clearError();
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      const dataUrl = e.target.result;
      if (previewThumb) previewThumb.src = dataUrl;
      if (previewName) previewName.textContent = file.name;
      if (previewSize) previewSize.textContent = fmtBytes(file.size);
      if (previewDims) {
        const probe = new Image();
        probe.onload = () => {
          previewDims.textContent = `${probe.naturalWidth} × ${probe.naturalHeight} px`;
        };
        probe.src = dataUrl;
      }
      if (previewStrip) previewStrip.style.display = "flex";
      updateAnalyzeState();
    };
    reader.readAsDataURL(file);
  }

  function clearFile() {
    selectedFile = null;
    fileInput.value = "";
    if (previewThumb) previewThumb.src = "";
    if (previewDims) previewDims.textContent = "";
    if (previewStrip) previewStrip.style.display = "none";
    clearError();
    updateAnalyzeState();
  }

  fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) setFile(e.target.files[0]);
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragging");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragging");
    if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
  });

  if (removeBtn) removeBtn.addEventListener("click", clearFile);
  if (replaceBtn) replaceBtn.addEventListener("click", () => fileInput.click());
  if (patientSelect) patientSelect.addEventListener("change", updateAnalyzeState);

  if (analyzeBtn) {
    const defaultBtnText = analyzeBtn.textContent;
    analyzeBtn.addEventListener("click", () => {
      if (!selectedFile) {
        showError("Please select a mammogram image first.");
        return;
      }
      const puid = patientSelect ? patientSelect.value.trim() : "";
      if (!puid) {
        showError("Please register or select a patient before starting scan inspection.");
        return;
      }

      clearError();
      if (loader) loader.classList.add("active");
      analyzeBtn.disabled = true;
      analyzeBtn.textContent = "Inspecting Mammogram...";

      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("patient_uid", puid);
      formData.append("image_mode", imageModeSelect ? imageModeSelect.value : "auto");
      if (csrfInput) formData.append("csrf_token", csrfInput.value);

      fetch("/predict", { method: "POST", body: formData })
        .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
        .then(({ ok, data }) => {
          if (loader) loader.classList.remove("active");
          if (ok && data.success && data.redirect_url) {
            window.location.href = data.redirect_url;
          } else {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = defaultBtnText;
            showError((data && data.error) || "Scan inspection failed. Please check the uploaded image.");
          }
        })
        .catch((err) => {
          if (loader) loader.classList.remove("active");
          analyzeBtn.disabled = false;
          analyzeBtn.textContent = defaultBtnText;
          showError("Network error while inspecting scan: " + err.message);
        });
    });
  }

  updateAnalyzeState();
})();
