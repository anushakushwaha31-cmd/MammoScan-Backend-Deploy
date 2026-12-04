/**
 * MammoScan AI — Standalone UI Interaction Script
 * Handles theme persistence, mobile nav drawer, animated metrics/rings/tooltips,
 * zoom/tabs/lightbox, print, password toggles, and delete modal.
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

  function bindThemeControls() {
    const navThemeBtn = document.getElementById("theme-toggle-btn");
    if (navThemeBtn && !navThemeBtn.dataset.boundTheme) {
      navThemeBtn.dataset.boundTheme = "1";
      navThemeBtn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") || "light";
        applyTheme(current === "dark" ? "light" : "dark");
      });
    }

    document.querySelectorAll("[data-theme-radio]").forEach((radio) => {
      if (radio.dataset.boundTheme) return;
      radio.dataset.boundTheme = "1";
      radio.addEventListener("change", (e) => {
        if (e.target.checked) applyTheme(e.target.value);
      });
    });
    applyTheme(document.documentElement.getAttribute("data-theme") || savedTheme);
  }

  function bindNavbarDrawer() {
    const navToggle = document.getElementById("nav-toggle");
    const navLinks = document.getElementById("nav-links");
    if (navToggle && navLinks && !navToggle.dataset.boundNav) {
      navToggle.dataset.boundNav = "1";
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
  }

  function initDynamicVisuals() {
    document.querySelectorAll("[data-countup]").forEach((el) => {
      if (el.dataset.counted) return;
      el.dataset.counted = "1";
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

    const tipTargets = document.querySelectorAll("[data-chart-tip]");
    if (tipTargets.length > 0) {
      let tooltip = document.querySelector(".chart-tooltip");
      if (!tooltip) {
        tooltip = document.createElement("div");
        tooltip.className = "chart-tooltip";
        tooltip.setAttribute("role", "tooltip");
        document.body.appendChild(tooltip);
      }
      tipTargets.forEach((node) => {
        if (node.dataset.boundTip) return;
        node.dataset.boundTip = "1";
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
  }

  function initReportViewer() {
    document.querySelectorAll(".img-tabs").forEach((bar) => {
      if (bar.dataset.boundTabs) return;
      bar.dataset.boundTabs = "1";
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
        if (btn.dataset.boundZoom) return;
        btn.dataset.boundZoom = "1";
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
        if (img.dataset.boundLightbox) return;
        img.dataset.boundLightbox = "1";
        img.addEventListener("click", () => {
          const box = img.closest(".img-preview-box");
          const cap = box ? box.querySelector(".img-caption") : null;
          openLightbox(img.src, cap ? cap.textContent : img.alt);
        });
      });
      if (expandActiveBtn && !expandActiveBtn.dataset.boundLightbox) {
        expandActiveBtn.dataset.boundLightbox = "1";
        expandActiveBtn.addEventListener("click", () => {
          const activeImg = document.querySelector(".img-panel.active .img-preview-box img, .img-preview-stage img");
          if (!activeImg) return;
          const box = activeImg.closest(".img-preview-box");
          const cap = box ? box.querySelector(".img-caption") : null;
          openLightbox(activeImg.src, cap ? cap.textContent : activeImg.alt);
        });
      }
      if (closeLightboxBtn && !closeLightboxBtn.dataset.boundLightbox) {
        closeLightboxBtn.dataset.boundLightbox = "1";
        closeLightboxBtn.addEventListener("click", closeLightbox);
      }
      if (!lightboxModal.dataset.boundBackdrop) {
        lightboxModal.dataset.boundBackdrop = "1";
        lightboxModal.addEventListener("click", (e) => {
          if (e.target === lightboxModal) closeLightbox();
        });
        document.addEventListener("keydown", (e) => {
          if (e.key === "Escape" && lightboxModal.classList.contains("open")) closeLightbox();
        });
      }
    }

    const printReportBtn = document.getElementById("print-report-btn");
    if (printReportBtn && !printReportBtn.dataset.boundPrint) {
      printReportBtn.dataset.boundPrint = "1";
      printReportBtn.addEventListener("click", () => window.print());
    }
  }

  function bindPasswordToggles() {
    document.querySelectorAll("[data-pw-toggle]").forEach((btn) => {
      if (btn.dataset.boundPw) return;
      btn.dataset.boundPw = "1";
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
  }

  function bindDeleteModal() {
    const deleteTrigger = document.getElementById("delete-patient-btn");
    const deleteModal = document.getElementById("delete-modal");
    const cancelDelete = document.getElementById("cancel-delete-btn");
    if (deleteTrigger && deleteModal && !deleteTrigger.dataset.boundModal) {
      deleteTrigger.dataset.boundModal = "1";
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
  }

  window.MammoScanUI = {
    applyTheme,
    bindThemeControls,
    bindNavbarDrawer,
    initDynamicVisuals,
    initReportViewer,
    bindPasswordToggles,
    bindDeleteModal,
  };

  document.addEventListener("DOMContentLoaded", () => {
    bindThemeControls();
    bindNavbarDrawer();
    bindPasswordToggles();
    bindDeleteModal();
    initDynamicVisuals();
    initReportViewer();
  });
})();
