# MammoScan AI — Split Deployment Guide (Vercel Frontend + Render Backend)

This workspace (`MammoScan_Deployment`) preserves the full original codebase, model weights, and local development server while splitting deployment into two independent apps from the same repository:

1. **Frontend (`frontend/`) → Vercel**
   - Static HTML/CSS/JS workspace built cleanly via `frontend/build.mjs` (`0` third-party npm packages).
   - **Vercel Project Settings:**
     - **Root Directory:** `frontend`
     - **Build Command:** `node build.mjs` (configured in `frontend/vercel.json`)
     - **Output Directory:** `dist`
     - **Environment Variable:** `VITE_API_BASE_URL=https://your-mammoscan-backend.onrender.com`

2. **Backend (root `app.py`, `src/`, `outputs/`) → Render**
   - Flask + PyTorch ConvNeXt-Tiny (`outputs/improvement/ExpA_convnext_roi224_best.pt`) with REST endpoints (`/api/*`), `/health`, Bearer token authentication, CORS, and PostgreSQL + private `ScanMedia` persistence.
   - **Render Settings (`render.yaml`):**
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 180`
     - **Health Check Path:** `/health`
     - **Required Environment Variables:**
       - `MAMMOSCAN_SECRET_KEY`: random 64-char hex secret
       - `MAMMOSCAN_DATABASE_URL`: persistent PostgreSQL URI (`postgres://...` / `postgresql://...`)
       - `MAMMOSCAN_CORS_ORIGINS`: comma-separated Vercel URLs (e.g. `https://your-app.vercel.app`)
       - `MAMMOSCAN_STORE_MEDIA_IN_DB=1`
   - **Memory Note:** ConvNeXt-Tiny + PyTorch uses ~464–570 MB OS peak working set even after `mmap=True` + lazy load + head-only Grad-CAM optimization; Render Free (`512 MB` RAM) is very tight and may OOM under PyTorch load, so a Render instance with >= 2 GB RAM (or external inference) is recommended for production reliability.

3. **Local Development**
   - Backend: `python app.py` (serves classic Jinja app AND `/api/*` at `http://localhost:5000`)
   - Standalone Frontend: `cd frontend && node build.mjs && python -m http.server 3000 --directory dist` (open `http://localhost:3000`, communicates with `http://localhost:5000`)
