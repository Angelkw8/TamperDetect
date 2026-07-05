# TamperDetect AI — Architecture

## Purpose
Concise architecture and data-flow documentation for the Flask-based image tamper-detection app in this repository.

## High-level Overview
- Web backend: `app.py` (Flask) — routing, auth, upload handling, report generation, security.
- Model inference: `inference.py` — load model, preprocess, predict. Weights: `segformer_flask.pth`.
- Storage: `uploads/` — original uploads, preview images, masks, overlays.
- Persistence: SQLite DB (configured in `config.py`) for users and contact messages.
- Optional LLM: Google Gemini via `google.genai` for concise analysis generation.

## Components & Responsibilities
- `app.py`: HTTP endpoints, CSRF, session auth, image validation, PDF report builder, LLM client calls.
- `inference.py`: model loading, image preprocessing, returning mask + per-pixel probability map.
- `templates/` + `static/`: frontend UI and client-side logic.
- `uploads/`: filesystem storage for artifacts (ensure `UPLOAD_FOLDER` is configured in `config.py`).

## Data Flow (Summary)
1. User uploads an image (POST `/upload`).
2. Server validates and saves the file to `uploads/`.
3. Server opens/verifies image → `preprocess()` → model inference (`run_model_prediction()`).
4. App generates mask, overlay, calculates scores, saves artifacts.
5. App returns JSON with artifact URLs and metadata; client may request PDF or LLM analysis.
6. Optional: `/ai-analysis` or `make_report_pdf()` calls Gemini with image bytes + prompt → returns human-readable analysis.

## Mermaid — Component Diagram
```mermaid
flowchart LR
  subgraph Client
    Browser[User Browser]
  end

  subgraph Backend
    Flask["Flask App\n(app.py)"]
    Inference["Model & Preproc\n(inference.py)\nsegformer_flask.pth"]
    Storage["Uploads/\n(mask, overlay, preview)"]
    DB["SQLite\n(config.py)"]
    Gemini["Google Gemini\n(optional LLM)"]
  end

  Browser -->|POST /upload (file)| Flask
  Browser -->|POST /predict (file or base64)| Flask
  Browser -->|POST /ai-analysis| Flask
  Browser -->|POST /download-report| Flask
  Browser -->|GET /uploads/<file>| Flask

  Flask -->|validate & save file| Storage
  Flask -->|open_verified_image → preprocess| Inference
  Inference -->|mask + prob| Flask
  Flask -->|save artifacts (mask/overlay/preview)| Storage
  Flask -->|persist users/messages| DB
  Flask -->|call for LLM analysis| Gemini
  Flask -->|serve files| Storage
  Storage -->|served file| Browser
  Gemini -->|analysis text| Flask
  Flask -->|JSON / PDF responses| Browser
```

## Mermaid — Sequence Diagram (upload → infer → report)
```mermaid
sequenceDiagram
  participant U as User
  participant B as Browser
  participant S as Flask Server
  participant M as Inference (model)
  participant FS as Storage (uploads/)
  participant G as Gemini (LLM)

  U->>B: Choose image, click Upload
  B->>S: POST /upload (multipart file, session cookie, csrf)
  S->>FS: save temporary file
  S->>M: open_verified_image -> preprocess -> predict
  M-->>S: mask + prob map
  S->>FS: save mask, overlay, preview
  S-->>B: JSON response with URLs + metadata
  B->>S: optional POST /ai-analysis (report data)
  S->>G: send image bytes + prompt
  G-->>S: analysis text
  S-->>B: analysis text or PDF download link
```

## Key Endpoints
- `POST /upload` — upload image and return detection result (mask/overlay URLs, confidence).
- `POST /predict` — accept file or base64 body; returns mask PNG.
- `POST /ai-analysis` — generate concise LLM analysis (requires Gemini API key).
- `POST /download-report` — generate and return PDF report.
- `GET /uploads/<filename>` — serve stored artifacts (authenticated).
- `POST /api/contact` — save contact messages to DB.
- `GET /health` — simple health check (device info).

## File Map (key files)
- `app.py` — main Flask app and routes
- `inference.py` — model load & prediction
- `config.py` — environment-specific settings and paths
- `requirements.txt` — Python dependencies
- `segformer_flask.pth` — model weights (must be present on deployment)
- `templates/`, `static/` — frontend assets
- `uploads/` — runtime artifacts

## Security & Operational Notes
- Session-based auth with CSRF protection (session token + header/form checks).
- Passwords hashed with Werkzeug.
- File safety: `secure_filename`, `safe_upload_path()` ensure files remain in `UPLOAD_FOLDER`.
- Rate-limiting: in-memory `LOGIN_ATTEMPTS` — not persistent; replace with Redis/DB for production.
- Add `app.config['MAX_CONTENT_LENGTH']` to limit upload sizes.
- Run behind TLS, use a WSGI server (Gunicorn/uWSGI), and separate GPU-enabled workers as needed.

## Deployment Checklist
- Set `SECRET_KEY` in production and `FLASK_ENV=production`.
- Configure `UPLOAD_FOLDER` and `DATABASE` to persistent volumes.
- Provide `GEMINI_API_KEY`/`GOOGLE_API_KEY` if LLM analysis is required.
- Monitor and limit LLM calls to control cost.

---

If you want, I can now:
- Insert a summarized architecture section into the project's `README.md`.
- Or update the `README.md` and commit changes (if you want I can create a patch).

Which would you prefer?