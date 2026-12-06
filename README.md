# EchoWise AI — Cardiac OCR, Extraction & Clinical Decision Support

A FastAPI application that converts uploaded 2D Echocardiogram reports (digital PDFs, scanned documents, or phone photographs) into structured clinical parameters, evaluates them with a deterministic clinical decision-support rule engine (`v4.0`), and generates safety-gated cardiac rehabilitation exercise plans using Groq.

> **Clinical Disclaimer:** EchoWise AI is a Clinical Decision Support System, not an automated diagnostic tool. Every extracted parameter, risk assessment, and rehabilitation recommendation requires physician review and correlation with clinical history.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Running the Application](#running-the-application)
- [API Reference](#api-reference)
- [Testing & Accuracy Evaluation](#testing--accuracy-evaluation)
- [Deployment](#deployment)
- [Security & Data Privacy](#security--data-privacy)
- [Known Limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)

---

## Overview

Echocardiogram reports arrive in inconsistent formats across clinics—digital PDFs, skewed scans, and low-resolution phone photos—with 50+ numeric measurements and qualitative findings spread across tables and narrative impressions. Manual transcription is slow and error-prone, and a single misread number (such as confusing `58%` with `38%`) can distort downstream clinical judgment.

EchoWise AI addresses this with a **"degrade rather than guess"** pipeline:

1. **Direct digital PDF parsing** via `pdfplumber` when a text layer exists (no OCR or external API call).
2. **Local geometric table reconstruction** via `PaddleOCR` bounding polygons clustered into rows and columns (with `Tesseract` and flat-line OCR as fallbacks).
3. **Deterministic dictionary/regex matching** first, followed by a **text-only Groq call** (`openai/gpt-oss-120b` by default) to resolve unmapped label variants and extract narrative findings—never sending the report image to the LLM.
4. **Cross-validation & explicit flagging** so Groq-sourced values are corroborated against the independent OCR read to compute confidence scores (`0–100`), and uncertain or unreadable fields are left blank (`None`) and flagged for clinician review.
5. **Deterministic rule engine (`rules_v4.py`)** enforcing the **"Missing Never Becomes Normal"** invariant: incomplete reports are never scored as a normal heart or cleared for exercise.
6. **Safety-gated rehabilitation plans** via Groq, strictly blocked without an LLM call whenever exercise is contraindicated or safety is indeterminate.

---

## Key Features

### Document Ingestion & Extraction
- **Multi-format uploads:** Supports `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.bmp`, and `.webp` up to `25 MB`.
- **Upload-time document gate:** Rejects non-echocardiogram documents (`failure_reason="wrong_file"`) before running OCR.
- **Geometric table parsing:** Reconstructs multi-column tables from PaddleOCR bounding boxes using adaptive row-overlap and median-line-height column-gap clustering.
- **BSA & indexed hemodynamics:** Resolves Body Surface Area (from the report, DuBois height/weight formula, or manual entry) to compute Devereux LV Mass, LVMI, and BSA-indexed chamber diameters (`lvidd_indexed_value`, `la_diameter_indexed_value`).
- **50+ structured parameters:** Extracts chamber dimensions, segmental/global wall thickness (`IVS`/`PW` basal/mid/apical), valve findings, Doppler velocities/gradients, wall motion abnormalities, pericardial effusion, thrombus, and verbatim impression text.
- **Audit trail:** Stores per-field provenance (`extraction_meta`) and exports a per-report JSON audit log under `cardiac_ocr_system/backend/extractions/`.

### Clinical Decision Support (`rules_v4.py`)
- **Priority-ordered evaluation categories:** Covers Pediatric Review, Thrombus, Ischemia, Heart Failure, Pericardium, Cardiomyopathy, Hypertrophy, Pulmonary Pressure, Diastolic Function, Valves, Outflow Tract, Chambers, Aorta, Hypertensive Heart Disease, Right Heart, Conclusion-Only Findings, Athlete Screening, Exercise Safety, and Risk Score.
- **Independent scoring:** Reports three separate `0–100` scores per finding—**Confidence** (provenance/corroboration), **Prediction** (distance past age-resolved thresholds), and **Severity** (clinical grade)—alongside supporting evidence strings.
- **Age-band & athlete calibration:** Resolves thresholds across pediatric, young, middle, and older age bands, flags pediatric cases (`0–14` years) for specialist review instead of extrapolating adult defaults, and applies athlete reference tables when `is_athlete` is enabled.
- **Qualitative dropdown helpers:** Provides age/sex-resolved normal reference bands (`value_table.py`) on the review UI for doctor-assisted entry of missing parameters.

### Rehabilitation & Clinician Workflow
- **Safety-gated exercise plans:** Generates unified patient-facing (`detailed`), general (`general`), or clinical F.I.T.T. rehabilitation prescriptions via Groq (`temperature=0.2`) with deterministic fallback templates if the API fails.
- **Clinician feedback loop:** Doctors can confirm/reject predicted findings and attach notes; feedback persists across re-predictions and marks changed disease names as `is_stale` rather than deleting clinician notes.
- **Interactive web UI:** Includes landing page, authentication, report dashboard, upload flow, live extraction progress polling, full clinical review screen, and 3D heart visualization (`Three.js` + `GSAP`).

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client
        UI["Browser UI (HTML / CSS / JS + Three.js)"]
    end

    subgraph FastAPI["FastAPI Application (app/main.py)"]
        AuthR["auth_router (/api/auth/*)"]
        ReportsR["reports router (/api/reports/*)"]
        Static["StaticFiles (/static) + Page Routes"]
    end

    subgraph Pipeline["OCR & Extraction Pipeline (app/ocr/pipeline.py)"]
        DocCheck["Document Gate (document_check.py)"]
        Preprocess["PDF Text Layer / Rasterization"]
        OCR["Geometric OCR (PaddleOCR -> Tesseract)"]
        Extract["Dictionary/Regex + Text-Only Groq"]
        BSA["BSA & Indexed Calculations"]
        CrossVal["Cross-Validation & Confidence Scoring"]
    end

    subgraph Decision["Prediction & Rehab (app/predictor/)"]
        Rules["Deterministic Rule Engine v4.0 (rules_v4.py)"]
        Rehab["Safety-Gated Rehab Generator (rehab_generator.py)"]
    end

    subgraph Storage["Local Persistence"]
        DB[("SQLite (cardiac.db)")]
        Audit["Audit JSON (extractions/)"]
        Uploads["Uploaded Files (app/uploads/)"]
    end

    Groq["Groq API (External LLM)"]

    UI -->|"HTTP + JWT Bearer"| AuthR
    UI -->|"HTTP + JWT Bearer"| ReportsR
    UI --> Static

    ReportsR -->|"Background Task"| DocCheck --> Preprocess --> OCR --> Extract --> BSA --> CrossVal
    Extract -.->|"Text-only (redacted)"| Groq
    CrossVal --> DB
    CrossVal --> Audit
    ReportsR --> Uploads

    ReportsR -->|"POST /predict"| Rules --> DB
    ReportsR -->|"POST /care-plans"| Rehab -.->|"Gated by Exercise Safety"| Groq
    Rehab --> DB
```

### Dual Frontend Setup
- **Integrated UI (`cardiac_ocr_system/backend/app/static/`):** Served directly by FastAPI on the same origin (`API.base = ""` in `common.js`). Used for local development and single-container deployment.
- **Standalone Static Frontend (`frontend/`):** A static mirror configured with `frontend/vercel.json` rewrites for Vercel hosting, pointing `API.base` in `frontend/static/js/common.js` to the hosted backend (`https://echowiseai-backend.onrender.com`).

---

## Project Structure

```text
Echowise Ai/
├── README.md                                 # Repository documentation
├── frontend/                                 # Standalone static frontend (Vercel)
│   ├── vercel.json                           # SPA/clean-URL route rewrites
│   ├── pages/                                # home, login, signup, dashboard, upload, processing, report
│   └── static/                               # CSS, JS (common.js, heart3d.js), vendored Three.js & GSAP
└── cardiac_ocr_system/
    ├── CLAUDE.md                             # Developer architecture & pipeline notes
    ├── README.md                             # Subproject documentation
    ├── sample_reports/
    │   └── sample_echo_report.png            # Sample 2D Echo report image
    └── backend/
        ├── Dockerfile                        # python:3.11-slim container build
        ├── requirements.txt                  # Pinned Python dependencies (incl. protobuf==3.20.2)
        ├── run.py                            # Local Uvicorn dev server entrypoint
        ├── current_logic_review.md           # Detailed logic walkthrough
        ├── extractions/                      # Per-report audit JSON outputs (gitignored)
        ├── app/
        │   ├── main.py                       # FastAPI app, CORS, routers, static page routes
        │   ├── config.py                     # Env config, protobuf guard, OCR/LLM thresholds
        │   ├── database.py                   # SQLAlchemy SQLite engine + startup column auto-migration
        │   ├── models.py                     # Doctor, CardiacReport, PredictionConfirmation models
        │   ├── schemas.py                    # Pydantic v2 schemas
        │   ├── auth.py                       # PBKDF2-HMAC-SHA256 hashing + HS256 JWT auth
        │   ├── routers/
        │   │   ├── auth_router.py            # /api/auth/* endpoints
        │   │   └── reports.py                # /api/reports/* endpoints
        │   ├── ocr/
        │   │   ├── pipeline.py               # Background extraction orchestrator
        │   │   ├── preprocessing.py          # Digital PDF text extraction & PDF/image rasterization
        │   │   ├── text_extraction.py        # PaddleOCR / Tesseract geometric row-column clustering
        │   │   ├── extractor.py              # Deterministic regex/dict matcher + semantic integration
        │   │   ├── groq_extractor.py         # Groq text-only label/narrative resolver (vision path dormant)
        │   │   ├── document_ai_extractor.py  # Dormant Google Cloud Document AI module
        │   │   ├── document_check.py         # Cardiac report validation gate
        │   │   ├── cross_validation.py       # OCR/LLM corroboration & confidence scoring
        │   │   ├── parameter_dict.py         # Parameter synonyms & review section layout
        │   │   ├── bsa.py                    # BSA resolution, DuBois formula, LV Mass & indexed fields
        │   │   └── export.py                 # Audit JSON writer
        │   ├── predictor/
        │   │   ├── rules_v4.py               # v4.0 clinical rule engine (evaluate_v4)
        │   │   ├── normalize_v4.py           # Unit/value normalization helpers
        │   │   ├── value_table.py            # Age/sex/athlete reference bands & dropdown tables
        │   │   ├── rehab_generator.py        # Safety-gated unified exercise plan generator
        │   │   ├── groq_client.py            # Legacy combined rehab plan generator
        │   │   ├── rules.py / normalize.py   # Earlier rule engine modules
        │   └── static/                       # FastAPI-served HTML/CSS/JS UI
        ├── tests/                            # Pytest suite + ground_truth.json fixture
        └── tools/
            └── accuracy_report.py            # Extraction benchmark script against ground_truth.json
```

---

## Technology Stack

| Layer | Technology | Role |
|---|---|---|
| **Web Framework** | FastAPI `0.111.0`, Uvicorn `0.30.1`, Pydantic `2.7.4` | REST API, background tasks, OpenAPI docs, static UI serving |
| **Database & ORM** | SQLite, SQLAlchemy `2.0.30` | Relational storage with startup `ALTER TABLE` column migration |
| **Authentication** | PyJWT `2.8.0`, `hashlib` PBKDF2-HMAC-SHA256 | Stateless JWT bearer auth (`12h` expiry) and salted password hashing |
| **OCR & PDF Parsing** | PaddleOCR `2.7.3`, PaddlePaddle `2.6.2`, `pdfplumber`, `PyMuPDF`, `pytesseract`, OpenCV, Pillow | Digital PDF parsing, PDF rasterization, geometric table OCR |
| **LLM Integration** | Groq REST API via `httpx` (`openai/gpt-oss-120b`) | Text-only semantic label/narrative resolution and rehab plan generation |
| **Frontend** | Vanilla HTML/CSS/JS, Three.js, GSAP | Multi-page clinical UI and interactive 3D heart visualization |
| **Testing & Containers** | `pytest`, Docker (`python:3.11-slim`), Vercel | Unit/regression tests, container deployment, static frontend hosting |

---

## Getting Started

### Prerequisites

- **Python 3.11** (recommended; matches `Dockerfile` and pinned dependencies)
- **Groq API Key** (required for narrative/label LLM resolution and rehab plan generation; extraction can run offline with `GROQ_SEMANTIC_ENABLED=0`)
- **Tesseract OCR** *(optional)* — only needed if PaddleOCR is unavailable and you want the fallback OCR path

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sau481/Echowise-AI.git
   cd "Echowise-AI/cardiac_ocr_system/backend"
   ```

2. **Create and activate a Python 3.11 virtual environment:**

   *Windows (PowerShell):*
   ```powershell
   py -3.11 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   *Linux / macOS:*
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   > **Important (`protobuf==3.20.2`):** Do not upgrade `protobuf` independently. `paddlepaddle==2.6.2` requires `protobuf<=3.20.2` on Windows, and `app/config.py` enforces `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` at import time.

4. **Configure environment variables:**
   Create `cardiac_ocr_system/backend/.env`:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   SECRET_KEY=replace-with-a-strong-random-secret
   GROQ_SEMANTIC_ENABLED=1
   ```

5. **Database initialization:**
   No manual migration or seed command is required. On startup, `init_db()` creates `cardiac.db` and automatically adds any missing columns. Create your first doctor account from `/signup` or `POST /api/auth/signup`.

---

## Environment Variables

All settings are loaded in `cardiac_ocr_system/backend/app/config.py` from `cardiac_ocr_system/backend/.env`:

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | `""` | Groq API key for semantic extraction and rehabilitation plan generation |
| `GROQ_SEMANTIC_ENABLED` | `1` | Set to `0` or `false` for fully offline deterministic dictionary/regex extraction |
| `GROQ_SEMANTIC_MODEL` | `openai/gpt-oss-120b` | Text-only model for unmapped labels and narrative findings |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model used for rehabilitation exercise plan generation |
| `GROQ_VISION_MODEL` | `qwen/qwen3.6-27b` | Dormant multimodal model setting (unused in the live pipeline) |
| `SECRET_KEY` | *(insecure dev fallback)* | JWT HS256 signing key (**must be overridden in production**) |
| `DATABASE_URL` | `sqlite:///.../backend/cardiac.db` | SQLAlchemy database connection URL |
| `UPLOAD_DIR` | `backend/app/uploads` | Storage path for uploaded report files |
| `EXTRACTION_JSON_DIR` | `backend/extractions` | Directory for per-report audit JSON exports |
| `TESSERACT_CMD` | `""` | Path to Tesseract executable (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`) |
| `OCR_CONFIDENCE_THRESHOLD` | `70` | Confidence (`0–100`) below which fields are flagged for manual review |
| `OCR_CONFIDENCE_FLAG_THRESHOLD` | `80` | Confidence band below which geometry-extracted values are flagged |
| `OCR_CONFIDENCE_REJECT_THRESHOLD` | `35` | Confidence cutoff below which unreadable OCR lines are discarded |
| `LABEL_MATCH_THRESHOLD` | `82` | Fuzzy label-matching threshold (`0–100`) |

---

## Running the Application

From `cardiac_ocr_system/backend/`:

```bash
python run.py
```

This starts Uvicorn (`app.main:app`) with auto-reload watching `app/` at:

- **Web UI:** `http://127.0.0.1:8000/`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/api/health`

### Web Routes

| Route | Page | Description |
|---|---|---|
| `/` | Home | Landing overview and navigation |
| `/login`, `/signup` | Auth | Doctor sign-in and account registration |
| `/dashboard` | Dashboard | Doctor's uploaded and processed patient reports |
| `/upload` | Upload | Submit patient metadata (`name`, `age`, `gender`, `is_athlete`) and echo file |
| `/processing/{uid}` | Processing | Live progress polling while OCR and extraction run |
| `/report/{uid}` | Report Review | Inspect/edit extracted fields, enter BSA/height/weight, run prediction, confirm findings, and generate exercise plans |

A sample echo report image is available at `cardiac_ocr_system/sample_reports/sample_echo_report.png`.

---

## API Reference

Protected routes require `Authorization: Bearer <token>` from `/api/auth/login` or `/api/auth/signup`. Report access is strictly scoped to the uploading doctor (`403 Forbidden` otherwise).

### Authentication (`/api/auth`)

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/api/auth/signup` | No | Register a doctor account and receive a JWT |
| `POST` | `/api/auth/login` | No | OAuth2 password form login (`username` = email, `password`) |
| `GET` | `/api/auth/me` | Yes | Retrieve current authenticated doctor profile |

### Reports, Prediction & Rehab (`/api/reports`)

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/reports/meta/sections` | No | Review UI section definitions and qualitative value tables |
| `POST` | `/api/reports/upload` | Yes | Upload PDF/image + patient metadata; starts background extraction |
| `GET` | `/api/reports/{report_uid}/progress` | Yes | Poll extraction progress (`0–100`) and failure reason |
| `GET` | `/api/reports` | Yes | List all reports owned by the authenticated doctor |
| `GET` | `/api/reports/{report_uid}` | Yes | Fetch full extracted parameters, metadata, predictions, and care plans |
| `PUT` | `/api/reports/{report_uid}` | Yes | Update/confirm parameters, BSA, athlete flag, and notes |
| `POST` | `/api/reports/{report_uid}/predict` | Yes | Run `evaluate_v4` rule engine and store predictions |
| `POST` | `/api/reports/{report_uid}/care-plans` | Yes | Generate safety-gated unified exercise plan (`mode`: `detailed`, `general`, or F.I.T.T.) |
| `GET` | `/api/reports/{report_uid}/care-plans/progress` | Yes | Poll live progress of care-plan generation |
| `POST` | `/api/reports/{report_uid}/recommend` | Yes | Legacy combined rehabilitation endpoint (`mode`: `general`, `detailed`, or F.I.T.T.) |
| `GET` | `/api/reports/{report_uid}/confirmations` | Yes | List clinician disease confirmations and notes |
| `POST` | `/api/reports/{report_uid}/confirmations` | Yes | Upsert clinician confirmation (`confirmed`, `clinician_notes`) per disease |
| `GET` | `/api/health` | No | Service health check |

---

## Testing & Accuracy Evaluation

### Unit & Integration Tests

Run the `pytest` suite from `cardiac_ocr_system/backend/`:

```bash
python -m pytest
```

Run a specific test module:

```bash
python -m pytest tests/test_rules_v4.py
```

Test coverage in `cardiac_ocr_system/backend/tests/` includes:
- Rule engine invariants and scoring (`test_rules_v4.py`, `test_fallback_scores.py`, `test_value_table_and_scores.py`)
- Extraction, Doppler tables, unit conversions, and BSA calculations (`test_extraction_pipeline.py`, `test_doppler_table_and_diastolic.py`, `test_wall_thickness_units.py`, `test_bsa_and_indexed_fields.py`)
- Document gate and conclusion parsing (`test_document_check.py`, `test_conclusion_pattern_general.py`, `test_hanumanth_narute.py`)
- Cross-validation, rehab generation, and clinician feedback with mocked HTTP (`test_groq_and_cross_validation.py`, `test_rehab_generator.py`, `test_prediction_feedback.py`)
- Ground-truth accuracy regression checks (`test_accuracy_regressions.py`)

### Extraction Accuracy Harness

Score the live extraction pipeline against `tests/fixtures/ground_truth.json`:

```bash
python tools/accuracy_report.py                 # Full OCR + Groq run
python tools/accuracy_report.py --no-llm        # Deterministic/offline only
python tools/accuracy_report.py --no-cache      # Force fresh OCR (ignore .ocr_cache)
python tools/accuracy_report.py --save baseline.json
python tools/accuracy_report.py --diff baseline.json
```

---

## Deployment

### Docker (Backend + Integrated UI)

`cardiac_ocr_system/backend/Dockerfile` expects the **repository root** as the Docker build context:

```bash
docker build -t echowise-ai -f cardiac_ocr_system/backend/Dockerfile .
docker run -p 8000:8000 --env-file cardiac_ocr_system/backend/.env echowise-ai
```

The container installs `tesseract-ocr` and native OpenCV/Paddle libraries on `python:3.11-slim` and starts `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`.

### Vercel (Standalone Static Frontend)

Deploy the `frontend/` directory to Vercel. Route rewrites are configured in `frontend/vercel.json`, and `frontend/static/js/common.js` targets the hosted FastAPI API (`API.base`). Update `API.base` if deploying your own backend URL.

---

## Security & Data Privacy

- **Patient data handling:** Uploaded files (`app/uploads/`), SQLite database (`cardiac.db`), and audit exports (`extractions/`) are gitignored and stored locally. Only redacted/extracted text and parameters are sent to Groq—never the original uploaded report image or PDF.
- **Passwords & tokens:** Uses `PBKDF2-HMAC-SHA256` (260,000 iterations, 16-byte random salt) and HS256 JWTs.
- **Production hardening checklist:**
  - Set a strong random `SECRET_KEY` in the environment.
  - Restrict `allow_origins` in `app/main.py` CORS middleware (currently `["*"]` for development).
  - Replace SQLite with a managed database (e.g., PostgreSQL) if scaling beyond a single instance.

---

## Known Limitations

- **Single-instance persistence:** Default SQLite storage (`cardiac.db`) is not designed for multi-replica horizontal scaling.
- **Pediatric reference tables:** Patients aged `0–14` are flagged for specialist pediatric review rather than auto-populated with adult numeric defaults, since pediatric norms depend on BSA z-scores.
- **Extracted but unruled parameters:** Some captured parameters (such as MVA stenosis grading, LVOT VTI-derived stroke volume/cardiac index, E/e' diastolic grading, wall-thickening fraction, and annulus dilation rules) are stored for review and future rule expansion rather than currently acted on by `rules_v4.py`.
- **Dormant integrations:** `GROQ_VISION_MODEL` and `app/ocr/document_ai_extractor.py` (Google Cloud Document AI) are kept in the codebase for reference but are unused in the live pipeline (`google-cloud-documentai` requires `protobuf>=4.25`, which conflicts with PaddlePaddle's `protobuf==3.20.2` pin).

---

## Troubleshooting

- **`"Descriptors cannot be created directly"` on import:** `protobuf` was upgraded past `3.20.2` or `google.protobuf` was imported before `app/config.py`. Reinstall pinned requirements (`pip install -r requirements.txt`) and keep `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`.
- **Fallback to Tesseract or empty OCR:** Check `GET /api/reports/{uid}/progress` for `progress_stage` and `failure_reason`. On Windows, set `TESSERACT_CMD` in `.env` if Tesseract is not on `PATH`.
- **`"This file does not look like a 2D Echo / cardiac report"`:** The document gate (`document_check.py`) found no cardiac/echocardiogram terminology in the extracted text. Ensure the upload is a valid echo report.
- **401 Unauthorized in browser:** JWT tokens expire after 12 hours; the frontend clears local storage and redirects to `/login`.
