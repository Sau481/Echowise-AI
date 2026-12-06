# EchoWise AI — Cardiac OCR, Information Extraction & Predictive Analytics System

A FastAPI system that turns uploaded 2D Echocardiogram reports (PDF, scanned image, or phone photo) into structured clinical parameters, runs a deterministic disease-prediction rule engine over them, and generates AI-assisted exercise/rehabilitation plans.

## 📌 Overview

EchoWise AI ("Sushrut MVP", built by research interns at ADT Baramati) is a clinical decision-support tool for cardiologists. A doctor uploads a 2D Echo report in whatever form it exists — a digitally generated PDF, a scanned document, or a phone photograph of a printed report — and the system extracts every clinical parameter it can read (ejection fraction, chamber diameters, valve findings, Doppler velocities/gradients, wall motion, and more), reconstructs the report's table structure from OCR geometry, cross-validates extracted values across two independent readers, and stores the result as one auditable row per report. From there, a deterministic rule engine evaluates the parameters against clinical thresholds to flag possible cardiac disease and screen exercise safety, and an LLM (Groq) turns the result into a patient-facing rehabilitation plan.

There is no separate frontend build: the UI is plain HTML/CSS/JS served directly by FastAPI.

## 🎯 Problem Statement

Echocardiogram reports arrive in inconsistent formats — some are clean digital PDFs, many are scanned documents or phone photos of printed reports with variable image quality, skew, and table layouts. Manually transcribing 40-50+ parameters per report into a structured record is slow and error-prone, and a transcription mistake (e.g. reading "58%" as "38%") can silently feed a wrong number into any downstream clinical judgment. There is also no standardized, repeatable way to screen every extracted parameter against age/sex-adjusted clinical thresholds to flag disease risk and exercise safety consistently across patients.

## 💡 Solution

EchoWise AI automates extraction with a layered, "degrade rather than guess" pipeline:

- Digital PDFs are read directly via their text layer (exact, no OCR needed).
- Scans/photos go through PaddleOCR, whose bounding-box geometry is clustered locally into rows/columns to reconstruct the original table structure — rather than trusting a model to infer structure.
- A deterministic dictionary/regex matcher resolves known parameter labels first; a text-only LLM call (Groq) resolves label variants and narrative findings, but never sees the image.
- Groq-sourced values are cross-validated against the independent PaddleOCR read to derive real confidence scores, since Groq itself returns none.
- Every field that cannot be read confidently is left blank and flagged for doctor review rather than guessed — the system is explicitly designed so missing data is never presented as normal.
- A 19-category deterministic rule engine (`evaluate_v4`) evaluates the stored parameters for disease risk and exercise safety, and Groq generates a disease-specific rehabilitation plan gated by that safety verdict.

## ✨ Key Features

**Extraction**
- Multi-format ingestion: digital PDF, scanned PDF, JPEG/PNG/TIFF/BMP/WebP phone photos (25 MB limit).
- Upload-time document gate that rejects non-echo documents (`wrong_file`) before OCR is attempted.
- Geometric table reconstruction from PaddleOCR bounding polygons, with Tesseract and flat-line OCR as successive fallbacks.
- Dictionary/regex-based deterministic field matching plus a text-only LLM pass for label variants and narrative (Conclusion/Impression/Findings) parsing.
- Cross-validation between the LLM-resolved values and the independent OCR read to produce real, non-fabricated confidence scores.
- BSA resolution (from report, DuBois formula from height/weight, or manual entry) driving Devereux LV Mass, LVMI, and indexed chamber diameters.
- Per-report audit JSON export (`backend/extractions/<report_uid>.json`) capturing every field's value, confidence, source, and flag reason.
- Live progress reporting polled by the frontend during background processing.

**Clinical Decision Support**
- Deterministic rule engine (`rules_v4.py`) covering categories such as Pediatric Review, Thrombus, Ischemia, Heart Failure, Pericardium, Cardiomyopathy, Hypertrophy, Pulmonary Pressure, Diastolic Function, Valves, Outflow Tract, Chambers, Aorta, Hypertensive Heart Disease, Right Heart, Conclusion-Only Findings, Athlete Screening, Exercise Safety, and a composite Risk Score.
- "Missing Never Becomes Normal" invariant — an incomplete report can never be scored as a normal heart or cleared for exercise.
- Three independent 0-100 scores per predicted finding: Confidence, Prediction, and Severity.
- Nine compulsory parameter groups whose coverage is reported alongside every prediction.
- Age-band-aware evaluation (Children / Youth / Adults / Elderly) with a dedicated pediatric-review flag, since pediatric norms are not linearly extrapolated from adult tables.
- Athlete-specific calibration ("Outdoor Sports Person" flag) affecting which reference bands parameters are resolved against.
- Blank-parameter dropdowns that resolve a doctor-selected qualitative band (e.g. "Mild") into the age/sex-specific numeric value the engine expects, instead of asking for a number the doctor may not have.

**Rehabilitation / Care Plans**
- Unified, disease-aware F.I.T.T. exercise prescription generated via Groq, hard-gated by the Exercise Safety verdict (no LLM call at all when exercise is contraindicated or the safety screen is indeterminate).
- Deterministic fallback plan generation if the LLM call fails.
- General population guidance when no disease is detected, and borderline-parameter guidance when a value sits just outside the ideal range without triggering a disease.

**Clinician Workflow**
- JWT-based doctor accounts; each report is owned by the uploading doctor.
- Review page for confirming/editing flagged or missing parameters, with a provenance trail per field.
- Per-disease clinician feedback (confirm/reject + free-text notes) that survives a re-prediction, marked stale rather than deleted if a disease name changes on re-run.
- Dashboard of previously processed reports.

## 🏗️ System Architecture

The backend is a single FastAPI application. There is no separate frontend service in the served application — `backend/app/static/` is mounted and returned by page routes in `app/main.py`. A duplicate static frontend also exists under `frontend/` with its own `vercel.json`, for standalone static hosting (its JS calls the API on the same origin it is served from).

```mermaid
flowchart TB
    subgraph Client
        UI["Browser UI\n(static HTML/CSS/JS)"]
    end

    subgraph FastAPI["FastAPI app (app/main.py)"]
        AuthR["auth_router\n/api/auth/*"]
        ReportsR["reports router\n/api/reports/*"]
        Static["StaticFiles /static\n+ page routes"]
    end

    subgraph Pipeline["OCR -> Extraction Pipeline (app/ocr/pipeline.py)"]
        DocCheck["Document check\n(is this an echo report?)"]
        Preprocess["Preprocessing\n(digital PDF vs image)"]
        OCR["Geometric OCR\nPaddleOCR -> Tesseract -> flat-line"]
        Extract["Field extraction\ndictionary/regex + Groq (text-only)"]
        BSA["BSA & indexed fields"]
        CrossVal["Cross-validation\n(confidence scoring)"]
    end

    subgraph Predict["Prediction & Care Plans"]
        Rules["Rule engine v4.0\n(rules_v4.py, normalize_v4.py)"]
        Rehab["Groq rehab generator\n(rehab_generator.py, groq_client.py)"]
    end

    subgraph Data["Persistence"]
        DB[(SQLite\ncardiac.db)]
        JSON["Per-report audit JSON\n(backend/extractions/)"]
        Uploads["Uploaded files\n(backend/app/uploads/)"]
    end

    Groq["Groq API\n(external LLM)"]

    UI -->|HTTP + JWT bearer| AuthR
    UI -->|HTTP + JWT bearer| ReportsR
    UI --> Static

    ReportsR -->|background task| DocCheck --> Preprocess --> OCR --> Extract --> BSA --> CrossVal
    Extract -.text-only.-> Groq
    CrossVal --> DB
    CrossVal --> JSON
    ReportsR --> Uploads

    ReportsR -->|POST /predict| Rules --> DB
    ReportsR -->|POST /care-plans| Rehab -.-> Groq
    Rehab --> DB
```

### Request flow

`app/main.py` wires two routers — `auth_router` (`/api/auth/...`) and `reports` (`/api/reports/...`) — plus page routes that return static HTML. Authentication is JWT bearer tokens (`app/auth.py`); passwords are hashed with PBKDF2-HMAC-SHA256 via the Python standard library (no bcrypt/passlib dependency). `app/database.py` uses SQLite via SQLAlchemy with a dependency-free "migration" step that `ALTER TABLE`s in any model column missing from an existing `cardiac.db` at startup — there is no Alembic.

### The OCR → prediction pipeline (`app/ocr/pipeline.py:process_report`)

An upload triggers a background task that walks these stages, writing progress onto the report row so the frontend can poll `GET /api/reports/{uid}/progress`:

1. **Ingestion & document check** — rejects non-PDF/image uploads and flags non-echo documents as `failure_reason="wrong_file"` before OCR is attempted.
2. **Preprocessing** — digital PDFs are read directly via `pdfplumber` (no OCR, no API call); everything else is rasterized/loaded as images.
3. **Geometric OCR** — PaddleOCR is the primary reader, returning bounding-box geometry clustered locally into rows/columns to reconstruct table structure. Falls back to Tesseract, then flat-line OCR, if PaddleOCR is unavailable. No cloud Vision/Document AI is used in the live path.
4. **Semantic field parsing** — a deterministic dictionary/regex matcher runs first; a text-only Groq call resolves unmapped label variants and reads narrative findings out of prose sections.
5. **Indexed hemodynamics** — BSA (from report, DuBois formula, or manual entry) drives Devereux LV Mass, LVMI, and indexed chamber diameters; cleared and flagged for manual entry when BSA is missing.
6. **Cross-validation** — corroborates Groq-sourced values against the independent PaddleOCR read; this is the source of real confidence scores (Groq itself returns none).
7. **Persistence** — the full result is stored on the `CardiacReport` row and mirrored as an audit JSON in `backend/extractions/<report_uid>.json`.

Every stage is designed to degrade, not crash or invent data: a field that can't be read confidently is stored as `None`/empty and added to `flagged_params`.

### Prediction rule engine (`app/predictor/rules_v4.py`, `normalize_v4.py`)

`evaluate_v4()` is a deterministic clinical decision-support engine, triggered via `POST /api/reports/{uid}/predict`. Its core invariant is **"Missing Never Becomes Normal"**: an empty/partial report must never produce a "Normal Heart" or "Exercise Cleared" verdict — unfilled parameters are unassessed, not passing. Each predicted disease carries three independent 0-100 scores that do not sum to 100: Confidence (evidence provenance/corroboration), Prediction (how far past the age-resolved normal limit), and Severity (clinical grade).

### Care plan generation (`app/predictor/groq_client.py`, `rehab_generator.py`)

`POST /api/reports/{uid}/care-plans` generates an exercise/rehab plan via Groq, gated strictly by the rule engine's `exercise_safety` verdict: contraindicated or indeterminate safety means no LLM call at all, and a fixed message is returned instead.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| FastAPI 0.111 | Backend web framework and REST API |
| Uvicorn | ASGI server (dev: auto-reload watching `app/`) |
| SQLAlchemy 2.0 | ORM over SQLite |
| SQLite | Application database (`cardiac.db`) |
| PyJWT | JWT bearer token issuance/verification |
| Python `hashlib` (PBKDF2-HMAC-SHA256) | Password hashing (no bcrypt/passlib) |
| Pydantic 2 | Request/response schema validation |
| python-dotenv | Loads secrets from `backend/.env` |
| PaddleOCR + PaddlePaddle 2.6.2 | Primary OCR engine with bounding-box geometry for table reconstruction |
| Tesseract (pytesseract) | Fallback OCR engine when PaddleOCR is unavailable |
| pdfplumber | Direct text-layer extraction from digital PDFs |
| PyMuPDF | PDF rasterization for scanned/photographed PDFs |
| OpenCV (headless), Pillow, NumPy | Image preprocessing (deskew, binarization, resizing) |
| protobuf 3.20.2 (pinned) | Required compatibility pin for PaddlePaddle on Windows |
| Groq API (`openai/gpt-oss-120b`) | Text-only semantic label/narrative resolution during extraction, and LLM-generated rehabilitation plans |
| httpx | HTTP client for Groq API calls |
| spaCy | Installed for future free-text clinical NLP (not wired into the live pipeline) |
| Plain HTML/CSS/JS | Frontend, served by FastAPI `StaticFiles` |
| Three.js + GSAP (vendored) | 3D heart visualization on the frontend |
| pytest | Test framework |
| Docker (`python:3.11-slim`) | Backend containerization |
| Vercel (`vercel.json`) | Static hosting configuration for the standalone `frontend/` copy |

## 📂 Project Structure

```
cardiac_ocr_system/
├── CLAUDE.md                     # Architecture notes for AI-assisted development
├── sample_reports/
│   └── sample_echo_report.png    # Example input report
└── backend/
    ├── run.py                    # Dev server entrypoint (uvicorn, reload)
    ├── Dockerfile                # Container build for the API
    ├── requirements.txt          # Pinned Python dependencies
    ├── .env                      # Local secrets (gitignored)
    ├── cardiac.db                # SQLite database (gitignored)
    ├── app/
    │   ├── main.py                # FastAPI app, routers, static/page routes
    │   ├── config.py              # Central config: env vars, OCR/threshold tuning
    │   ├── database.py            # SQLAlchemy engine/session + column auto-migration
    │   ├── models.py              # Doctor, CardiacReport, PredictionConfirmation ORM models
    │   ├── schemas.py              # Pydantic request/response schemas
    │   ├── auth.py                 # PBKDF2 password hashing + JWT auth dependency
    │   ├── routers/
    │   │   ├── auth_router.py      # /api/auth/* (signup, login, me)
    │   │   └── reports.py          # /api/reports/* (upload, review, predict, care-plans)
    │   ├── ocr/
    │   │   ├── pipeline.py             # End-to-end orchestration (process_report)
    │   │   ├── preprocessing.py        # Digital-PDF detection, rasterization, image prep
    │   │   ├── text_extraction.py      # PaddleOCR/Tesseract geometry + table clustering
    │   │   ├── extractor.py            # Field extraction (dictionary + Groq text-only)
    │   │   ├── groq_extractor.py       # Groq REST calls (vision path dormant, text path live)
    │   │   ├── document_ai_extractor.py# Dormant Google Document AI integration
    │   │   ├── document_check.py       # "Is this actually an echo report?" gate
    │   │   ├── cross_validation.py     # Confidence scoring via OCR/LLM corroboration
    │   │   ├── parameter_dict.py       # Field label dictionary + review page section layout
    │   │   ├── bsa.py                  # BSA resolution, DuBois formula, indexed fields
    │   │   └── export.py               # Per-report audit JSON writer
    │   ├── predictor/
    │   │   ├── rules_v4.py             # v4.0 disease/exercise-safety rule engine
    │   │   ├── normalize_v4.py         # Value parsing/normalization helpers for the engine
    │   │   ├── value_table.py          # Age/sex-resolved normal-value dropdown tables
    │   │   ├── groq_client.py          # Legacy combined rehab plan generator
    │   │   └── rehab_generator.py      # Unified F.I.T.T. exercise plan generator
    │   ├── static/
    │   │   ├── pages/                  # home, login, signup, dashboard, upload, processing, report
    │   │   ├── css/style.css
    │   │   └── js/                     # common.js, heart3d.js, vendored three.js/gsap
    │   └── uploads/                    # Uploaded report files (gitignored)
    ├── extractions/                    # Per-report audit JSON (gitignored)
    ├── tests/                          # pytest suite (see Testing)
    └── tools/
        └── accuracy_report.py          # Extraction accuracy harness against ground_truth.json

frontend/                          # Standalone static mirror of backend/app/static, for Vercel
├── vercel.json
├── pages/
└── static/
```

## 🔄 System Workflow

```mermaid
flowchart LR
    A[Doctor uploads report\nPDF / image] --> B{Digital PDF\nwith text layer?}
    B -->|Yes| C[pdfplumber text extraction]
    B -->|No| D[Rasterize / load image]
    D --> E[PaddleOCR geometric read]
    E -->|unavailable| F[Tesseract geometric read]
    F -->|unavailable| G[Flat-line OCR]
    C --> H[Field extraction:\ndictionary + Groq text-only]
    E --> H
    F --> H
    G --> H
    H --> I{Any parameter matched?}
    I -->|No| J{Looks like an\necho report?}
    J -->|No| K[Fail: wrong_file]
    J -->|Yes| L[Fail: no_parameters]
    I -->|Yes| M[BSA resolution +\nindexed fields]
    M --> N[Cross-validation\nconfidence scoring]
    N --> O[Store CardiacReport row\n+ audit JSON]
    O --> P[Doctor reviews /\nedits flagged fields]
    P --> Q[POST /predict\nrule engine v4.0]
    Q --> R{Exercise Safety\nverdict}
    R -->|Contraindicated /\nIndeterminate| S[No LLM call\nfixed message shown]
    R -->|Cleared / Restricted| T[POST /care-plans\nGroq rehab generation]
    T --> U[Disease-specific\nF.I.T.T. exercise plan]
```

## 🤖 AI / ML Components

| Component | Purpose | Input | Output |
|---|---|---|---|
| PaddleOCR (`app/ocr/text_extraction.py`) | Primary geometric OCR reader | Raw page image (raster) | Text lines with bounding polygons and per-line confidence (0-1, normalized to 0-100) |
| Tesseract (`pytesseract`) | Fallback OCR reader (geometric, then flat-line) | Preprocessed/binarized image | Text lines, with or without bounding geometry |
| Groq semantic model (`GROQ_SEMANTIC_MODEL`, default `openai/gpt-oss-120b`) | Text-only label-variant resolution and narrative finding extraction from Conclusion/Impression/Findings/Valves/Summary prose | OCR'd text only (never the image) | Structured field values for labels the dictionary matcher could not map, plus qualitative findings |
| Groq care-plan generator (`groq_client.py`, `GROQ_MODEL`) | Legacy single combined rehabilitation plan | Extracted parameters, predicted disease(s), risk level | Markdown rehabilitation plan text |
| Groq unified rehab generator (`rehab_generator.py`, temperature 0.2) | Disease-specific, safety-tier-gated F.I.T.T. exercise prescription | Patient context (age, gender, athlete flag, key parameters), predicted conditions, exercise-safety verdict | Single unified Markdown exercise prescription, with a deterministic fallback if the LLM call fails |
| Rule engine v4.0 (`rules_v4.py`) — deterministic, not ML | Cardiac disease and exercise-safety scoring | Extracted/reviewed parameters, patient age/sex, athlete flag, conclusion text | Disease predictions with Confidence/Prediction/Severity scores, exercise safety verdict, athlete screening, risk level |

**Notable design choices:**
- Groq is used strictly **text-only** in the live pipeline — a vision-capable Groq model (`GROQ_VISION_MODEL`, `qwen/qwen3.6-27b`) exists in `groq_extractor.py` and `config.py` but is dormant; nothing in the live pipeline calls it.
- Groq returns no per-field confidence score, so confidence for Groq-sourced values is derived entirely from whether the independent PaddleOCR read corroborates the value (`cross_validation.py`) — never fabricated.
- Google Cloud Document AI (`document_ai_extractor.py`) exists in the codebase but is intentionally not installed/used, because its required `protobuf>=4.25` cannot coexist with PaddlePaddle's `protobuf<=3.20.2` requirement.
- The rule engine (`rules_v4.py`) is deterministic clinical logic, not a trained model — it is a rule-based Clinical Decision Support System, explicitly not an automated diagnosis.

## 🔌 API Documentation

All `/api/reports/*` and `/api/auth/me` endpoints require a JWT bearer token (`Authorization: Bearer <token>`), obtained from `/api/auth/login` or `/api/auth/signup`.

### Auth (`/api/auth`)

| Method | Endpoint | Purpose | Body | Auth |
|---|---|---|---|---|
| POST | `/api/auth/signup` | Create a doctor account | `full_name`, `email`, `password`, `specialization?` | No |
| POST | `/api/auth/login` | Obtain a JWT (OAuth2 password form: `username`=email, `password`) | form-encoded | No |
| GET | `/api/auth/me` | Get the current authenticated doctor | — | Yes |

### Reports (`/api/reports`)

| Method | Endpoint | Purpose | Parameters / Body | Auth |
|---|---|---|---|---|
| GET | `/api/reports/meta/sections` | Review page section/field layout + dropdown value tables | — | No |
| POST | `/api/reports/upload` | Upload a report, start background OCR/extraction | multipart: `file`, `patient_name`, `patient_age?`, `patient_gender?`, `is_athlete?` | Yes |
| GET | `/api/reports/{report_uid}/progress` | Poll extraction progress | — | Yes (owner) |
| GET | `/api/reports/{report_uid}` | Get full report (parameters, confidence, flags, predictions, plans) | — | Yes (owner) |
| PUT | `/api/reports/{report_uid}` | Update/confirm parameters, BSA, athlete flag, extra findings | `parameters`, `confirmed_fields?`, `extra_findings?`, `is_athlete?`, `parameter_sources?` | Yes (owner) |
| GET | `/api/reports` | List all reports for the current doctor | — | Yes |
| POST | `/api/reports/{report_uid}/predict` | Run the v4.0 rule engine and persist the result | — | Yes (owner) |
| POST | `/api/reports/{report_uid}/recommend` | Legacy: one combined general rehab plan | query: `mode` (`general` \| `detailed` \| other=F.I.T.T.) | Yes (owner) |
| GET | `/api/reports/{report_uid}/confirmations` | List clinician feedback on predicted diseases | — | Yes (owner) |
| POST | `/api/reports/{report_uid}/confirmations` | Upsert clinician confirm/notes for one disease | `disease_name`, `confirmed?`, `clinician_notes?` | Yes (owner) |
| GET | `/api/reports/{report_uid}/care-plans/progress` | Poll in-flight care-plan generation progress | — | Yes (owner) |
| POST | `/api/reports/{report_uid}/care-plans` | Generate the unified disease-specific exercise plan | query: `mode` (`detailed` \| `general` \| other=F.I.T.T.) | Yes (owner) |
| GET | `/api/health` | Liveness check | — | No |

Report ownership is enforced: a doctor can only read/modify reports they uploaded (`403` otherwise).

## 🗄️ Database

- **Technology:** SQLite (`backend/cardiac.db`), accessed via SQLAlchemy 2.0. No Alembic — a startup routine (`_migrate_missing_columns` in `app/database.py`) `ALTER TABLE`s in any model column missing from an existing database file, without touching existing data.
- **Tables:**
  - `doctors` — `id`, `full_name`, `email` (unique), `hashed_password`, `specialization`, `created_at`. One-to-many with `cardiac_reports`.
  - `cardiac_reports` — one row per uploaded report. Includes `report_uid` (UUID), `doctor_id` (FK), patient metadata (`patient_name`, `patient_age`, `patient_gender`, `is_athlete`), pipeline status fields (`status`, `progress`, `progress_stage`, `failure_reason`), 50+ clinical parameter columns (all stored as `Text`, since a report field can hold either a numeric measurement or a qualitative finding), audit/JSON columns (`confidence_scores`, `flagged_params`, `doctor_confirmed`, `extraction_meta`, `raw_ocr_text`, `impression_text`), and prediction/rehab result columns (`predicted_diseases`, `risk_level`, `rehab_plan`, `care_plans`, `care_plans_run`).
  - `prediction_confirmations` — one clinician verdict per (`report_id`, `disease_name`) pair, with `confirmed`, `clinician_notes`, and `is_stale` (set when a re-prediction no longer produces that disease name, without deleting the doctor's note).
- **Reads/writes:** all through SQLAlchemy ORM sessions (`app/database.py:get_db`, `SessionLocal`). The background extraction task opens its own session since the request session is closed by the time it runs.

## 📊 Data Sources

- **User-uploaded echo reports** — the only real input data source: PDFs or images uploaded by doctors through `/api/reports/upload`, stored in `backend/app/uploads/` (gitignored, contains real patient data).
- **`tests/fixtures/ground_truth.json`** — a labelled corpus of real report extractions used by both `pytest` accuracy tests and `tools/accuracy_report.py` to score extraction correctness (`correct` / `WRONG` / `FALSE POSITIVE` / `missed` per parameter).
- **`sample_reports/sample_echo_report.png`** — an example input report image included in the repository.
- **`app/predictor/value_table.py`** — a transcribed age/sex-resolved clinical reference table (source document: `Cardiac_Master_Rule_Engine_v6_Full_Lifespan.md`, not included in this repo) used to resolve doctor-selected qualitative bands into numeric values for parameters the OCR could not read.
- **Groq API** — an external LLM provider called for text-only label/narrative resolution during extraction and for rehabilitation plan generation. No patient-identifying file or image is ever sent to Groq; only extracted text/parameters are sent.

## ⚙️ Installation & Setup

### 1. Prerequisites

- Python 3.11 (the checked-in `venv/` targets this version)
- Windows paths are used in the documented commands (`venv/Scripts/python.exe`); on Linux/macOS use `venv/bin/python`.
- Tesseract OCR binary installed separately if you want the fallback OCR path to work (`TESSERACT_CMD` in `.env`, e.g. `C:\Program Files\Tesseract-OCR\tesseract.exe`).
- A Groq API key (for narrative/label resolution and rehab plan generation). Extraction can run fully offline/deterministic without it (`GROQ_SEMANTIC_ENABLED=0`), but rehab/care-plan generation requires it.

### 2. Get the code

Copy or clone the `cardiac_ocr_system/` directory to your machine.

### 3. Install dependencies

From `backend/`:

```bash
./venv/Scripts/python.exe -m pip install -r requirements.txt
```

`protobuf==3.20.2` is pinned hard for PaddlePaddle compatibility on Windows — do not let pip resolve it upward.

### 4. Environment setup

Create `backend/.env` (gitignored) with at least:

```env
GROQ_API_KEY=your-groq-api-key
```

See [Environment Variables](#-environment-variables) below for the full list of supported variables and defaults.

### 5. Database setup

No manual step required — `init_db()` runs on FastAPI startup, creating `cardiac.db` and all tables (and adding any missing columns to an existing database) automatically.

### 6. Required external services

- **Groq** — required for narrative/label resolution (unless `GROQ_SEMANTIC_ENABLED=0`) and for rehab/care-plan generation.
- **Tesseract OCR** — optional, only used as a fallback if PaddleOCR is unavailable.
- Google Cloud Document AI is referenced in configuration but is **not** installed/used by the live pipeline (see AI/ML Components).

### 7. No seed/initialization commands

There are no database seed scripts; the first doctor account is created via `/api/auth/signup` (or the Sign Up page).

## 🔐 Environment Variables

All variables are read by `app/config.py` with local defaults; only `GROQ_API_KEY` needs to be set for typical use.

| Variable | Purpose | Required |
|---|---|---|
| `GROQ_API_KEY` | Groq API authentication for semantic extraction and rehab plan generation | Yes (for LLM features) |
| `GROQ_SEMANTIC_MODEL` | Text-only model used for label/narrative resolution | No (default `openai/gpt-oss-120b`) |
| `GROQ_SEMANTIC_ENABLED` | Set `0`/`false` to run extraction fully offline/deterministic | No (default enabled) |
| `GROQ_MODEL` | Model used for rehab/care-plan generation | No (default `openai/gpt-oss-120b`) |
| `GROQ_VISION_MODEL` | Vision-capable model (dormant, unused by live pipeline) | No |
| `DATABASE_URL` | SQLAlchemy database URL | No (default local SQLite file) |
| `SECRET_KEY` | JWT signing secret | Recommended in production (has an insecure default) |
| `UPLOAD_DIR` | Directory for uploaded report files | No (default `backend/app/uploads`) |
| `EXTRACTION_JSON_DIR` | Directory for per-report audit JSON | No (default `backend/extractions`) |
| `TESSERACT_CMD` | Path to the Tesseract binary | No (only needed for the fallback OCR path) |
| `OCR_CONFIDENCE_THRESHOLD` | Confidence below which a value is flagged for manual confirmation | No (default `70`) |
| `OCR_CONFIDENCE_FLAG_THRESHOLD` / `OCR_CONFIDENCE_REJECT_THRESHOLD` | Confidence bands for flagging vs. rejecting an OCR read | No |
| `LABEL_MATCH_THRESHOLD` | Fuzzy label-matching cutoff (0-100) | No (default `82`) |
| `GCP_PROJECT_ID`, `GCP_LOCATION`, `DOCAI_PROCESSOR_ID`, `DOCAI_PROCESSOR_TYPE`, `GOOGLE_APPLICATION_CREDENTIALS` | Google Cloud Document AI configuration (dormant integration, not used in the live pipeline) | No |

`.env.example`:

```env
GROQ_API_KEY=
GROQ_SEMANTIC_ENABLED=1
SECRET_KEY=
DATABASE_URL=
TESSERACT_CMD=
```

## 🚀 Running the Project

### Development

From `backend/`:

```bash
./venv/Scripts/python.exe run.py
```

Starts Uvicorn with auto-reload (watching only `app/`) on **http://127.0.0.1:8000**. The frontend is served from the same origin — there is no separate frontend dev server to run.

### Production (containerized)

A `Dockerfile` builds the backend on `python:3.11-slim`, installing Tesseract and other native dependencies:

```bash
docker build -t echowise-ai -f Dockerfile ..
docker run -p 8000:8000 --env-file backend/.env echowise-ai
```

The container entrypoint runs `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`.

### Standalone static frontend

The `frontend/` directory is a static mirror of `backend/app/static`, deployable to Vercel via its `vercel.json` rewrites. It calls the API on the same origin it is served from, so it must be hosted such that API requests reach the FastAPI backend (e.g. behind the same domain/proxy).

## 🖥️ User Interface

| Page | Route | Purpose |
|---|---|---|
| Home | `/` | Marketing/landing page describing the OCR extraction, rule engine, and rehab features; entry point to login/upload |
| Login | `/login` | Doctor sign-in |
| Sign Up | `/signup` | Doctor account creation |
| Dashboard | `/dashboard` | List of previously uploaded/processed patient reports |
| Upload | `/upload` | Form to submit patient name/age/gender/athlete flag plus the 2D Echo report file |
| Processing | `/processing/{report_uid}` | Live polling of extraction progress |
| Report | `/report/{report_uid}` | Full review UI: parameter sections, BSA/height/weight inputs, flagged-field confirmation, impression text, "Check Disease" prediction trigger, prediction results, and care-plan generation with live progress |

An example input file is included at `sample_reports/sample_echo_report.png`.

## 📈 Results / Output

For each processed report, the system produces:

- A structured set of 50+ clinical parameters, each with a stored value, a 0-100 confidence score, and a flag reason if it needs doctor review.
- A per-field audit trail (`extraction_meta`) recording the extraction source (table/narrative/form field), value type (numeric/qualitative), and — for numeric fields — the raw detected value, unit, and any conversion applied.
- A per-report audit JSON export mirroring the above, in `backend/extractions/`.
- On running prediction: a disease-prediction result containing, per finding, Confidence/Prediction/Severity scores (0-100 each), supporting evidence points, an overall risk level (Low/Moderate/High/Normal), an exercise-safety verdict, athlete screening (if applicable), compulsory-group coverage, and age-band/age-group context.
- On generating care plans: a single unified, disease-aware Markdown exercise prescription (or a clearly labeled "no disease" / "exercise blocked" / "borderline" outcome instead, as appropriate).

## 🧪 Testing

- **Framework:** `pytest` (`pytest>=8.0.0` in `requirements.txt`).
- **Location:** `backend/tests/`.
- **Run all tests:**
  ```bash
  ./venv/Scripts/python.exe -m pytest
  ```
- **Run a single file or test:**
  ```bash
  ./venv/Scripts/python.exe -m pytest tests/test_rules_v4.py
  ./venv/Scripts/python.exe -m pytest tests/test_rules_v4.py::test_name
  ```
- **Test files and scenarios covered:**
  - `test_rules_v4.py` — the v4.0 rule engine; primarily asserts the engine stays silent on missing data rather than declaring false normals.
  - `test_extraction_pipeline.py` — the two-stage extraction engine, with PaddleOCR mocked (bounding boxes + confidence in the native 0-1 scale).
  - `test_document_check.py` — the wrong-file-vs-bad-scan gate.
  - `test_bsa_and_indexed_fields.py` — BSA resolution, DuBois formula, indexed field calculation, missing-BSA fallback.
  - `test_wall_thickness_units.py` — IVSd/IVSs/PWd/PWs unit conversion (cm to mm, bare numbers, no double conversion).
  - `test_doppler_table_and_diastolic.py`, `test_conclusion_pattern_general.py`, `test_hanumanth_narute.py` — extraction of Doppler table values, diastolic function, and conclusion-pattern parsing on real report text.
  - `test_groq_and_cross_validation.py` — Groq vision extractor and cross-validation, with all HTTP monkeypatched (runs offline).
  - `test_fallback_scores.py` — context-sensitive fallback Prediction/Severity scoring for qualitative-only findings.
  - `test_value_table_and_scores.py` — blank-parameter dropdown resolution and the three independent scores.
  - `test_prediction_feedback.py` — the clinician feedback loop and per-disease Groq care plans.
  - `test_rehab_generator.py` — the unified exercise/rehabilitation generator.
  - `test_accuracy_regressions.py` — regressions pinned from real labelled reports in `tests/fixtures/ground_truth.json`.
- **Extraction accuracy harness** (separate from `pytest`, scores the real pipeline against `tests/fixtures/ground_truth.json`):
  ```bash
  ./venv/Scripts/python.exe tools/accuracy_report.py                # full run (OCR + Groq)
  ./venv/Scripts/python.exe tools/accuracy_report.py --no-llm        # deterministic/offline only
  ./venv/Scripts/python.exe tools/accuracy_report.py --no-cache      # force re-OCR, ignore .ocr_cache
  ./venv/Scripts/python.exe tools/accuracy_report.py --save baseline.json
  ./venv/Scripts/python.exe tools/accuracy_report.py --diff baseline.json
  ```
  Scores every parameter as `correct` / `WRONG` / `FALSE POSITIVE` / `missed`. `WRONG` and `FALSE POSITIVE` are treated as clinically dangerous regressions even when they trade for a lower `missed` count, since a wrong value silently feeds the rule engine while a missed one safely renders "Not detected".

## 🚢 Deployment

- **Backend:** a `Dockerfile` is provided (`python:3.11-slim` base), installing Tesseract and required native libraries (`libgl1`, `libglib2.0-0`, `libgomp1`), then installing pinned Python dependencies and copying `app/`. It runs `uvicorn app.main:app` on `${PORT:-8000}`, so it is compatible with platforms that inject a `PORT` environment variable.
- **Frontend:** the standalone `frontend/` directory includes a `vercel.json` with rewrites for each page route, suitable for static hosting on Vercel — provided API requests from that deployment reach a running instance of the FastAPI backend on the same origin.
- **Configuration:** all secrets and tunables are environment-variable driven via `backend/.env` / `python-dotenv`; none are hardcoded for a specific environment.
- **Considerations:** the current database is SQLite, which is file-based and not intended for multi-instance/horizontally scaled deployment; `backend/app/uploads/` and `backend/extractions/` contain real patient data and must not be committed or exposed publicly. No CI/CD pipeline configuration is present in the repository.

## 🔒 Security Considerations

- **Authentication:** JWT bearer tokens (`PyJWT`, HS256), issued on signup/login and required on all `/api/reports/*` endpoints and `/api/auth/me`.
- **Password storage:** PBKDF2-HMAC-SHA256 with a 16-byte random salt and 260,000 iterations, using constant-time comparison (`hmac.compare_digest`) on verification.
- **Authorization:** every report is scoped to the doctor who uploaded it; access to another doctor's report returns `403 Forbidden`.
- **Secrets handling:** `GROQ_API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS`, and other secrets are loaded from `backend/.env`, which is gitignored; `.gitignore` also excludes `cardiac.db`, `backend/app/uploads/*`, `backend/extractions/*`, and any `backend/*.json` file (which covers, among other things, GCP service-account key files kept in that directory).
- **Error surfacing:** upstream LLM provider errors (raw response bodies, stack traces) are logged server-side keyed by `report_uid` and never returned to the client; the frontend's `friendlyError()` helper additionally filters out any non-sentence `detail` (JSON blobs, validation-error arrays, stack traces) before display.
- **CORS:** currently configured to allow all origins, methods, and headers (`allow_origins=["*"]`) — suitable for local development, but should be restricted before any public/production deployment.
- **Default secret:** `SECRET_KEY` has an insecure hardcoded fallback in `config.py` and must be overridden via the environment in any real deployment.
- **Data sent to third parties:** only extracted text and parameters are sent to the Groq API — the original uploaded image/PDF is never transmitted to it.

## ⚠️ Limitations

- SQLite is single-file and not designed for concurrent multi-instance deployment.
- CORS currently allows all origins by default.
- The default `SECRET_KEY` is insecure and must be changed for any non-local deployment.
- Pediatric (age 0-14) parameter norms are deliberately unresolved by the value-table dropdowns — pediatric echo norms are BSA/z-score dependent, so the system routes them to free-text entry and a "pending pediatric review" flag rather than providing numeric defaults.
- Several clinical parameters are extracted and stored but not yet acted on by the rule engine (documented as known gaps in `CLAUDE.md`: MVA stenosis grading, stroke volume/cardiac index from LVOT VTI, wall-thickening fraction, E/e' diastolic grading, and annulus dilation rules).
- The vision-capable Groq extraction path and the Google Cloud Document AI integration both exist in the codebase but are dormant/unused in the live pipeline.
- OCR accuracy depends on scan/photo quality; low-resolution or heavily skewed images can degrade table reconstruction and are surfaced to the user as flagged fields or, in the worst case, a failed extraction with an actionable message rather than silently invented values.
- No automated CI/CD pipeline configuration is present in the repository.

## 🔮 Future Scope

The following are realistic extensions consistent with the existing architecture, not currently implemented:

- Wiring the currently-captured-but-unused parameters (MVA, LVOT VTI-derived stroke volume/cardiac index, wall-thickening fraction, E/e' diastolic grading, annulus dilation) into `rules_v4.py`.
- Reviving the Google Cloud Document AI path as an additional/alternative extraction engine, contingent on resolving its `protobuf` version conflict with PaddlePaddle.
- Enabling the vision-capable Groq extraction path as an alternative to the geometric OCR pipeline.
- Migrating from SQLite to a server-based database (e.g. PostgreSQL) for multi-instance deployment.
- Restricting CORS to specific origins and enforcing a strong, environment-provided `SECRET_KEY` at startup.
- Adding a formal database migration tool (e.g. Alembic) in place of the current dependency-free column-migration routine.

## 📋 Usage Example

1. A doctor signs up at `/signup` and logs in at `/login`, receiving a JWT stored client-side.
2. On `/upload`, the doctor enters the patient's name, age, gender, and athlete status, and selects a 2D Echo report file (PDF, scan, or phone photo).
3. The file is uploaded via `POST /api/reports/upload`; the browser is redirected to `/processing/{report_uid}`, which polls `GET /api/reports/{report_uid}/progress` until extraction completes.
4. The doctor is taken to `/report/{report_uid}`, where extracted parameters are shown with confidence indicators; any flagged/missing fields are filled in or confirmed, and BSA/height/weight can be entered manually if missing.
5. The doctor clicks "Check Disease", triggering `POST /api/reports/{report_uid}/predict`; the page displays predicted findings (with Confidence/Prediction/Severity scores), risk level, and the exercise-safety verdict.
6. The doctor requests a rehabilitation plan, triggering `POST /api/reports/{report_uid}/care-plans`; the page shows a unified, disease-aware exercise prescription (or a clearly stated reason none was generated, if exercise is contraindicated or no disease was found).
7. The doctor can leave a confirm/reject verdict and notes on each predicted finding via `POST /api/reports/{report_uid}/confirmations`, and revisit the report later from `/dashboard`.

## ❓ Troubleshooting

- **"Descriptors cannot be created directly" on startup** — the `protobuf` package resolved to a version newer than `3.20.2`. Reinstall with the pinned `requirements.txt` (`pip install -r requirements.txt`) and do not upgrade `protobuf` independently; PaddlePaddle 2.6.2 requires `protobuf<=3.20.2` on Windows.
- **PaddleOCR fails to import or initialize** — ensure `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` is set (this is forced automatically at the top of `app/config.py`, but only if `config.py` is the first app module imported).
- **Extraction falls back to Tesseract or fails entirely** — check the report's `progress_stage`/`failure_reason` via `GET /api/reports/{uid}/progress`; if PaddleOCR could not start, the message names the underlying error. Set `TESSERACT_CMD` in `.env` if Tesseract is installed but not on `PATH`.
- **"This file does not look like a 2D Echo / cardiac report"** — the document-check gate rejected the upload before OCR; this fires when no cardiac vocabulary is found in the readable text. Confirm the correct file was uploaded, not a screenshot or unrelated document.
- **Rehab/care-plan generation fails or times out** — verify `GROQ_API_KEY` is set in `backend/.env` and the Groq model configured (`GROQ_MODEL`) is available on the account; a deterministic fallback plan is generated automatically if the LLM call raises, so a failure here does not block the response.
- **Dev server reloads constantly / spuriously** — `run.py` restricts the file watcher to `app/` specifically because watching the whole `backend/` folder (including `venv/`) inside a cloud-synced folder (e.g. OneDrive) can trigger reload storms from background sync activity.
- **401 Unauthorized on API calls** — the JWT has expired (12-hour lifetime) or is missing; the frontend's `API.request()` helper automatically clears the session and redirects to `/login` on a 401.

## 📝 Additional Notes

- Every parameter column in `CardiacReport` is stored as `Text`, never a numeric type, because a printed echo report can state either a measurement ("40%", "13 mm") or a qualitative finding ("Normal", "Mild Regurgitation") in the same field, and both are equally valid clinical readings.
- For segmental wall-thickness reporting (IVS/PW given as Basal/Mid/Apical), threshold checks (LVH, HCM screening, exercise-safety contraindications) use the maximum segmental value, while LV Mass/LVMI calculations use strictly the basal value — these are deliberately not conflated in `rules_v4.py`.
- OCR confidence and thresholds are on a 0-100 scale throughout the codebase (PaddleOCR's native 0-1 output is multiplied by 100 at a single normalization point) — this scale must not be mixed with any raw 0-1 value when modifying OCR-related code.
- Several OCR-tuning constants in `config.py` (`OCR_MIN_LONG_SIDE`, `OCR_DET_UNCLIP_RATIO`, `OCR_COLUMN_GAP_RATIO`, `OCR_DROP_SCORE`, etc.) record measured accuracy tradeoffs from sweeps against `tests/fixtures/ground_truth.json`; the comments beside each explain why the "obvious" alternative was tried and measured worse.
- A more detailed, line-referenced architecture write-up (`overview.md`) is referenced in `CLAUDE.md` as living one directory above `cardiac_ocr_system/`, alongside a supplementary point-in-time walkthrough at `backend/current_logic_review.md`.
