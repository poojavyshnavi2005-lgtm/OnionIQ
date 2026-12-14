# OnionIQ — AI-Based Onion Quality Assessment and Grading Application

B.Tech CSE Final-Year Project inspired by **Smart India Hackathon Problem Statement 26031**.  
OnionIQ assists onion quality inspectors with AI-powered image analysis, defect detection, reference-marker-based size estimation, configurable rule-based quality grading, SQLite inspection history, analytics, PDF report generation, and QR report verification.

---

## Technology Stack

- **Frontend:** Flutter Web (Flutter 3.50.1 / Dart 3.14.0), responsive desktop + mobile layout
- **Backend:** Python 3.11.9, Flask 3.1, Flask-CORS
- **AI Engine:** Ultralytics YOLO11n (`backend/models/best.pt`, ~5.5 MB, CPU-only inference via PyTorch CPU)
- **Image Processing:** OpenCV, Pillow, NumPy
- **Database:** SQLite (`backend/data/onioniq.db`, auto-initialized on startup)
- **Reports & Verification:** ReportLab (PDF) + `qrcode` (QR verification tokens)

---

## Local Demonstration Accounts

> Seeded automatically in SQLite with PBKDF2-HMAC-SHA256 salted password hashes.

| Role | Email / Login | Password |
|------|---------------|----------|
| Field Inspector (Demo) | `inspector@onioniq.local` | `OnionIQ@2026` |
| Senior Admin (Demo) | `admin@onioniq.local` | `Admin@2026` |

---

## Quick Start (Windows)

### Option 1: Startup Scripts
1. Double-click **`start_backend.bat`** — starts Flask + YOLO11n on `http://127.0.0.1:5000`.
2. Double-click **`start_frontend.bat`** — starts Flutter Web in Chrome on `http://localhost:8080`.

### Option 2: Manual Commands (from project root)
```powershell
# Terminal 1 — Backend (port 5000)
.\backend\.venv\Scripts\python.exe backend\app.py

# Terminal 2 — Frontend (port 8080)
cd frontend
flutter run -d chrome --web-port 8080
```

> **Note for Windows Security:** If you ever need to install Python packages, use `.\backend\.venv\Scripts\python.exe -m pip install ...` instead of invoking `pip.exe` directly.

---

## Supported AI Model Classes

Loaded dynamically from `backend/models/best.pt`:
- `Healthy`
- `Mold`
- `Rotten`
- `Sprouted`

---

## Key Features

1. **Single & Batch Onion Inspection:** Upload one or multiple images (or capture via browser camera), preview with image quality checks (brightness/blur), run real YOLO11n inference, inspect annotated bounding boxes & confidence scores, and save to SQLite.
2. **Reference-Marker Size Estimation:** Optionally enter a known physical marker length (mm) and select its two endpoints on the image to compute a pixel-to-mm scale. Without calibration, size is reported as `"Size not measured"` (never fabricated).
3. **Configurable Rule-Based Quality Grading:** Separate from AI detection. Prototype grading thresholds (Grade A min diameter, min acceptable diameter, healthy %, defect tolerances) can be modified in **Settings → Grading Configuration**.
4. **Inspection History & Reinspection Comparison:** Persistent SQLite storage with search/filter and side-by-side original vs. reinspection comparison.
5. **Analytics Dashboard:** Real-time statistics and trends computed strictly from saved SQLite records (zero fabricated dashboard data).
6. **PDF Report & QR Verification:** Downloadable inspection certificate PDF with embedded QR code verifiable through the public QR verification screen and `/api/reports/verify/<token>`.

---

## Prototype Limitations & Disclaimers

- **Prototype Grading Criteria:** Default grading thresholds are configurable prototype criteria for academic demonstration, not official government procurement standards.
- **4-Class Detection Scope:** The trained YOLO11n model detects `Healthy`, `Mold`, `Rotten`, and `Sprouted` onions only; it does not independently detect mechanical damage or undersized onions (size status is derived only when reference-marker calibration is provided).
- **Approximate Size Measurement:** Reference-marker calibration is an approximate 2D estimate requiring the marker and onion to lie on approximately the same plane.
- **Multi-Image Batch Sampling:** In multi-image batch inspections, counts represent sampled detections across uploaded images, not unique physical onion tracking across frames.
