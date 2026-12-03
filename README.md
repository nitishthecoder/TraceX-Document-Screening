# TraceX — AI-Based Fake Identity & Document Screening System

TraceX is a multimodal identity-document screening platform built with **React + Vite** and **FastAPI**. It combines image preprocessing, optical character recognition (OCR), official document rule validation, font consistency analysis, visual tampering forensics, QR code online verification, and private cross-upload photo/identity matching into an explainable screening report with **formatted PDF export** and a password-protected **Admin Portal**.

> **Academic Prototype Notice:** TraceX is built for educational learning, cybersecurity research, and reviewer assistance. Automated checks are heuristic aids and do not replace official government/issuer verification. Use synthetic, anonymized, or consented sample documents only.

---

## Key Features

- **Document-Specific Upload Slots**: Supports **Aadhaar Card** (Front + Back), **PAN Card** (Front), **Passport** (Bio Page), **Driving Licence** (Front + Back), and **Other / Multi-ID** (up to 5 files), plus an optional **Live Selfie**.
- **Smart Preprocessing & Vertical Photo Support**: Automatically handles EXIF orientation, locates card edges (including rounded-corner cards), perspective-crops, rotates sideways/upside-down captures upright, and offers seamless **Original / Crop / Split** previews.
- **Official Specification & Check-Digit Validation**:
  - **Aadhaar Card**: 12-digit Aadhaar & 16-digit Virtual ID (VID) **Verhoeff $D_5$** check-digit verification, leading-digit checks (`2–9`), header anchor verification, and AI-hallucinated glyph detection.
  - **PAN Card**: `AAAAA9999A` structure, 4th-character entity code, and **5th-character surname initial rule** for individuals (`P`).
  - **Passport**: Indian `1 letter + 7 digits` format and **ICAO Doc 9303 TD3** `7-3-1` Mod-10 MRZ check-digit verification.
  - **Driving Licence**: MoRTH/Sarathi `SSRRYYYYNNNNNNN` format, official Indian State/UT RTO code verification, and minimum issue-age plausibility.
- **Font Consistency & Visual Forensics**:
  - Evaluates OCR text lines for stroke-width outliers, baseline tilt deviations, background patch color shifts, and edge sharpness/contrast spikes against official typography specifications (`Arial / Noto Sans / Mangal`, `Helvetica Bold`, `OCR-B`, `Myriad Pro`).
  - Runs JPEG Error-Level Analysis (ELA) with localized 16-zone hotspot detection, OpenCV regional noise profiling, portrait cut-paste seam checks, and AI metadata scanning.
- **QR Code Decoding & Online Verification**: Decodes URL, JSON, Aadhaar XML, and UIDAI Secure QR (`zlib`) payloads, cross-checks QR fields against OCR text, and verifies verification URLs/portals over HTTPS.
- **Private Cross-Upload Photo & Detail Checks**: Automatically compares portrait faces and identity fields against previously screened records in local SQLite (`tracex.sqlite3`) to flag reused photos under different identities—without exposing past records to public users.
- **Interactive Report & Formatted PDF Export**: Displays `Genuine` / `Suspicious` / `Fake` verdicts, weighted `0–100` risk scores, plain-English explanations, interactive detail tabs, JSON export, and a clean multi-page **Download PDF** report.
- **Protected Admin Portal**: Dedicated `Admin` dashboard categorizing stored records into **Fraud IDs**, **Suspicious IDs**, and **Real IDs** with search, report inspection, PDF download, and record deletion.

---

## Step 1: Install Required Applications

Install the following prerequisites on your PC before setting up TraceX:

### 1. Python (3.11 or 3.12 recommended)
- **Windows**:
  1. Download Python **3.12** (or 3.11) from [python.org/downloads](https://www.python.org/downloads/).
  2. Run the installer and **check "Add python.exe to PATH"** on the first screen, along with the **Python Launcher (`py`)**.
  3. Verify in PowerShell:
     ```powershell
     py --version
     ```
- **macOS / Linux**:
  - macOS (Homebrew): `brew install python@3.12`
  - Ubuntu / Debian: `sudo apt update && sudo apt install -y python3.12 python3.12-venv python3-pip`

### 2. Node.js (20.19+ or 22.12+ LTS)
- Download and install the **LTS** release from [nodejs.org](https://nodejs.org/) (this includes `npm`).
- Verify in terminal / PowerShell:
  ```powershell
  node -v
  npm -v
  ```

### 3. Git (to clone the repository)
- Download from [git-scm.com](https://git-scm.com/) (or download the repository ZIP from GitHub and extract it).
- Verify:
  ```powershell
  git --version
  ```

---

## Step 2: Download & Install Project Dependencies

Clone the repository and navigate into the project folder:

```powershell
git clone <your-repo-url>
cd Main/TraceX
```
*(If your repository root is already `TraceX`, stay in that folder where `backend/`, `frontend/`, and `scripts/` are located.)*

### Option A: Automated Setup (Windows PowerShell)

Run the included setup script from the `TraceX` root folder:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\setup.ps1
```

This creates `backend\venv`, installs all Python packages (`fastapi`, `uvicorn`, `PyMuPDF`, `rapidocr-onnxruntime`, `opencv-python`, `Pillow`, `numpy`, etc.), and runs `npm install` inside `frontend\`.

### Option B: Manual Setup (Windows, macOS, or Linux)

#### 1. Backend Setup
**Windows (PowerShell):**
```powershell
cd backend
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\pip.exe install -r requirements.txt
cd ..
```
*(If `py -3.12` is unavailable, use `python -m venv venv`.)*

**macOS / Linux:**
```bash
cd backend
python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
cd ..
```

#### 2. Frontend Setup
```powershell
cd frontend
npm install
cd ..
```

---

## Step 3: Run the Project

TraceX uses **two terminals** running simultaneously (one for the FastAPI backend, one for the React/Vite frontend).

### Terminal 1 — Start the Backend API

- **Windows (PowerShell script):**
  ```powershell
  .\scripts\run-backend.ps1
  ```
- **Manual command (Windows PowerShell):**
  ```powershell
  cd backend
  .\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
  ```
- **macOS / Linux:**
  ```bash
  cd backend
  ./venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
  ```

Once started, the API runs at **`http://127.0.0.1:8000`** (interactive API docs at **`http://127.0.0.1:8000/docs`**).

### Terminal 2 — Start the Frontend Dashboard

- **Windows (PowerShell script):**
  ```powershell
  .\scripts\run-frontend.ps1
  ```
- **Manual command (Windows / macOS / Linux):**
  ```powershell
  cd frontend
  npm run dev
  ```

Once started, open your browser and go to:
**`http://127.0.0.1:5173`**

Check the top-right corner of the page: the status pill should show **`API Connected`** in green.

---

## Admin Portal & Credentials

Public users can run screenings and view/download only their active session's report. All historical records remain private in `backend/tracex.sqlite3` and are accessible only through the **Admin** button next to `API Connected`.

- **Default Username:** `admin`
- **Default Password:** `admin`
- **Where credentials are stored / how to change them:**
  Edit `ADMIN_USERNAME` and `ADMIN_PASSWORD` in [`backend/app/admin_config.py`](backend/app/admin_config.py), or set environment variables before starting the backend:
  ```powershell
  $env:TRACEX_ADMIN_USERNAME = "your_username"
  $env:TRACEX_ADMIN_PASSWORD = "your_new_password"
  ```
  Restart the backend server after changing credentials.

---

## Project Structure

```text
TraceX/
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI routes, SSE streaming, Admin & PDF endpoints
│   │   ├── analysis.py       # Preprocessing, OCR, forensics, QR & face matching
│   │   ├── doc_specs.py      # Official Aadhaar, PAN, Passport (MRZ) & DL validators
│   │   ├── pdf_report.py     # Multi-page A4 formatted PDF report generator
│   │   └── admin_config.py   # Admin portal credentials & session TTL config
│   ├── uploads/              # Local uploaded document storage (gitignored)
│   ├── tracex.sqlite3        # Local SQLite database (auto-created, gitignored)
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # Overview, Screening workspace, Report & Admin portal
│   │   ├── styles.css        # Deep Navy / Indigo theme & responsive layout
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js        # Dev server bound to 127.0.0.1:5173
├── scripts/
│   ├── setup.ps1             # One-step Windows setup
│   ├── run-backend.ps1       # Start FastAPI server
│   └── run-frontend.ps1      # Start Vite dev server
├── tests/
│   └── test_plan.md
└── README.md
```

---

## Troubleshooting

- **PowerShell blocks `.ps1` scripts (`running scripts is disabled on this system`)**:
  Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then re-run the script.
- **`npm` blocked by PowerShell execution policy**:
  Use `npm.cmd install` and `npm.cmd run dev` instead of `npm`.
- **Dashboard shows `API Offline`**:
  Ensure Terminal 1 (backend) is running on `http://127.0.0.1:8000` and open `http://127.0.0.1:8000/api/health` in your browser to confirm it returns `{"status":"healthy", ...}`.
- **First screening takes a few seconds**:
  On the very first screening run after startup, `RapidOCR` initializes its local ONNX models into memory; subsequent runs are much faster.
- **Clearing local test data**:
  Delete `backend/tracex.sqlite3` and files inside `backend/uploads/` (keep `.gitkeep`), or delete individual records from the **Admin** dashboard.
