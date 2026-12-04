from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from starlette.responses import StreamingResponse

from app.admin_config import ADMIN_PASSWORD, ADMIN_USERNAME, TOKEN_TTL_SECONDS
from app.analysis import _extract_face_profile, _perceptual_hash, analyze_screening
from app.pdf_report import build_screening_pdf

APP_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = APP_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = APP_DIR / "tracex.sqlite3"
MAX_FILE_SIZE = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf"}
MAX_DOCUMENTS = 5

app = FastAPI(title="TraceX API", description="Academic prototype for explainable identity-document screening.", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])


def db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


with db() as connection:
    connection.execute("CREATE TABLE IF NOT EXISTS screenings (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, status TEXT NOT NULL, risk_score INTEGER NOT NULL, report_json TEXT NOT NULL)")

_ADMIN_SESSIONS: dict[str, float] = {}
_REPORT_ACCESS_SECRET = secrets.token_bytes(32)


class AdminLoginRequest(BaseModel):
    username: str
    password: str


def _derive_report_token(screening_id: str) -> str:
    return hmac.new(_REPORT_ACCESS_SECRET, screening_id.encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def _require_admin(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Admin authentication required.")
    token = authorization.split(" ", 1)[1].strip()
    expires_at = _ADMIN_SESSIONS.get(token)
    if not expires_at or expires_at < time.time():
        _ADMIN_SESSIONS.pop(token, None)
        raise HTTPException(status_code=401, detail="Admin session expired or invalid.")
    return token


def _classify_verdict(data: dict, status: str, risk_score: int) -> str:
    verdict = data.get("verdict")
    if verdict in {"Genuine", "Suspicious", "Fake", "Insufficient Data"}:
        return verdict
    if status == "insufficient_data":
        return "Insufficient Data"
    if risk_score >= 55:
        return "Fake"
    if status == "review_recommended" or risk_score > 0:
        return "Suspicious"
    return "Genuine"


def _historical_document_context(limit: int = 200) -> list[dict]:
    """Load OCR, image fingerprints, and face descriptors for the latest saved documents."""
    with db() as connection:
        rows = connection.execute("SELECT id, created_at, report_json FROM screenings ORDER BY created_at DESC LIMIT 100").fetchall()
    history = []
    for row in rows:
        report = json.loads(row["report_json"])
        documents = report.get("documents", [])
        missing_hashes = {doc.get("sha256") for doc in documents if doc.get("sha256") and not doc.get("visual_hash")}
        missing_faces = {
            doc.get("sha256")
            for doc in documents
            if doc.get("sha256")
            and not (isinstance(doc.get("face_profile"), dict) and doc["face_profile"].get("embedding"))
            and doc.get("expect_portrait", True)
            and "back" not in str(doc.get("slot_label") or "").lower()
        }
        need_disk = missing_hashes | missing_faces
        stored_hashes = {}
        stored_faces = {}
        if need_disk:
            for path in UPLOAD_DIR.glob(f"{row['id']}_*"):
                if "_reference" in path.stem or path.suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue
                try:
                    content = path.read_bytes()
                    digest = hashlib.sha256(content).hexdigest()
                    if digest in missing_hashes:
                        stored_hashes[digest] = _perceptual_hash(content, path.suffix.lower())
                    if digest in missing_faces:
                        stored_faces[digest] = _extract_face_profile(content, path.suffix.lower())
                except OSError:
                    continue
        for document in documents:
            digest = document.get("sha256")
            is_back = not document.get("expect_portrait", True) or "back" in str(document.get("slot_label") or "").lower()
            visual_hash = document.get("visual_hash") or stored_hashes.get(digest)
            existing_fp = document.get("face_profile")
            face_profile = None if is_back else (stored_faces.get(digest) or existing_fp)
            history.append({
                "screening_id": row["id"], "created_at": row["created_at"],
                "filename": document.get("filename", "Previous document"), "sha256": digest,
                "slot_label": document.get("slot_label", ""),
                "expect_portrait": document.get("expect_portrait", True),
                "document_type": document.get("document_type", ""),
                "visual_hash": visual_hash, "face_profile": face_profile,
                "extracted_fields": document.get("extracted_fields", {}),
                "field_validation": document.get("field_validation", []),
                "font_analysis": document.get("font_analysis", {}),
                "qr_verification": document.get("qr_verification", {}),
                "findings": [
                    {"severity": f.get("severity"), "title": f.get("title")}
                    for f in (document.get("findings") or [])
                ],
                "text_preview": document.get("text_preview", ""),
            })
            if len(history) >= limit:
                return history
    return history


async def _prepare_screening_inputs(files: list[UploadFile], reference_face: UploadFile | None, slot_labels_json: str) -> tuple[str, list[tuple[str, bytes, str]], bytes | None, list[str]]:
    if not files or len(files) > MAX_DOCUMENTS:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {MAX_DOCUMENTS} documents per screening.")
    payloads = []
    for file in files:
        name = Path(file.filename or "document").name
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=415, detail=f"{name}: upload PNG, JPG, JPEG, or PDF.")
        content = await file.read(MAX_FILE_SIZE + 1)
        if not content:
            raise HTTPException(status_code=400, detail=f"{name}: the uploaded file is empty.")
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail=f"{name}: maximum upload size is 10 MB.")
        payloads.append((name, content, suffix))
    reference = None
    ref_suffix = ""
    if reference_face:
        ref_name = Path(reference_face.filename or "reference.jpg").name
        ref_suffix = Path(ref_name).suffix.lower()
        if ref_suffix not in {".png", ".jpg", ".jpeg"}:
            raise HTTPException(status_code=415, detail="Reference face must be a PNG or JPG image.")
        reference = await reference_face.read(MAX_FILE_SIZE + 1)
        if not reference or len(reference) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400 if not reference else 413, detail="Reference image must be between 1 byte and 10 MB.")
    slot_labels: list[str] = []
    if slot_labels_json:
        try:
            parsed = json.loads(slot_labels_json)
            if isinstance(parsed, list):
                slot_labels = [str(item) for item in parsed]
        except Exception:
            slot_labels = []
    screening_id = str(uuid4())
    for name, content, suffix in payloads:
        (UPLOAD_DIR / f"{screening_id}_{uuid4()}{suffix}").write_bytes(content)
    if reference:
        (UPLOAD_DIR / f"{screening_id}_reference{ref_suffix}").write_bytes(reference)
    return screening_id, payloads, reference, slot_labels


def _slim_report_for_client(report: dict) -> dict:
    """Strip heavy numerical face descriptor arrays from HTTP payload while keeping previews."""
    slim = dict(report)
    if slim.get("screening_id"):
        slim["report_token"] = _derive_report_token(slim["screening_id"])
    slim_docs = []
    for doc in report.get("documents", []):
        copy_doc = dict(doc)
        fp = copy_doc.get("face_profile")
        if isinstance(fp, dict):
            copy_doc["face_detected"] = True
            copy_doc["face_preview"] = fp.get("face_preview")
        else:
            copy_doc["face_detected"] = False
        copy_doc.pop("face_profile", None)
        slim_docs.append(copy_doc)
    slim["documents"] = slim_docs
    return slim


@app.get("/")
def home():
    return {"project": "TraceX", "message": "TraceX API is running", "status": "operational", "stage": "screening prototype"}


@app.get("/api/health")
def health():
    from app.analysis import RapidOCR, Image, cv2
    return {"status": "healthy", "service": "TraceX API", "capabilities": {"ocr": RapidOCR is not None, "image_analysis": Image is not None, "face_comparison": cv2 is not None}}


@app.post("/api/screenings")
async def create_screening(
    files: list[UploadFile] = File(...),
    reference_face: UploadFile | None = File(None),
    reference_name: str = Form(""),
    reference_date_of_birth: str = Form(""),
    reference_address: str = Form(""),
    selected_document_type: str = Form(""),
    slot_labels: str = Form(""),
):
    screening_id, payloads, reference, parsed_slots = await _prepare_screening_inputs(files, reference_face, slot_labels)
    history = _historical_document_context()
    report = analyze_screening(
        payloads,
        reference,
        {"name": reference_name, "date_of_birth": reference_date_of_birth, "address": reference_address},
        historical_documents=history,
        selected_document_type=selected_document_type,
        slot_labels=parsed_slots,
    )
    report["screening_id"] = screening_id
    with db() as connection:
        connection.execute("INSERT INTO screenings VALUES (?, ?, ?, ?, ?)", (screening_id, report["created_at"], report["status"], report["risk_score"], json.dumps(report)))
    return _slim_report_for_client(report)


@app.post("/api/screenings/stream")
async def create_screening_stream(
    files: list[UploadFile] = File(...),
    reference_face: UploadFile | None = File(None),
    reference_name: str = Form(""),
    reference_date_of_birth: str = Form(""),
    reference_address: str = Form(""),
    selected_document_type: str = Form(""),
    slot_labels: str = Form(""),
):
    screening_id, payloads, reference, parsed_slots = await _prepare_screening_inputs(files, reference_face, slot_labels)
    reference_details = {"name": reference_name, "date_of_birth": reference_date_of_birth, "address": reference_address}
    history = _historical_document_context()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    def report_progress(event):
        loop.call_soon_threadsafe(queue.put_nowait, event)

    async def stream_events():
        yield f"data: {json.dumps({'type': 'progress', 'stage': 'upload', 'status': 'complete', 'detail': 'Files received and validated'}, ensure_ascii=False)}\n\n"
        task = asyncio.create_task(
            asyncio.to_thread(
                analyze_screening,
                payloads,
                reference,
                reference_details,
                report_progress,
                history,
                selected_document_type,
                parsed_slots,
            )
        )
        try:
            while not task.done() or not queue.empty():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.25)
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    continue
            report = await task
            report["screening_id"] = screening_id
            with db() as connection:
                connection.execute("INSERT INTO screenings VALUES (?, ?, ?, ?, ?)", (screening_id, report["created_at"], report["status"], report["risk_score"], json.dumps(report, ensure_ascii=False)))
            yield f"data: {json.dumps({'type': 'complete', 'report': _slim_report_for_client(report)}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream_events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    report = await create_screening([file])
    document = report["documents"][0]
    return {
        "document_id": report["screening_id"],
        "filename": document["filename"],
        "status": "uploaded",
        "message": "The file was screened and stored locally. This prototype makes no authenticity determination.",
        "report": report,
    }

@app.post("/api/admin/login")
def admin_login(payload: AdminLoginRequest):
    user_ok = hmac.compare_digest(payload.username.strip(), ADMIN_USERNAME)
    pass_ok = hmac.compare_digest(payload.password, ADMIN_PASSWORD)
    if not (user_ok and pass_ok):
        raise HTTPException(status_code=401, detail="Invalid admin username or password.")
    token = secrets.token_urlsafe(32)
    _ADMIN_SESSIONS[token] = time.time() + TOKEN_TTL_SECONDS
    return {"token": token, "username": ADMIN_USERNAME, "expires_in": TOKEN_TTL_SECONDS}


@app.post("/api/admin/logout")
def admin_logout(authorization: str | None = Header(default=None)):
    if authorization and authorization.startswith("Bearer "):
        _ADMIN_SESSIONS.pop(authorization.split(" ", 1)[1].strip(), None)
    return {"status": "logged_out"}


@app.get("/api/admin/dashboard")
def admin_dashboard(authorization: str | None = Header(default=None)):
    _require_admin(authorization)
    with db() as connection:
        rows = connection.execute("SELECT id, created_at, status, risk_score, report_json FROM screenings ORDER BY created_at DESC LIMIT 250").fetchall()

    all_items = []
    fraud_ids = []
    suspicious_ids = []
    real_ids = []
    insufficient_ids = []

    for row in rows:
        data = json.loads(row["report_json"])
        docs = data.get("documents", [])
        verdict = _classify_verdict(data, row["status"], row["risk_score"])
        primary_doc = docs[0] if docs else {}
        extracted_names = [d.get("extracted_fields", {}).get("name") for d in docs if d.get("extracted_fields", {}).get("name")]
        extracted_numbers = [d.get("extracted_fields", {}).get("document_number") for d in docs if d.get("extracted_fields", {}).get("document_number")]
        extracted_dobs = [d.get("extracted_fields", {}).get("date_of_birth") for d in docs if d.get("extracted_fields", {}).get("date_of_birth")]
        face_preview = next((d.get("face_profile", {}).get("face_preview") or d.get("face_preview") for d in docs if (d.get("face_profile") or {}).get("face_preview") or d.get("face_preview")), None)

        item = {
            "screening_id": row["id"],
            "report_token": _derive_report_token(row["id"]),
            "created_at": row["created_at"],
            "status": row["status"],
            "verdict": verdict,
            "risk_score": row["risk_score"],
            "selected_document_type": data.get("selected_document_type") or primary_doc.get("document_type") or "Document",
            "detected_types": list({d.get("document_type") for d in docs if d.get("document_type")}),
            "document_count": len(docs),
            "filenames": [d.get("filename", "") for d in docs],
            "holder_names": list(dict.fromkeys(extracted_names)),
            "document_numbers": list(dict.fromkeys(extracted_numbers)),
            "dates_of_birth": list(dict.fromkeys(extracted_dobs)),
            "face_preview": face_preview,
            "summary": data.get("summary", ""),
            "risk_reasons": data.get("risk_reasons", []),
            "qr_detected": any((d.get("qr_verification") or {}).get("found") for d in docs),
        }
        all_items.append(item)
        if verdict == "Fake":
            fraud_ids.append(item)
        elif verdict == "Suspicious":
            suspicious_ids.append(item)
        elif verdict == "Genuine":
            real_ids.append(item)
        else:
            insufficient_ids.append(item)

    return {
        "counts": {
            "total": len(all_items),
            "fraud": len(fraud_ids),
            "suspicious": len(suspicious_ids),
            "real": len(real_ids),
            "insufficient": len(insufficient_ids),
        },
        "categories": {
            "fraud_ids": fraud_ids,
            "suspicious_ids": suspicious_ids,
            "real_ids": real_ids,
            "insufficient_ids": insufficient_ids,
        },
        "all_screenings": all_items,
    }


@app.get("/api/admin/screenings/{screening_id}")
def admin_get_screening(screening_id: str, authorization: str | None = Header(default=None)):
    _require_admin(authorization)
    with db() as connection:
        row = connection.execute("SELECT report_json FROM screenings WHERE id = ?", (screening_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Screening report not found.")
    report = json.loads(row["report_json"])
    report["screening_id"] = report.get("screening_id") or screening_id
    return _slim_report_for_client(report)


@app.delete("/api/admin/screenings/{screening_id}")
def admin_delete_screening(screening_id: str, authorization: str | None = Header(default=None)):
    _require_admin(authorization)
    with db() as connection:
        cur = connection.execute("DELETE FROM screenings WHERE id = ?", (screening_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Screening report not found.")
    for path in UPLOAD_DIR.glob(f"{screening_id}_*"):
        try:
            path.unlink()
        except OSError:
            pass
    return {"status": "deleted", "screening_id": screening_id}


@app.get("/api/screenings")
def list_screenings(authorization: str | None = Header(default=None)):
    _require_admin(authorization)
    with db() as connection:
        rows = connection.execute("SELECT id, created_at, status, risk_score, report_json FROM screenings ORDER BY created_at DESC LIMIT 100").fetchall()
    items = []
    for row in rows:
        data = json.loads(row["report_json"])
        items.append({
            "screening_id": row["id"],
            "created_at": row["created_at"],
            "status": row["status"],
            "verdict": data.get("verdict"),
            "selected_document_type": data.get("selected_document_type"),
            "risk_score": row["risk_score"],
            "document_count": len(data.get("documents", [])),
        })
    return items


@app.get("/api/screenings/{screening_id}")
def get_screening(screening_id: str, authorization: str | None = Header(default=None), token: str | None = Query(default=None)):
    expected = _derive_report_token(screening_id)
    if not (token and hmac.compare_digest(token, expected)):
        _require_admin(authorization)
    with db() as connection:
        row = connection.execute("SELECT report_json FROM screenings WHERE id = ?", (screening_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Screening report not found.")
    return _slim_report_for_client(json.loads(row["report_json"]))


@app.get("/api/screenings/{screening_id}/pdf")
def download_screening_pdf(screening_id: str, authorization: str | None = Header(default=None), token: str | None = Query(default=None)):
    expected = _derive_report_token(screening_id)
    if not (token and hmac.compare_digest(token, expected)):
        _require_admin(authorization)
    with db() as connection:
        row = connection.execute("SELECT report_json FROM screenings WHERE id = ?", (screening_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Screening report not found.")
    report = json.loads(row["report_json"])
    report["screening_id"] = report.get("screening_id") or screening_id
    pdf_bytes = build_screening_pdf(report)
    filename = f"TraceX-Report-{screening_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
