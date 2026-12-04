"""Formatted, page-break-safe A4 PDF report generator using direct PyMuPDF layout.

Uses deterministic bounding-box measurement and explicit page-break checks so
background highlights, tables, and vertical or horizontal photos never overflow
or bleed across page boundaries.
"""

from __future__ import annotations

import base64
import io
from datetime import datetime
from typing import Any

import pymupdf as fitz
from PIL import Image

PAGE_W = 595.0
PAGE_H = 842.0
MARGIN = 36.0
CONTENT_W = PAGE_W - 2 * MARGIN
TOP_Y = 42.0
BOTTOM_Y = PAGE_H - 42.0

C_NAVY = (0.06, 0.09, 0.16)
C_TEXT = (0.12, 0.16, 0.23)
C_MUTED = (0.38, 0.44, 0.54)
C_BLUE = (0.15, 0.39, 0.92)
C_BORDER = (0.80, 0.84, 0.90)
C_HEADER_BG = (0.95, 0.97, 0.99)
C_TH_BG = (0.94, 0.96, 0.98)
C_WHITE = (1.0, 1.0, 1.0)

VERDICT_STYLES = {
    "Genuine": ((0.02, 0.37, 0.27), (0.82, 0.98, 0.90), (0.06, 0.72, 0.51)),
    "Suspicious": ((0.57, 0.25, 0.05), (0.996, 0.95, 0.78), (0.96, 0.62, 0.04)),
    "Fake": ((0.60, 0.11, 0.11), (0.996, 0.89, 0.89), (0.94, 0.27, 0.27)),
    "Insufficient Data": ((0.08, 0.37, 0.46), (0.81, 0.98, 0.996), (0.02, 0.71, 0.83)),
}


def _fmt_date(iso_str: str | None) -> str:
    if not iso_str:
        return "N/A"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return str(iso_str)


def _decode_image_bytes(data_url: str | None) -> tuple[bytes, int, int] | None:
    if not data_url or not data_url.startswith("data:image/"):
        return None
    try:
        _, b64 = data_url.split(",", 1)
        raw = base64.b64decode(b64)
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
        return raw, max(1, w), max(1, h)
    except Exception:
        return None


def _wrap_lines(font: fitz.Font, text: str, max_w: float, fontsize: float) -> list[str]:
    clean = " ".join(str(text or "").replace("Δ", "Delta ").replace("→", "->").split())
    if not clean:
        return [""]
    words = clean.split(" ")
    lines: list[str] = []
    cur = ""
    for word in words:
        trial = f"{cur} {word}".strip()
        if font.text_length(trial, fontsize=fontsize) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
                cur = ""
            # Break very long unbroken tokens (hashes/URLs/IDs)
            if font.text_length(word, fontsize=fontsize) <= max_w:
                cur = word
            else:
                chunk = ""
                for ch in word:
                    if font.text_length(chunk + ch, fontsize=fontsize) <= max_w:
                        chunk += ch
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = ch
                cur = chunk
    if cur:
        lines.append(cur)
    return lines or [""]


def _text_block_h(font: fitz.Font, text: str, width: float, fontsize: float, line_mult: float = 1.35) -> float:
    lines = _wrap_lines(font, text, max(12.0, width), fontsize)
    return max(fontsize * line_mult, len(lines) * fontsize * line_mult)


def build_screening_pdf(report: dict[str, Any]) -> bytes:
    """Build a crisp, page-break-safe A4 screening report PDF using direct PyMuPDF primitives."""
    doc = fitz.open()
    font_reg = fitz.Font("helv")
    font_bold = fitz.Font("hebo")

    verdict = str(report.get("verdict") or "Reviewed")
    score = int(report.get("risk_score") or 0)
    screening_id = str(report.get("screening_id") or "")[:8].upper()
    declared = str(report.get("selected_document_type") or "Auto-Detect")
    created_at = _fmt_date(report.get("created_at"))
    summary = str(report.get("summary") or "")
    v_fg, v_bg, v_border = VERDICT_STYLES.get(verdict, ((0.12, 0.23, 0.54), (0.86, 0.92, 0.996), C_BLUE))

    state: dict[str, Any] = {"page": None, "y": TOP_Y}

    def new_page(with_running_header: bool = True):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        state["page"] = page
        if with_running_header:
            page.insert_text((MARGIN, 25.0), f"TraceX Screening Report  |  #{screening_id}  |  {verdict.upper()} ({score}/100)", fontname="helv", fontsize=8.0, color=C_MUTED)
            page.draw_line((MARGIN, 30.0), (PAGE_W - MARGIN, 30.0), color=C_BORDER, width=0.6)
            state["y"] = 44.0
        else:
            state["y"] = TOP_Y

    def ensure_space(needed_h: float):
        if state["page"] is None:
            new_page(with_running_header=False)
        elif state["y"] + needed_h > BOTTOM_Y:
            new_page(with_running_header=True)

    def draw_wrapped(rect: fitz.Rect, text: str, *, bold: bool = False, fontsize: float = 8.5, color: tuple = C_TEXT, align: int = fitz.TEXT_ALIGN_LEFT):
        font = font_bold if bold else font_reg
        fontname = "hebo" if bold else "helv"
        lines = _wrap_lines(font, text, rect.width, fontsize)
        line_h = fontsize * 1.35
        cur_y = rect.y0 + fontsize
        for ln in lines:
            if cur_y > rect.y1 + 2:
                break
            if align == fitz.TEXT_ALIGN_CENTER:
                tw = font.text_length(ln, fontsize=fontsize)
                x = rect.x0 + max(0.0, (rect.width - tw) / 2.0)
            else:
                x = rect.x0
            state["page"].insert_text((x, cur_y), ln, fontname=fontname, fontsize=fontsize, color=color)
            cur_y += line_h

    def section_heading(title: str, min_content_h: float = 40.0):
        ensure_space(32.0 + min_content_h)
        state["y"] += 6.0
        page = state["page"]
        page.insert_text((MARGIN, state["y"] + 12.0), title, fontname="hebo", fontsize=11.5, color=C_BLUE)
        page.draw_line((MARGIN, state["y"] + 17.0), (PAGE_W - MARGIN, state["y"] + 17.0), color=C_BORDER, width=1.1)
        state["y"] += 24.0

    def draw_table(headers: list[tuple[str, float]], rows: list[list[dict[str, Any]]]):
        """Draw a paginated table where each row measures height first and never splits across pages."""
        pad_x = 6.0
        pad_y = 5.0
        fs = 8.2
        header_h = 20.0

        def render_header():
            page = state["page"]
            x = MARGIN
            y0 = state["y"]
            row_rect = fitz.Rect(MARGIN, y0, MARGIN + CONTENT_W, y0 + header_h)
            page.draw_rect(row_rect, color=C_BORDER, fill=C_TH_BG, width=0.6)
            for label, col_w in headers:
                cell_rect = fitz.Rect(x + pad_x, y0 + 4.0, x + col_w - pad_x, y0 + header_h - 2.0)
                draw_wrapped(cell_rect, label, bold=True, fontsize=8.2, color=C_NAVY)
                x += col_w
                if x < MARGIN + CONTENT_W - 1.0:
                    page.draw_line((x, y0), (x, y0 + header_h), color=C_BORDER, width=0.5)
            state["y"] = y0 + header_h

        ensure_space(header_h + 24.0)
        render_header()

        for row in rows:
            # Measure max cell height
            cell_heights = []
            for idx, cell in enumerate(row):
                col_w = headers[idx][1] - 2 * pad_x
                txt = str(cell.get("text") or "")
                sub = str(cell.get("sub") or "")
                h = _text_block_h(font_bold if cell.get("bold") else font_reg, txt, col_w, fs)
                if sub:
                    h += 2.0 + _text_block_h(font_reg, sub, col_w, 7.8)
                cell_heights.append(h + 2 * pad_y)
            row_h = max(20.0, max(cell_heights))

            if state["y"] + row_h > BOTTOM_Y:
                new_page(with_running_header=True)
                render_header()

            page = state["page"]
            y0 = state["y"]
            # Row background + border
            page.draw_rect(fitz.Rect(MARGIN, y0, MARGIN + CONTENT_W, y0 + row_h), color=C_BORDER, fill=C_WHITE, width=0.5)
            x = MARGIN
            for idx, cell in enumerate(row):
                col_w = headers[idx][1]
                cell_rect = fitz.Rect(x, y0, x + col_w, y0 + row_h)
                if cell.get("fill"):
                    page.draw_rect(cell_rect, color=C_BORDER, fill=cell["fill"], width=0.5)
                inner = fitz.Rect(x + pad_x, y0 + pad_y, x + col_w - pad_x, y0 + row_h - pad_y)
                txt = str(cell.get("text") or "")
                sub = str(cell.get("sub") or "")
                txt_h = _text_block_h(font_bold if cell.get("bold") else font_reg, txt, inner.width, fs)
                draw_wrapped(
                    fitz.Rect(inner.x0, inner.y0, inner.x1, inner.y0 + txt_h + 2.0),
                    txt,
                    bold=bool(cell.get("bold")),
                    fontsize=fs,
                    color=cell.get("color", C_TEXT),
                    align=cell.get("align", fitz.TEXT_ALIGN_LEFT),
                )
                if sub:
                    sub_rect = fitz.Rect(inner.x0, inner.y0 + txt_h + 2.0, inner.x1, inner.y1)
                    draw_wrapped(sub_rect, sub, bold=False, fontsize=7.8, color=C_MUTED)
                x += col_w
                if x < MARGIN + CONTENT_W - 1.0:
                    page.draw_line((x, y0), (x, y0 + row_h), color=C_BORDER, width=0.5)
            state["y"] = y0 + row_h
        state["y"] += 6.0

    # ── Page 1 Header Banner ─────────────────────────────────────────────────
    new_page(with_running_header=False)
    page = state["page"]
    summary_h = _text_block_h(font_reg, summary, CONTENT_W - 24.0, 9.2)
    banner_h = max(92.0, 74.0 + summary_h)
    banner_rect = fitz.Rect(MARGIN, state["y"], PAGE_W - MARGIN, state["y"] + banner_h)
    page.draw_rect(banner_rect, color=C_BORDER, fill=C_HEADER_BG, width=0.9)

    # Left title + meta
    page.insert_text((MARGIN + 12.0, state["y"] + 16.0), "TRACEX · AI-BASED FAKE IDENTITY & DOCUMENT SCREENING", fontname="hebo", fontsize=7.5, color=C_BLUE)
    page.insert_text((MARGIN + 12.0, state["y"] + 34.0), "Screening Assessment Report", fontname="hebo", fontsize=15.5, color=C_NAVY)
    meta_str = f"Report ID: #{screening_id}   |   Date: {created_at}   |   Declared: {declared}"
    draw_wrapped(fitz.Rect(MARGIN + 12.0, state["y"] + 40.0, PAGE_W - MARGIN - 134.0, state["y"] + 64.0), meta_str, fontsize=8.0, color=C_MUTED)

    # Right Verdict Box
    vbox = fitz.Rect(PAGE_W - MARGIN - 122.0, state["y"] + 10.0, PAGE_W - MARGIN - 10.0, state["y"] + 66.0)
    page.draw_rect(vbox, color=v_border, fill=v_bg, width=1.4)
    draw_wrapped(fitz.Rect(vbox.x0 + 4, vbox.y0 + 5, vbox.x1 - 4, vbox.y0 + 18), verdict.upper(), bold=True, fontsize=9.0, color=v_fg, align=fitz.TEXT_ALIGN_CENTER)
    draw_wrapped(fitz.Rect(vbox.x0 + 4, vbox.y0 + 19, vbox.x1 - 4, vbox.y0 + 42), f"{score}/100", bold=True, fontsize=15.0, color=v_fg, align=fitz.TEXT_ALIGN_CENTER)
    draw_wrapped(fitz.Rect(vbox.x0 + 4, vbox.y0 + 42, vbox.x1 - 4, vbox.y0 + 54), "RISK SCORE", bold=True, fontsize=6.8, color=v_fg, align=fitz.TEXT_ALIGN_CENTER)

    draw_wrapped(fitz.Rect(MARGIN + 12.0, state["y"] + 68.0, PAGE_W - MARGIN - 12.0, state["y"] + banner_h - 6.0), summary, fontsize=9.2, color=C_NAVY)
    state["y"] += banner_h + 8.0

    # ── Section 1: Verdict Explanation ───────────────────────────────────────
    reasons_detailed = report.get("risk_reasons_detailed") or []
    section_heading(f"1. Verdict Explanation ({len(reasons_detailed)} Flag{'s' if len(reasons_detailed) != 1 else ''})")
    if reasons_detailed:
        reason_rows = []
        for r in reasons_detailed:
            sev = str(r.get("severity") or "medium").upper()
            pts = str(r.get("points") or "")
            sev_fill = (0.996, 0.89, 0.89) if sev == "HIGH" else (0.996, 0.95, 0.78)
            sev_col = (0.60, 0.11, 0.11) if sev == "HIGH" else (0.57, 0.25, 0.05)
            reason_rows.append([
                {"text": f"{sev} {pts}".strip(), "bold": True, "color": sev_col, "fill": sev_fill, "align": fitz.TEXT_ALIGN_CENTER},
                {"text": str(r.get("document") or ""), "bold": True},
                {"text": str(r.get("title") or ""), "sub": str(r.get("explanation") or ""), "bold": True},
            ])
        draw_table([("Severity", 78.0), ("Source", 125.0), ("Reason & Evidence", CONTENT_W - 203.0)], reason_rows)
    else:
        ok_txt = (report.get("risk_reasons") or ["All automated checks passed with zero anomaly flags."])[0]
        ok_h = _text_block_h(font_reg, ok_txt, CONTENT_W - 20.0, 8.8) + 14.0
        ensure_space(ok_h + 6.0)
        box = fitz.Rect(MARGIN, state["y"], PAGE_W - MARGIN, state["y"] + ok_h)
        state["page"].draw_rect(box, color=(0.06, 0.72, 0.51), fill=(0.92, 0.99, 0.96), width=0.8)
        draw_wrapped(fitz.Rect(box.x0 + 10.0, box.y0 + 7.0, box.x1 - 10.0, box.y1 - 5.0), f"All Clear: {ok_txt}", fontsize=8.8, color=(0.02, 0.37, 0.27))
        state["y"] += ok_h + 8.0

    g_notice = report.get("genuine_id_notice")
    if g_notice:
        gn_title = f"[{g_notice.get('badge', 'GENUINE ID')}] {g_notice.get('title', '')}"
        gn_detail = str(g_notice.get("detail") or "")
        gn_h = _text_block_h(font_bold, gn_title, CONTENT_W - 20.0, 9.0) + _text_block_h(font_reg, gn_detail, CONTENT_W - 20.0, 8.2) + 18.0
        ensure_space(gn_h + 8.0)
        gbox = fitz.Rect(MARGIN, state["y"], PAGE_W - MARGIN, state["y"] + gn_h)
        state["page"].draw_rect(gbox, color=(0.06, 0.72, 0.51), fill=(0.92, 0.99, 0.96), width=0.9)
        th = _text_block_h(font_bold, gn_title, CONTENT_W - 20.0, 9.0)
        draw_wrapped(fitz.Rect(gbox.x0 + 10.0, gbox.y0 + 7.0, gbox.x1 - 10.0, gbox.y0 + 7.0 + th + 2.0), gn_title, bold=True, fontsize=9.0, color=(0.02, 0.37, 0.27))
        draw_wrapped(fitz.Rect(gbox.x0 + 10.0, gbox.y0 + 9.0 + th, gbox.x1 - 10.0, gbox.y1 - 5.0), gn_detail, fontsize=8.2, color=(0.06, 0.28, 0.20))
        state["y"] += gn_h + 8.0

    # ── Section 2: Analyzed Documents ────────────────────────────────────────
    documents = report.get("documents") or []
    section_heading(f"2. Analyzed Documents ({len(documents)})", min_content_h=145.0)
    for idx, item in enumerate(documents, start=1):
        slot = str(item.get("slot_label") or f"Document {idx}")
        fname = str(item.get("filename") or "")
        dtype = str(item.get("document_type") or "Unknown")
        conf = int(round(float(item.get("type_confidence") or 0) * 100))
        ocr_status = str(item.get("ocr_status") or "unknown")

        crop_info = _decode_image_bytes(item.get("cropped_preview") or item.get("document_preview"))
        face_info = _decode_image_bytes(item.get("face_preview"))

        # Keep title + image block together on the same page
        img_block_h = 0.0
        crop_w = crop_h = 0.0
        if crop_info:
            _, iw, ih = crop_info
            max_w, max_h = 220.0, 132.0
            scale = min(max_w / iw, max_h / ih, 1.0)
            crop_w, crop_h = iw * scale, ih * scale
            img_block_h = max(img_block_h, crop_h + 18.0)
        if face_info:
            img_block_h = max(img_block_h, 96.0)

        ensure_space(38.0 + img_block_h)
        page = state["page"]
        page.insert_text((MARGIN, state["y"] + 12.0), f"{slot}: {fname}", fontname="hebo", fontsize=10.5, color=C_NAVY)
        page.insert_text((MARGIN, state["y"] + 25.0), f"Detected Type: {dtype} ({conf}%)   |   OCR Status: {ocr_status}", fontname="helv", fontsize=8.3, color=C_MUTED)
        state["y"] += 32.0

        if crop_info or face_info:
            page = state["page"]
            x_cur = MARGIN
            if crop_info:
                raw, _, _ = crop_info
                page.insert_text((x_cur, state["y"] + 8.0), "Processed Document View", fontname="hebo", fontsize=7.5, color=C_MUTED)
                img_rect = fitz.Rect(x_cur, state["y"] + 12.0, x_cur + crop_w, state["y"] + 12.0 + crop_h)
                page.draw_rect(img_rect, color=C_BORDER, width=0.6)
                page.insert_image(img_rect, stream=raw, keep_proportion=True)
                x_cur += crop_w + 18.0
            if face_info:
                raw_f, _, _ = face_info
                page.insert_text((x_cur, state["y"] + 8.0), "Extracted Portrait Face", fontname="hebo", fontsize=7.5, color=C_MUTED)
                f_rect = fitz.Rect(x_cur, state["y"] + 12.0, x_cur + 76.0, state["y"] + 88.0)
                page.draw_rect(f_rect, color=C_BORDER, width=0.6)
                page.insert_image(f_rect, stream=raw_f, keep_proportion=True)
            state["y"] += img_block_h + 6.0

        fields = item.get("extracted_fields") or {}
        if fields:
            f_rows = [[{"text": fk.replace("_", " ").title(), "bold": True}, {"text": str(fv)}] for fk, fv in fields.items()]
            draw_table([("Extracted Field", 160.0), ("Value", CONTENT_W - 160.0)], f_rows)
        else:
            ensure_space(18.0)
            state["page"].insert_text((MARGIN, state["y"] + 10.0), "No structured identity fields extracted from this image.", fontname="helv", fontsize=8.2, color=C_MUTED)
            state["y"] += 18.0

        validations = item.get("field_validation") or []
        if validations:
            v_rows = []
            for v in validations:
                vstat = str(v.get("status") or "")
                vcol = (0.02, 0.37, 0.27) if vstat == "format_valid" else (0.57, 0.25, 0.05)
                v_rows.append([
                    {"text": str(v.get("field") or "").replace("_", " ").title(), "bold": True},
                    {"text": vstat.replace("_", " ").upper(), "bold": True, "color": vcol},
                    {"text": str(v.get("detail") or "")},
                ])
            draw_table([("Validation Check", 130.0), ("Status", 95.0), ("Detail", CONTENT_W - 225.0)], v_rows)

        font_info = item.get("font_analysis") or {}
        qr_info = item.get("qr_verification") or {}
        mod_rows = [
            [{"text": "Font Consistency", "bold": True}, {"text": f"{str(font_info.get('status', 'not_checked')).upper()} — {font_info.get('summary', 'N/A')}"}],
        ]
        for fitem in item.get("findings") or []:
            mod_rows.append([{"text": str(fitem.get("title") or ""), "bold": True}, {"text": str(fitem.get("detail") or "")}])
        if qr_info:
            qr_status = str(qr_info.get("status") or "not_detected").replace("_", " ").upper()
            mod_rows.append([{"text": "QR & Online Check", "bold": True}, {"text": f"{qr_status} — {qr_info.get('detail', '')}"}])
        draw_table([("Forensic / Module Check", 160.0), ("Outcome", CONTENT_W - 160.0)], mod_rows)

    # ── Section 3: Cross-Document, History & Selfie Analysis ─────────────────
    section_heading("3. Cross-Document, History & Selfie Analysis")
    consistency = report.get("consistency_checks") or []
    if consistency:
        c_rows = []
        for citem in consistency:
            st = str(citem.get("status") or "")
            scol = (0.60, 0.11, 0.11) if st == "mismatch" else ((0.02, 0.37, 0.27) if st == "consistent" else C_MUTED)
            c_rows.append([
                {"text": str(citem.get("field") or "").replace("_", " ").title(), "bold": True},
                {"text": st.replace("_", " ").upper(), "bold": True, "color": scol},
                {"text": str(citem.get("detail") or "")},
            ])
        draw_table([("Cross-Document Field", 140.0), ("Status", 95.0), ("Finding", CONTENT_W - 235.0)], c_rows)

    hist = report.get("historical_comparisons") or []
    if hist:
        ensure_space(22.0)
        state["page"].insert_text(
            (MARGIN, state["y"] + 11.0),
            f"Matched against {len(hist)} previous upload(s) (out of {int(report.get('historical_document_count') or 0)} indexed):",
            fontname="helv",
            fontsize=8.5,
            color=C_TEXT,
        )
        state["y"] += 18.0
        h_rows = []
        for m in hist:
            fsim = f"Face {int(round(m['face_similarity'] * 100))}%" if m.get("face_similarity") is not None else "No face"
            vsim = f"Visual {int(round(float(m.get('visual_similarity') or 0) * 100))}%"
            diffs = ", ".join(
                f"{c['field']}: {c.get('previous') or '-'} -> {c.get('current') or '-'}"
                for c in (m.get("field_comparisons") or []) if c.get("status") == "changed"
            )
            ga = m.get("genuine_assessment") or {}
            ga_line = f"[{ga['tag']}] {ga['summary']}" if ga.get("tag") else ""
            detail_text = " | ".join(part for part in (diffs or "No field changes detected", ga_line) if part)
            h_rows.append([
                {"text": f"{m.get('filename')} vs {m.get('previous_filename')}", "sub": f"Record {str(m.get('previous_screening_id', ''))[:8]}"},
                {"text": str(m.get("status") or "").replace("_", " ").upper(), "sub": f"{fsim} · {vsim}", "bold": True},
                {"text": detail_text},
            ])
        draw_table([("Comparison", 155.0), ("Result", 125.0), ("Details", CONTENT_W - 280.0)], h_rows)

    face = report.get("face_comparison") or {}
    face_line = f"Live Selfie Check ({str(face.get('status', 'not_provided')).replace('_', ' ')}): {face.get('message', '')}"
    fh = _text_block_h(font_reg, face_line, CONTENT_W, 8.5)
    ensure_space(fh + 8.0)
    draw_wrapped(fitz.Rect(MARGIN, state["y"], PAGE_W - MARGIN, state["y"] + fh + 4.0), face_line, fontsize=8.5, color=C_TEXT)
    state["y"] += fh + 10.0

    # Stamp clean footer on every page
    total_pages = len(doc)
    for p_idx, p in enumerate(doc, start=1):
        p.draw_line((MARGIN, PAGE_H - 30.0), (PAGE_W - MARGIN, PAGE_H - 30.0), color=C_BORDER, width=0.6)
        p.insert_text(
            (MARGIN, PAGE_H - 18.0),
            "TraceX · AI-Based Fake Identity & Document Screening System (Academic Research Prototype)",
            fontname="helv",
            fontsize=7.5,
            color=C_MUTED,
        )
        page_label = f"Page {p_idx} of {total_pages}"
        pw = font_reg.text_length(page_label, fontsize=7.5)
        p.insert_text((PAGE_W - MARGIN - pw, PAGE_H - 18.0), page_label, fontname="helv", fontsize=7.5, color=C_MUTED)

    return doc.tobytes(deflate=True)
