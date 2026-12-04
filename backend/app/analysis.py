from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import statistics
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

from app.doc_specs import DOCUMENT_TYPOGRAPHY_SPECS, parse_and_validate_mrz, validate_document_specs

try:
    import pymupdf as fitz
except ImportError:
    fitz = None
try:
    from PIL import Image, ImageChops, ImageOps, ImageStat, ExifTags
except ImportError:
    Image = ImageChops = ImageOps = ImageStat = ExifTags = None
try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None
try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

_ocr_engine = None
_yunet_detector = None
_sface_recognizer = None
MAX_PDF_PAGES = 3
MODELS_DIR = Path(__file__).resolve().parent / "models"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
DEVANAGARI_REC_PATH = MODELS_DIR / "devanagari_rec.onnx"
DEVANAGARI_DICT_PATH = MODELS_DIR / "devanagari_dict.txt"
SFACE_COSINE_MATCH = 0.363  # OpenCV Zoo SFace official verified match threshold


def _pick_bilingual_line(txt_en: str, conf_en: float, txt_hi: str, conf_hi: float) -> tuple[str, float]:
    """Select the cleaner recognition between multilingual Latin/CJK and Devanagari (Hindi+English) heads."""
    has_deva = bool(re.search(r"[\u0900-\u097f]", txt_hi))
    has_cjk_en = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", txt_en))
    if has_deva and conf_hi >= 0.55:
        return txt_hi, conf_hi
    if has_cjk_en and txt_hi.strip() and conf_hi >= 0.50:
        return txt_hi, conf_hi
    if "<" in txt_en and conf_en >= 0.55:
        return txt_en, conf_en
    if conf_hi >= conf_en + 0.02:
        return txt_hi, conf_hi
    if " " in txt_hi and " " not in txt_en and conf_hi >= conf_en - 0.05:
        return txt_hi, conf_hi
    return (txt_en, conf_en) if conf_en >= conf_hi else (txt_hi, conf_hi)


class _BilingualOCR:
    """Runs a single text-box detection pass and arbitrates between English and Hindi/Devanagari recognizers."""

    def __init__(self, primary: Any, hindi: Any | None):
        self.primary = primary
        self.hindi = hindi

    def __call__(self, img_content: Any, **kwargs) -> tuple[Any, Any]:
        if self.hindi is None:
            return self.primary(img_content, **kwargs)
        try:
            img = self.primary.load_img(img_content)
            raw_h, raw_w = img.shape[:2]
            img, ratio_h, ratio_w = self.primary.preprocess(img)
            op_record: dict[str, Any] = {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
            img, op_record = self.primary.maybe_add_letterbox(img, op_record)
            dt_boxes, det_elapse = self.primary.auto_text_det(img)
            if dt_boxes is None:
                return None, None
            crops = self.primary.get_crop_img_list(img, dt_boxes)
            cls_res, cls_elapse = None, 0.0
            if self.primary.use_cls:
                crops, cls_res, cls_elapse = self.primary.text_cls(crops)
            rec_en, el_en = self.primary.text_rec(crops)
            rec_hi, el_hi = self.hindi.text_rec(crops)
            merged_rec = []
            for idx, (txt_en, conf_en) in enumerate(rec_en):
                txt_hi, conf_hi = rec_hi[idx] if idx < len(rec_hi) else ("", 0.0)
                merged_rec.append(_pick_bilingual_line(str(txt_en), float(conf_en), str(txt_hi), float(conf_hi)))
            origin_boxes = self.primary._get_origin_points(dt_boxes, op_record, raw_h, raw_w)
            return self.primary.get_final_res(origin_boxes, cls_res, merged_rec, det_elapse, cls_elapse, el_en + el_hi)
        except Exception:
            return self.primary(img_content, **kwargs)


def _get_ocr():
    global _ocr_engine
    if RapidOCR is None:
        return None
    if _ocr_engine is None:
        primary = RapidOCR()
        hindi = None
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            hi_urls = {
                DEVANAGARI_REC_PATH: "https://huggingface.co/xberg-io/paddleocr-onnx-models/resolve/main/rec/devanagari/model.onnx",
                DEVANAGARI_DICT_PATH: "https://huggingface.co/xberg-io/paddleocr-onnx-models/resolve/main/rec/devanagari/dict.txt",
            }
            for target_path, url in hi_urls.items():
                if not target_path.exists() or target_path.stat().st_size < 100:
                    req = urllib.request.Request(url, headers={"User-Agent": "TraceX/1.0"})
                    target_path.write_bytes(urllib.request.urlopen(req, timeout=20).read())
            if DEVANAGARI_REC_PATH.exists() and DEVANAGARI_DICT_PATH.exists():
                hindi = RapidOCR(rec_model_path=str(DEVANAGARI_REC_PATH), rec_keys_path=str(DEVANAGARI_DICT_PATH))
        except Exception:
            hindi = None
        _ocr_engine = _BilingualOCR(primary, hindi) if hindi is not None else primary
    return _ocr_engine


def _get_face_models():
    """Load OpenCV YuNet face detector and SFace 128-D recognizer lazily."""
    global _yunet_detector, _sface_recognizer
    if cv2 is None or not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
        return None, None
    if _yunet_detector is not None and _sface_recognizer is not None:
        return _yunet_detector, _sface_recognizer
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_urls = {
            YUNET_MODEL_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            SFACE_MODEL_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        }
        for target_path, url in model_urls.items():
            if not target_path.exists() or target_path.stat().st_size < 10_000:
                urllib.request.urlretrieve(url, str(target_path))
        _yunet_detector = cv2.FaceDetectorYN.create(str(YUNET_MODEL_PATH), "", (320, 320), 0.52, 0.3, 5000)
        _sface_recognizer = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
        return _yunet_detector, _sface_recognizer
    except Exception:
        return None, None


def _detect_primary_face_yunet(bgr: Any):
    """Detect primary face + 5 landmarks in BGR image using YuNet, returning full-res row or None."""
    detector, _ = _get_face_models()
    if detector is None or np is None or bgr is None or bgr.size == 0:
        return None
    try:
        h, w = bgr.shape[:2]
        if h < 24 or w < 24:
            return None
        scale = min(1.0, 1280.0 / max(h, w))
        if scale < 1.0:
            det_w, det_h = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            det_img = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = w, h
            det_img = bgr
        detector.setInputSize((det_w, det_h))
        _, faces = detector.detect(det_img)
        if faces is None or len(faces) == 0:
            return None
        img_area = max(1.0, float(w * h))
        candidates = []
        for row in faces:
            scaled = row.copy()
            if scale < 1.0:
                scaled[:14] = scaled[:14] / scale
            fw, fh, fscore = float(scaled[2]), float(scaled[3]), float(scaled[14])
            if fscore >= 0.52 and fw >= 18 and fh >= 18:
                candidates.append(scaled)
        if not candidates:
            return None
        portrait_sized = [f for f in candidates if (float(f[2]) * float(f[3])) / img_area <= 0.55]
        pool = portrait_sized or candidates
        return max(pool, key=lambda f: float(f[2]) * float(f[3]) * (float(f[14]) ** 2))
    except Exception:
        return None


def _is_face_upright(face_row: Any) -> bool:
    """Use YuNet's 5 landmarks (eyes above mouth, horizontal eye span > vertical tilt) to verify upright orientation."""
    try:
        dx_eyes = abs(float(face_row[6]) - float(face_row[4]))
        dy_eyes = abs(float(face_row[7]) - float(face_row[5]))
        eye_y = (float(face_row[5]) + float(face_row[7])) * 0.5
        mouth_y = (float(face_row[11]) + float(face_row[13])) * 0.5
        return dx_eyes > dy_eyes * 1.15 and mouth_y > eye_y + dx_eyes * 0.25
    except Exception:
        return True


def _render_pages(content: bytes, suffix: str) -> list[Any]:
    if Image is None:
        return []
    if suffix == ".pdf":
        if fitz is None:
            return []
        doc = fitz.open(stream=content, filetype="pdf")
        pages = []
        for page in doc[:MAX_PDF_PAGES]:
            pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
            pages.append(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
        return pages
    image = Image.open(io.BytesIO(content))
    if ImageOps is not None:
        image = ImageOps.exif_transpose(image)
    # Resize oversized camera uploads so preprocessing and forensics stay responsive.
    max_dim = 2200
    if max(image.size) > max_dim:
        image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return [image.convert("RGB")]


def _enhance_for_ocr(page: Any) -> Any:
    """Apply lightweight OpenCV denoising and CLAHE contrast enhancement for OCR."""
    if cv2 is None or np is None or Image is None:
        return page
    try:
        rgb = np.asarray(page.convert("RGB"))
        h, w = rgb.shape[:2]
        if max(h, w) < 900:
            scale = 900.0 / max(1, max(h, w))
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_chan)
        merged = cv2.merge((cl, a_chan, b_chan))
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 4, 4, 7, 21)
        return Image.fromarray(enhanced)
    except Exception:
        return page


def _order_quad_points(points: Any) -> Any:
    rect = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    deltas = np.diff(points, axis=1).reshape(-1)
    rect[0] = points[np.argmin(sums)]
    rect[2] = points[np.argmax(sums)]
    rect[1] = points[np.argmin(deltas)]
    rect[3] = points[np.argmax(deltas)]
    return rect


def _warp_quad(rgb: Any, points: Any, width: int, height: int) -> tuple[Any, dict[str, Any]] | None:
    rect = _order_quad_points(points)
    top_width = np.linalg.norm(rect[1] - rect[0])
    bottom_width = np.linalg.norm(rect[2] - rect[3])
    right_height = np.linalg.norm(rect[2] - rect[1])
    left_height = np.linalg.norm(rect[3] - rect[0])
    crop_width = max(1, int(max(top_width, bottom_width)))
    crop_height = max(1, int(max(right_height, left_height)))
    ratio = crop_width / crop_height
    if not 0.30 <= ratio <= 3.3:
        return None
    target = np.array([[0, 0], [crop_width - 1, 0], [crop_width - 1, crop_height - 1], [0, crop_height - 1]], dtype="float32")
    transform = cv2.getPerspectiveTransform(rect, target)
    cropped = cv2.warpPerspective(rgb, transform, (crop_width, crop_height))
    normalized = [{"x": round(float(x) / width, 4), "y": round(float(y) / height, 4)} for x, y in rect]
    return Image.fromarray(cropped), {"detected": True, "points": normalized}


def _detect_and_crop_document(page: Any) -> tuple[Any, dict[str, Any]]:
    """Perspective-crop a likely document quadrilateral (vertical or horizontal), falling back to full page."""
    if cv2 is None or np is None or Image is None:
        return page, {"detected": False, "points": []}
    try:
        rgb = np.asarray(page.convert("RGB"))
        height, width = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Pass 1: crisp Canny + light 3x3 dilation (preserves separation between card and fingers)
        edges_sharp = cv2.dilate(cv2.Canny(blurred, 45, 135), np.ones((3, 3), dtype=np.uint8), iterations=1)
        # Pass 2: slightly softer Canny + 5x5 closing (bridges broken edges on low-contrast surfaces)
        edges_closed = cv2.morphologyEx(cv2.Canny(blurred, 35, 115), cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=2)

        for edge_map in (edges_sharp, edges_closed):
            contours = cv2.findContours(edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:40]
            for contour in contours:
                area_ratio = cv2.contourArea(contour) / max(1, width * height)
                if area_ratio < 0.12 or area_ratio > 0.96:
                    continue
                perimeter = cv2.arcLength(contour, True)
                for eps in (0.02, 0.03, 0.04):
                    polygon = cv2.approxPolyDP(contour, eps * perimeter, True)
                    if len(polygon) == 4 and cv2.isContourConvex(polygon):
                        warped = _warp_quad(rgb, polygon.reshape(4, 2).astype("float32"), width, height)
                        if warped is not None:
                            return warped

        # Pass 3: minAreaRect fallback for rounded-corner PVC cards
        contours = cv2.findContours(edges_sharp, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]
        for contour in contours:
            area = cv2.contourArea(contour)
            area_ratio = area / max(1, width * height)
            if area_ratio < 0.14 or area_ratio > 0.93:
                continue
            min_rect = cv2.minAreaRect(contour)
            rect_area = max(1.0, float(min_rect[1][0] * min_rect[1][1]))
            if area / rect_area < 0.78:
                continue
            box = cv2.boxPoints(min_rect).astype("float32")
            box[:, 0] = np.clip(box[:, 0], 0, width - 1)
            box[:, 1] = np.clip(box[:, 1], 0, height - 1)
            warped = _warp_quad(rgb, box, width, height)
            if warped is not None:
                return warped
    except Exception:
        pass
    return page, {"detected": False, "points": []}


def _score_ocr_orientation(output: Any) -> tuple[float, int, int]:
    """Return (weighted_text_score, horizontal_box_count, vertical_box_count)."""
    if not output:
        return 0.0, 0, 0
    score = 0.0
    horiz = 0
    vert = 0
    for item in output:
        try:
            pts = np.array(item[0], dtype=np.float32)
            txt = str(item[1]).strip()
            conf = float(item[2]) if len(item) > 2 else 1.0
            span_x = float(np.ptp(pts[:, 0]))
            span_y = float(np.ptp(pts[:, 1]))
            if span_x >= span_y * 1.25:
                horiz += 1
            elif span_y >= span_x * 1.25:
                vert += 1
            if len(txt) >= 2:
                score += len(txt) * conf
        except Exception:
            continue
    return score, horiz, vert


def _looks_upside_down(output: Any, img_h: int) -> bool:
    """Check if header anchors sit near the bottom or footer anchors sit near the top."""
    if not output or img_h <= 0:
        return False
    header_ys = []
    footer_ys = []
    for item in output:
        try:
            pts = np.array(item[0], dtype=np.float32)
            cy = float(np.mean(pts[:, 1])) / img_h
            txt = str(item[1]).lower()
            if re.search(r"government|uidai|income\s*tax|republic\s*of\s*india|driving\s*licen|भारत\s*सरकार|आयकर\s*विभाग|भारतीय\s*विशिष्ट", txt):
                header_ys.append(cy)
            elif re.search(r"\bvid\b|mera\s*aadhaa?r|मेरा\s*आधार|p<[a-z]{3}", txt):
                footer_ys.append(cy)
        except Exception:
            continue
    if header_ys and statistics.median(header_ys) > 0.58:
        return True
    if header_ys and footer_ys and statistics.median(footer_ys) < statistics.median(header_ys):
        return True
    return False


def _auto_orient_upright(page: Any) -> Any:
    """Detect rotated/sideways text on vertical photos and rotate the cropped card upright."""
    if RapidOCR is None or np is None or Image is None:
        return page
    try:
        engine = _get_ocr()
        if engine is None:
            return page
        output, _ = engine(np.array(page))
        base_score, horiz, vert = _score_ocr_orientation(output)

        # If text boxes are mostly vertical strips (DBNet on 90/270-deg rotated photo)
        # or if portrait image has weak horizontal text, compare 90 CCW and 270 CCW rotations.
        w, h = page.size
        needs_rot_check = (vert > horiz) or (h > w * 1.05 and horiz < 3)
        chosen = page
        chosen_out = output
        if needs_rot_check:
            best_key = (horiz, base_score)
            for op in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
                cand = page.transpose(op)
                cand_out, _ = engine(np.array(cand))
                c_score, c_horiz, _ = _score_ocr_orientation(cand_out)
                if (c_horiz, c_score) > best_key:
                    best_key = (c_horiz, c_score)
                    chosen = cand
                    chosen_out = cand_out
        elif output and base_score / max(1, len(output)) < 6.5:
            cand_180 = page.transpose(Image.Transpose.ROTATE_180)
            out_180, _ = engine(np.array(cand_180))
            s_180, h_180, _ = _score_ocr_orientation(out_180)
            if h_180 >= horiz and s_180 > base_score * 1.25:
                chosen = cand_180
                chosen_out = out_180

        if _looks_upside_down(chosen_out, chosen.size[1]):
            chosen = chosen.transpose(Image.Transpose.ROTATE_180)
        return chosen
    except Exception:
        pass
    return page


def _preview_data_url(page: Any) -> str | None:
    if Image is None:
        return None
    try:
        image = page.convert("RGB")
        image.thumbnail((1400, 1000))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=76, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return None


def _perceptual_hash(content: bytes, suffix: str) -> str | None:
    """Compact visual fingerprint for comparing a new upload with stored scans."""
    if Image is None:
        return None
    try:
        pages = _render_pages(content, suffix)
        if not pages:
            return None
        gray = pages[0].convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        if cv2 is not None and np is not None:
            coefficients = cv2.dct(np.asarray(gray, dtype=np.float32))[:8, :8].flatten()
            median = float(np.median(coefficients[1:]))
            bits = coefficients > median
        else:
            pixels = list(gray.resize((9, 8), Image.Resampling.LANCZOS).getdata())
            bits = [pixels[y * 9 + x] > pixels[y * 9 + x + 1] for y in range(8) for x in range(8)]
        value = 0
        for bit in bits:
            value = (value << 1) | int(bit)
        return f"{value:016x}"
    except Exception:
        return None


def _ocr_detections_to_lines(detections: Any) -> list[str]:
    """Rebuild visual text rows from OCR boxes before field parsing."""
    records: list[tuple[float, float, float, str]] = []
    for index, item in enumerate(detections or []):
        try:
            box, raw_text = item[0], str(item[1]).strip()
            if not raw_text:
                continue
            points = [(float(point[0]), float(point[1])) for point in box]
            left = min(point[0] for point in points)
            top = min(point[1] for point in points)
            bottom = max(point[1] for point in points)
            records.append(((top + bottom) / 2, left, max(1.0, bottom - top), raw_text))
        except (TypeError, ValueError, IndexError):
            try:
                raw_text = str(item[1]).strip()
            except (TypeError, ValueError, IndexError):
                continue
            if raw_text:
                records.append((float(index * 20), 0.0, 18.0, raw_text))
    records.sort(key=lambda record: (record[0], record[1]))
    rows: list[list[tuple[float, float, float, str]]] = []
    for record in records:
        center_y, _, line_height, _ = record
        row = next((candidate for candidate in reversed(rows) if abs(center_y - sum(word[0] for word in candidate) / len(candidate)) <= max(7.0, min(line_height, max(word[2] for word in candidate)) * 0.62)), None)
        if row is None:
            rows.append([record])
        else:
            row.append(record)
    return [" ".join(word[3] for word in sorted(row, key=lambda word: word[1])) for row in rows]


def _text_similarity(first: str, second: str) -> float:
    left = set(re.findall(r"[a-z0-9]+", first.casefold()))
    right = set(re.findall(r"[a-z0-9]+", second.casefold()))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _extract_fields(text: str, is_back_side: bool = False) -> dict[str, str]:
    fields: dict[str, str] = {}
    lines = [re.sub(r"\s+", " ", line).strip(" \t|:") for line in text.splitlines()]
    lines = [line for line in lines if line]
    normalized = " ".join(lines)
    back_only = is_back_side or (
        bool(re.search(r"\baddress\b|पता|1947|help@uidai", normalized, re.I))
        and not bool(re.search(r"\b(?:d\s*[o0xq]\s*[b8]|date\s+of\s+birth|yob|male|female|transgender)\b|जन्म|पुरुष|महिला", normalized, re.I))
    )
    patterns = {
        # OCR commonly reads the O in DOB as X or 0 on low-contrast cards (e.g. DXB), plus Hindi labels.
        "date_of_birth": r"(?:date\s+of\s+birth|birth\s+date|जन्म\s*(?:तिथि|तारीख|वर्ष)|d\s*[o0xq]\s*[b8]|yob)\s*[:\-/]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2}|(?:19|20)\d{2})",
        "expiry_date": r"(?:expiry|expires|valid\s+(?:until|till|upto)|date\s+of\s+expiry|समाप्ति\s*तिथि)\s*[:\-]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})",
        "address": r"\baddress\s*[:\-]?\s*(.+?)(?=\s+(?:date of birth|dob|nationality|gender|sex|document no|id no|passport no|expiry|valid until|vid)\b|$)",
        "nationality": r"\bnationality\s*[:\-]?\s*([A-Z][A-Za-z -]{2,30}?)(?=\s+(?:gender|sex|address|date of birth|dob|passport)\b|$)",
        "gender": r"\b(?:gender|sex)\s*[:\-]?\s*(male|female|transgender|other|m|f)\b",
        "document_number": r"\b(?:passport\s*(?:no|number)|(?:dl|licen[cs]e|document|identity|id)\s*(?:no|number))\s*[:#-]?\s*([A-Z0-9-]{5,20})",
        "virtual_id": r"\bvid\s*[:#-]?\s*(\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4})\b",
    }
    for field, pattern in patterns.items():
        match = re.search(pattern, normalized, re.I)
        if match:
            fields[field] = match.group(1).strip(" ,.-")

    # Fallback to Hindi address label when English 'Address:' is absent (pure Hindi cards)
    if "address" not in fields:
        hi_addr = re.search(r"पता\s*[:\-]?\s*(.+?)(?=\s+(?:जन्म|पुरुष|महिला|vid|\d{4}\s*\d{4}\s*\d{4})\b|$)", normalized)
        if hi_addr:
            fields["address"] = hi_addr.group(1).strip(" ,.-")

    # Many Indian IDs print MALE / FEMALE after a slash, or Hindi पुरुष / महिला.
    if "gender" not in fields:
        gender_match = re.search(r"(?:^|[\s/|])(MALE|FEMALE|TRANSGENDER)\b", normalized, re.I)
        if gender_match:
            fields["gender"] = gender_match.group(1).title()
        elif re.search(r"पुरुष", normalized):
            fields["gender"] = "Male"
        elif re.search(r"महिला", normalized):
            fields["gender"] = "Female"
        elif re.search(r"ट्रांसजेंडर", normalized):
            fields["gender"] = "Transgender"

    # PAN cards print a standard 10-character alphanumeric code ([A-Z]{5}[0-9]{4}[A-Z]).
    if "document_number" not in fields:
        pan_match = re.search(r"\b([A-Z]{5}\d{4}[A-Z])\b", normalized)
        if pan_match:
            fields["document_number"] = pan_match.group(1)

    # Indian Driving Licence Sarathi format: SS-RR-YYYYNNNNNNN
    if "document_number" not in fields:
        dl_match = re.search(r"\b([A-Z]{2}[-\s]?\d{2}[-\s]?(?:19|20)\d{2}\d{6,8})\b", normalized)
        if dl_match:
            fields["document_number"] = re.sub(r"[\s-]", "", dl_match.group(1))

    # Indian Passport number (1 letter + 7 digits) when passport context is present
    if "document_number" not in fields and re.search(r"passport|republic\s*of\s*india|p<[a-z]{3}", normalized, re.I):
        pass_match = re.search(r"\b([A-Z]\d{7})\b", normalized)
        if pass_match:
            fields["document_number"] = pass_match.group(1)

    # Father's name (common on PAN & Driving Licence)
    father_match = re.search(r"(?:father'?s?\s+name|पिता(?:\s+का\s+नाम)?)\s*[:\-]?\s*([A-Za-z\u0900-\u097f][A-Za-z\u0900-\u097f.'’\- ]{2,40}?)(?=\s+(?:date of birth|dob|जन्म|gender|sex|address|पता|permanent|pan)\b|$)", normalized, re.I)
    if father_match:
        fields["fathers_name"] = father_match.group(1).strip(" ,.-")

    # Aadhaar-style cards can print the 12-digit number without a field label.
    # Only use an isolated number when OCR also found national-ID context.
    if "document_number" not in fields and re.search(r"aadhaar|aadhar|uidai|government\s*of\s*india|\bvid\b|आधार|भारत\s*सरकार|विशिष्ट\s*पहचान", normalized, re.I):
        for line in lines:
            number = re.fullmatch(r"(?:\d[\s-]?){11}\d", line.strip())
            if number:
                fields["document_number"] = re.sub(r"[\s-]", "", line)
                break
        if "document_number" not in fields:
            no_vid = re.sub(r"\bvid\s*[:#-]?\s*(?:\d[\s-]?){12,18}", " ", normalized, flags=re.I)
            inline_num = re.search(r"(?<!\d)(\d{4}[\s-]?\d{4}[\s-]?\d{4})(?![\d\s-]*\d)", no_vid)
            if inline_num and inline_num.group(1).replace(" ", "").replace("-", "") != fields.get("virtual_id", "").replace(" ", "").replace("-", ""):
                fields["document_number"] = re.sub(r"[\s-]", "", inline_num.group(1))

    # Fall back to ICAO MRZ extraction if passport lines are present
    mrz_info = parse_and_validate_mrz(text)
    if mrz_info and mrz_info.get("fields"):
        for mk, mv in mrz_info["fields"].items():
            if mk in {"name", "document_number", "nationality", "gender"} and mk not in fields and mv:
                fields[mk] = mv

    # First prefer an explicitly labeled name, which works across common card layouts.
    for index, line in enumerate(lines):
        match = re.match(r"^(?:full\s+)?name\s*[:\-]?\s*(.*)$", line, re.I)
        if match:
            value = match.group(1).strip(" ,.-")
            if not value and index + 1 < len(lines):
                value = lines[index + 1]
            value = re.split(r"\b(?:dob|date of birth|birth date|gender|sex|address|nationality)\b", value, maxsplit=1, flags=re.I)[0].strip(" ,.-")
            if value:
                fields["name"] = value
                break

    # Many national ID cards print the holder's name without a "Name" label.
    # Use the surrounding ID-card anchors and neighboring DOB/gender rows to
    # distinguish a likely name from headings and other short OCR fragments.
    if "name" not in fields and not back_only:
        anchors = re.compile(r"government of india|aadhaar|aadhar|uidai|identity card|passport|date of birth|\bd\s*[o0xq]\s*[b8]\b|\bvid\b|\bmale\b|\bfemale\b|भारत\s*सरकार|आधार|जन्म\s*तिथि|पुरुष|महिला", re.I)
        identity_context = bool(anchors.search(normalized))
        excluded = re.compile(r"^(?:government|of|india|unique|identification|authority|aadhaar|aadhar|uidai|identity|card|passport|date|birth|dob|vid|male|female|sex|address|nationality|भारत|सरकार|आधार|पहचान|प्रमाण|नागरिकता|जन्म|तिथि|पुरुष|महिला|पता|मेरा|भारतीय|विशिष्ट|आयकर|विभाग|स्थायी|खाता|issued|valid|license|licence)$", re.I)
        date_line = next((i for i, line in enumerate(lines) if re.search(r"\b(?:d\s*[o0xq]\s*[b8]|date\s+of\s+birth|birth\s+date)\b|जन्म\s*(?:तिथि|वर्ष)", line, re.I)), len(lines))
        candidates: list[tuple[int, int, str]] = []
        if identity_context:
            for index, line in enumerate(lines):
                candidate = re.sub(r"^[^A-Za-z]+|[^A-Za-z.'’\- ]+$", "", line).strip()
                words = candidate.split()
                if not candidate or any(excluded.fullmatch(word.strip(".'’-")) for word in words):
                    continue
                compact_line = re.sub(r"[^a-z]", "", candidate.casefold())
                if compact_line in {"governmentofindia", "uniqueidentificationauthorityofindia", "uniqueidentificationauthority", "aadhaarcard", "identitycard", "passportcard"}:
                    continue
                if not re.fullmatch(r"[A-Za-z][A-Za-z.'’\-]*(?:\s+[A-Za-z][A-Za-z.'’\-]*){0,3}", candidate):
                    continue
                compact = candidate.replace(" ", "")
                camel_case_name = len(words) == 1 and len(compact) >= 7 and re.search(r"[a-z][A-Z]", compact)
                multiword_name = 2 <= len(words) <= 4 and all(len(word.strip(".'’-")) >= 2 for word in words)
                initialed_name = 2 <= len(words) <= 4 and len(words[0].strip(".'’-")) == 1 and all(len(word.strip(".'’-")) >= 2 for word in words[1:])
                uppercase_single_name = len(words) == 1 and len(compact) >= 7 and compact.isupper()
                if not (camel_case_name or multiword_name or initialed_name or uppercase_single_name):
                    continue
                score = 2 if multiword_name or initialed_name else 1
                if index < date_line:
                    distance = date_line - index
                    score += max(0, 5 - distance * 2)
                if index > 0 and re.search(r"government of india|aadhaar|aadhar|uidai", " ".join(lines[:index]), re.I):
                    score += 2
                if index + 1 < len(lines) and re.search(r"d\s*[o0xq]\s*[b8]|date of birth|birth date|male|female", lines[index + 1], re.I):
                    score += 4
                if len(candidate) > 48:
                    score -= 4
                candidates.append((score, index, candidate))
        if candidates:
            _, _, candidate = max(candidates, key=lambda item: (item[0], -item[1]))
            fields["name"] = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", candidate).strip()
        elif identity_context:
            # Pure-Hindi fallback when no English holder name appears
            for index, line in enumerate(lines):
                clean_hi = re.sub(r"^[^\u0900-\u097f]+|[^\u0900-\u097f ]+$", "", line).strip()
                hi_words = clean_hi.split()
                if 2 <= len(hi_words) <= 4 and not any(excluded.fullmatch(w) for w in hi_words) and index <= date_line:
                    fields["name"] = clean_hi
                    break
    return fields

def _document_type(text: str, suffix: str) -> tuple[str, float]:
    body = re.sub(r"\s+", " ", text.lower())
    rules = {
        "Aadhaar Card": [
            (r"\baadhaa?r\b", 3),
            (r"\buidai\b", 3),
            (r"government\s*of\s*india", 2),
            (r"\bvid\s*[:\-]?\s*\d{4}", 2),
            (r"\b\d{4}\s?\d{4}\s?\d{4}\b", 2),
            (r"आधार|भारत\s*सरकार|भारतीय\s*विशिष्ट|मेरा\s*आधार", 2),
        ],
        "PAN Card": [
            (r"income\s*tax\s*department", 3),
            (r"permanent\s*account\s*number", 3),
            (r"\b[a-z]{5}\d{4}[a-z]\b", 3),
            (r"govt\.?\s*of\s*india", 1),
            (r"आयकर\s*विभाग|स्थायी\s*खाता", 3),
        ],
        "Passport": [
            (r"\bpassport\b", 3),
            (r"passport\s*(?:no|number)", 2),
            (r"republic\s*of\s*india", 2),
            (r"p<[a-z]{3}", 3),
            (r"date of issue", 1),
            (r"पासपोर्ट|भारत\s*गणराज्य", 2),
        ],
        "Driving Licence": [
            (r"driver.?s?\s*licen[cs]e", 3),
            (r"driving\s*licen[cs]e", 3),
            (r"licen[cs]e\s*(?:no|number)", 2),
            (r"\btransport\b", 1),
            (r"\bdl\s*no\b", 2),
            (r"\b[a-z]{2}\d{2}(?:19|20)\d{2}\d{6,8}\b", 3),
            (r"ड्राइविंग\s*लाइसेंस|परिवहन", 2),
        ],
        "Identity card": [
            (r"identity\s*card", 2),
            (r"national\s*identity", 2),
            (r"\bid\s*card\b", 2),
            (r"पहचान\s*पत्र", 2),
        ],
    }
    scores = [(label, sum(weight for pattern, weight in patterns if re.search(pattern, body))) for label, patterns in rules.items()]
    best = max(scores, key=lambda item: item[1])
    if best[1] < 2:
        return ("PDF document" if suffix == ".pdf" else "Image document", 0.2)
    return best[0], round(min(0.98, 0.58 + best[1] * 0.08), 2)


def _is_back_side_document(slot_label: str, doc_type: str, text: str) -> bool:
    """Return True when an uploaded image represents a back side without a portrait photo."""
    if "back" in (slot_label or "").lower():
        return True
    body = (text or "").lower()
    if doc_type in {"Aadhaar Card", "Driving Licence", "Image document", "Identity card"}:
        has_back_cues = bool(re.search(r"\baddress\b|पता|1947|help@uidai|pin\s*[:\-]?\s*\d{6}|\bcov\b|class\s+of\s+vehicle", body))
        has_front_cues = bool(re.search(r"\b(dob|yob|year\s+of\s+birth|male|female|transgender)\b|जन्म\s*(?:तिथि|वर्ष)|पुरुष|महिला", body))
        if has_back_cues and not has_front_cues:
            return True
    return False


def _image_integrity(pages: list[Any], suffix: str, expect_portrait: bool = True) -> list[dict[str, str]]:
    if not pages or Image is None:
        return [{"severity": "info", "title": "Image analysis unavailable", "detail": "Install the image-analysis dependencies to inspect image structure."}]
    findings: list[dict[str, str]] = []
    if suffix.lower() in {".jpg", ".jpeg"}:
        image = pages[0].convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
        recompressed = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
        diff = ImageChops.difference(image, recompressed)
        score = statistics.mean(ImageStat.Stat(diff).mean)
        detail = f"JPEG error-level analysis (ELA) returned {score:.1f}/255. Normal editing or messaging recompression can cause variation."
        title = "JPEG recompression anomaly" if score > 12 else "No strong JPEG recompression anomaly"
        findings.append({"severity": "review" if score > 12 else "info", "title": title, "detail": detail})

        # Localized 4x4 ELA hotspot check (catches small pasted text/photo patches)
        if np is not None:
            try:
                diff_arr = np.asarray(diff, dtype=np.float32).mean(axis=2)
                eh, ew = diff_arr.shape
                if eh >= 64 and ew >= 64:
                    bh, bw = eh // 4, ew // 4
                    ela_blocks = [float(np.mean(diff_arr[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw])) for r in range(4) for c in range(4)]
                    med_ela = max(0.35, statistics.median(ela_blocks))
                    max_ela = max(ela_blocks)
                    if max_ela > med_ela * 3.4 and max_ela > 6.5:
                        findings.append({
                            "severity": "review",
                            "title": "Localized JPEG tampering / ELA hotspot detected",
                            "detail": f"One zone shows {max_ela:.1f}/255 ELA error vs {med_ela:.1f}/255 card median ({max_ela / med_ela:.1f}x), suggesting a locally edited or pasted region.",
                        })
            except Exception:
                pass

    if cv2 is not None and np is not None:
        try:
            rgb = np.asarray(pages[0].convert("RGB"))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            h, w = gray.shape
            if h >= 64 and w >= 64:
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                noise_map = np.abs(gray - blurred)
                block_stds = []
                rows, cols = 4, 4
                bh, bw = h // rows, w // cols
                for r in range(rows):
                    for c in range(cols):
                        patch = noise_map[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw]
                        block_stds.append(float(np.std(patch)))
                med = max(0.25, statistics.median(block_stds))
                ratio = max(block_stds) / med
                if ratio > 4.2:
                    findings.append({
                        "severity": "review",
                        "title": "Localized noise / sharpness inconsistency",
                        "detail": f"Block-level noise variance peaked at {ratio:.1f}x median across the document, which can indicate pasted text/photo regions or strong local glare.",
                    })
                else:
                    findings.append({
                        "severity": "info",
                        "title": "Consistent regional noise profile",
                        "detail": f"Block-level noise variance ratio is {ratio:.1f}x median across 16 zones; no strong localized splice anomaly detected.",
                    })

                # Portrait photo cut/paste seam check (only on front/identity sides expected to contain a portrait)
                if expect_portrait:
                    bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    face_row = _detect_primary_face_yunet(bgr_img)
                    chosen_box = None
                    if face_row is not None:
                        fx, fy, fw, fh = [int(round(v)) for v in face_row[:4]]
                        fx, fy = max(0, fx), max(0, fy)
                        fw, fh = min(w - fx, fw), min(h - fy, fh)
                        if fw >= 24 and fh >= 24:
                            chosen_box = (fx, fy, fw, fh)
                    else:
                        det = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
                        faces = det.detectMultiScale(gray.astype(np.uint8), 1.1, 5, minSize=(36, 36))
                        if len(faces):
                            img_area = max(1, h * w)
                            valid = [b for b in faces if (b[2] * b[3]) / img_area <= 0.45]
                            if valid:
                                chosen_box = tuple(int(v) for v in max(valid, key=lambda b: b[2] * b[3]))
                    if chosen_box is not None:
                        fx, fy, fw, fh = chosen_box
                        # Inspect noise inside face box vs surrounding margin outside face box
                        pad = max(8, int(min(fw, fh) * 0.25))
                        ox0, oy0 = max(0, fx - pad), max(0, fy - pad)
                        ox1, oy1 = min(w, fx + fw + pad), min(h, fy + fh + pad)
                        outer_mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
                        outer_mask[(fy - oy0):(fy + fh - oy0), (fx - ox0):(fx + fw - ox0)] = False
                        face_noise = float(np.std(noise_map[fy:fy + fh, fx:fx + fw]))
                        ring_vals = noise_map[oy0:oy1, ox0:ox1][outer_mask]
                        ring_noise = max(0.25, float(np.std(ring_vals))) if ring_vals.size else face_noise
                        seam_ratio = max(face_noise / ring_noise, ring_noise / max(0.25, face_noise))
                        if seam_ratio > 3.8 and abs(face_noise - ring_noise) > 4.0:
                            findings.append({
                                "severity": "review",
                                "title": "Portrait photo noise mismatch (possible photo replacement)",
                                "detail": f"Noise texture inside the portrait photo differs by {seam_ratio:.1f}x from the surrounding card surface, which can indicate a pasted photograph.",
                            })
        except Exception:
            pass

    if not findings:
        findings.append({"severity": "info", "title": "Basic integrity check complete", "detail": "Image structure inspected without anomalous flags."})
    return findings


def _metadata_scan(content: bytes, suffix: str) -> tuple[dict[str, str], list[dict[str, str]]]:
    metadata: dict[str, str] = {}
    if suffix == ".pdf" and fitz is not None:
        try:
            metadata = {str(key): str(value) for key, value in (fitz.open(stream=content, filetype="pdf").metadata or {}).items() if value}
        except Exception:
            metadata = {}
    elif Image is not None:
        try:
            image = Image.open(io.BytesIO(content))
            metadata = {str(key): str(value) for key, value in image.info.items() if isinstance(value, (str, int, float))}
            exif = image.getexif()
            for key, value in exif.items():
                metadata[str(ExifTags.TAGS.get(key, key))] = str(value)
        except Exception:
            metadata = {}
    text = " ".join(metadata.values()).lower()
    markers = ("stable diffusion", "midjourney", "dall-e", "dall·e", "firefly", "leonardo.ai", "generative fill", "ai generated", "generated by ai")
    found = [marker for marker in markers if marker in text]
    if found:
        findings = [{"severity": "review", "title": "Possible AI-generation metadata marker", "detail": f"Metadata contains: {', '.join(found)}. Metadata can be edited or removed and is not proof of how the document was made."}]
    else:
        findings = [{"severity": "info", "title": "No recognizable AI-generation metadata marker", "detail": "No known generator label was found in the available metadata. This check cannot detect all AI-generated or edited documents."}]
    summary = {"fields_present": list(metadata.keys())[:12], "ai_generator_markers": found}
    return summary, findings

def _extract_face_profile_from_page(page: Any, try_rotations: bool = False) -> dict[str, Any] | None:
    """Detect the primary portrait face on a page (YuNet + 128-D SFace neural embedding, with Haar fallback)."""
    if cv2 is None or np is None or Image is None:
        return None
    try:
        _, recognizer = _get_face_models()
        rotations = [None]
        if try_rotations:
            rotations.extend([Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180])

        # 1. Preferred deep neural pipeline: YuNet 5-landmark detection + SFace 128-D normalized embedding
        if recognizer is not None:
            best_hit = None
            for rot in rotations:
                cand_page = page if rot is None else page.transpose(rot)
                rgb = np.asarray(cand_page.convert("RGB"))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                face_row = _detect_primary_face_yunet(bgr)
                if face_row is None:
                    continue
                det_score = float(face_row[14])
                upright = _is_face_upright(face_row)
                cand_key = (1 if upright else 0, round(det_score, 4))
                if best_hit is None or cand_key > best_hit[0]:
                    best_hit = (cand_key, det_score, upright, cand_page, rgb, bgr, face_row)
                if rot is None and upright and det_score >= 0.82:
                    break
            if best_hit is None:
                return None
            _, det_score, upright, _, rgb, bgr, face_row = best_hit
            aligned = recognizer.alignCrop(bgr, face_row)
            feat = recognizer.feature(aligned).flatten().astype("float32")
            norm = float(np.linalg.norm(feat))
            if norm > 1e-8:
                feat = feat / norm
            x, y, w, h = [int(round(v)) for v in face_row[:4]]
            ih, iw = rgb.shape[:2]
            mx, my = max(2, int(w * 0.14)), max(2, int(h * 0.14))
            x0, y0 = max(0, x - mx), max(0, y - my)
            x1, y1 = min(iw, x + w + mx), min(ih, y + h + my)
            if x1 <= x0 or y1 <= y0:
                return None
            thumb = Image.fromarray(rgb[y0:y1, x0:x1]).resize((96, 96), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=82)
            preview = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            return {
                "model": "sface",
                "embedding": [round(float(v), 5) for v in feat],
                "det_score": round(det_score, 3),
                "upright": upright,
                "face_preview": preview,
            }

        # 2. Fallback heuristic descriptor if ONNX models could not be loaded
        detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
        rgb = np.asarray(page.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
        if len(faces) == 0:
            faces = detector.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(28, 28))
        if len(faces) == 0:
            return None
        img_area = max(1, rgb.shape[0] * rgb.shape[1])
        valid_faces = [box for box in faces if (box[2] * box[3]) / img_area <= 0.45]
        chosen = max(valid_faces or list(faces), key=lambda box: box[2] * box[3])
        x, y, w, h = [int(v) for v in chosen]
        crop_gray = cv2.resize(gray[y:y + h, x:x + w], (64, 64))
        hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9).compute(crop_gray).flatten().astype("float32")
        hog_norm = float(np.linalg.norm(hog))
        if hog_norm > 1e-8:
            hog = hog / hog_norm

        pad_x, pad_y = max(1, int(w * 0.15)), max(1, int(h * 0.15))
        inner_rgb = rgb[y + pad_y:y + h - pad_y, x + pad_x:x + w - pad_x]
        if inner_rgb.size == 0:
            inner_rgb = rgb[y:y + h, x:x + w]
        inner_lab = cv2.cvtColor(cv2.resize(inner_rgb, (48, 48)), cv2.COLOR_RGB2LAB)
        hist = cv2.calcHist([inner_lab], [1, 2], None, [8, 8], [0, 256, 0, 256]).flatten().astype("float32")
        hist_norm = float(np.linalg.norm(hist))
        if hist_norm > 1e-8:
            hist = hist / hist_norm

        patch = cv2.resize(crop_gray, (24, 24)).astype("float32").flatten()
        patch = patch - float(np.mean(patch))
        patch_norm = float(np.linalg.norm(patch))
        if patch_norm > 1e-8:
            patch = patch / patch_norm

        thumb = Image.fromarray(rgb[y:y + h, x:x + w]).resize((96, 96), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=80)
        preview = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "model": "hog",
            "hog": [round(float(v), 5) for v in hog],
            "hist": [round(float(v), 5) for v in hist],
            "patch": [round(float(v), 5) for v in patch],
            "face_preview": preview,
        }
    except Exception:
        return None


def _extract_face_profile(content: bytes, suffix: str) -> dict[str, Any] | None:
    pages = _render_pages(content, suffix)
    if not pages:
        return None
    cropped, region = _detect_and_crop_document(pages[0])
    target = _auto_orient_upright(cropped if region.get("detected") else pages[0])
    profile = _extract_face_profile_from_page(target, try_rotations=True)
    if profile is not None:
        return profile
    if region.get("detected"):
        return _extract_face_profile_from_page(pages[0], try_rotations=True)
    return None


def _reorient_preview_embedding(face_dict: dict[str, Any] | None) -> list[float] | None:
    """Re-extract an upright SFace embedding from a stored face_preview thumbnail (e.g. legacy sideways thumbnail)."""
    if Image is None or not face_dict:
        return None
    preview_url = face_dict.get("face_preview") or ""
    if "," not in preview_url or not preview_url.startswith("data:image/"):
        return None
    try:
        raw = base64.b64decode(preview_url.split(",", 1)[1])
        thumb = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = thumb.size
        side = max(160, int(max(w, h) * 1.65))
        canvas = Image.new("RGB", (side, side), (128, 128, 128))
        canvas.paste(thumb, ((side - w) // 2, (side - h) // 2))
        prof = _extract_face_profile_from_page(canvas, try_rotations=True)
        return prof.get("embedding") if prof else None
    except Exception:
        return None


def _calibrate_sface_cosine(cos: float) -> float:
    if cos <= 0.0:
        return 0.0
    if cos < SFACE_COSINE_MATCH:
        return round(0.62 * (cos / SFACE_COSINE_MATCH), 3)
    return round(min(0.999, 0.75 + 0.249 * min(1.0, (cos - SFACE_COSINE_MATCH) / 0.45)), 3)


def _compare_face_profiles(first: dict[str, Any] | None, second: dict[str, Any] | None) -> float | None:
    if not first or not second or np is None:
        return None
    try:
        emb_a = first.get("embedding")
        emb_b = second.get("embedding")
        if not emb_a and first.get("face_preview"):
            emb_a = _reorient_preview_embedding(first)
        if not emb_b and second.get("face_preview"):
            emb_b = _reorient_preview_embedding(second)
        if emb_a and emb_b:
            va = np.asarray(emb_a, dtype=np.float32)
            vb = np.asarray(emb_b, dtype=np.float32)
            if va.size == 0 or va.shape != vb.shape:
                return None
            best_cos = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8))
            if best_cos < SFACE_COSINE_MATCH:
                alt_b = _reorient_preview_embedding(second) if second.get("face_preview") else None
                if alt_b:
                    vb2 = np.asarray(alt_b, dtype=np.float32)
                    if vb2.shape == va.shape:
                        best_cos = max(best_cos, float(np.dot(va, vb2) / (np.linalg.norm(va) * np.linalg.norm(vb2) + 1e-8)))
                if best_cos < SFACE_COSINE_MATCH and first.get("face_preview"):
                    alt_a = _reorient_preview_embedding(first)
                    if alt_a:
                        va2 = np.asarray(alt_a, dtype=np.float32)
                        if va2.shape == vb.shape:
                            best_cos = max(best_cos, float(np.dot(va2, vb) / (np.linalg.norm(va2) * np.linalg.norm(vb) + 1e-8)))
            return _calibrate_sface_cosine(best_cos)

        hog_a = np.asarray(first.get("hog") or [], dtype=np.float32)
        hog_b = np.asarray(second.get("hog") or [], dtype=np.float32)
        if hog_a.size == 0 or hog_a.shape != hog_b.shape:
            return None
        hog_sim = float(np.dot(hog_a, hog_b) / (np.linalg.norm(hog_a) * np.linalg.norm(hog_b) + 1e-8))

        hist_a = np.asarray(first.get("hist") or [], dtype=np.float32)
        hist_b = np.asarray(second.get("hist") or [], dtype=np.float32)
        hist_sim = float(np.dot(hist_a, hist_b) / (np.linalg.norm(hist_a) * np.linalg.norm(hist_b) + 1e-8)) if hist_a.size and hist_a.shape == hist_b.shape else hog_sim

        patch_a = np.asarray(first.get("patch") or [], dtype=np.float32)
        patch_b = np.asarray(second.get("patch") or [], dtype=np.float32)
        patch_sim = max(0.0, float(np.dot(patch_a, patch_b) / (np.linalg.norm(patch_a) * np.linalg.norm(patch_b) + 1e-8))) if patch_a.size and patch_a.shape == patch_b.shape else hog_sim

        combined = 0.45 * hog_sim + 0.25 * hist_sim + 0.30 * patch_sim
        return round(max(0.0, min(1.0, combined)), 3)
    except Exception:
        return None


def _font_consistency_check(detections: Any, page: Any, doc_type: str = "") -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Inspect OCR text regions for stroke-width, font tilt, sharpness, contrast, and background patching anomalies."""
    spec = DOCUMENT_TYPOGRAPHY_SPECS.get(doc_type, {})
    expected_fonts = spec.get("official_fonts", "Uniform clean sans-serif typography")
    if cv2 is None or np is None or Image is None or not detections:
        return {"status": "not_checked", "expected_fonts": expected_fonts, "regions_analyzed": 0, "anomalies": [], "summary": "Insufficient OCR text boxes for font analysis."}, []
    try:
        rgb = np.asarray(page.convert("RGB"))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        img_h, img_w = gray.shape
        metrics = []
        for item in detections:
            try:
                box, raw_text = item[0], str(item[1]).strip()
                conf = float(item[2]) if len(item) > 2 else 1.0
                if len(raw_text) < 5 or conf < 0.72:
                    continue
                pts = np.array([[float(p[0]), float(p[1])] for p in box], dtype=np.float32)
                x0 = max(0, int(np.floor(np.min(pts[:, 0]))))
                y0 = max(0, int(np.floor(np.min(pts[:, 1]))))
                x1 = min(img_w, int(np.ceil(np.max(pts[:, 0]))))
                y1 = min(img_h, int(np.ceil(np.max(pts[:, 1]))))
                bw, bh = x1 - x0, y1 - y0
                if bw < 28 or bh < 10:
                    continue
                dx, dy = float(pts[1][0] - pts[0][0]), float(pts[1][1] - pts[0][1])
                angle = float(np.degrees(np.arctan2(dy, dx)))
                edge_w = float(np.linalg.norm(pts[1] - pts[0]))
                edge_h = float(np.linalg.norm(pts[3] - pts[0]))
                char_height = max(1.0, min(edge_w, edge_h))
                roi_gray = gray[y0:y1, x0:x1]
                # Otsu split inside box to measure ink darkness, background, and stroke width
                roi_u8 = np.clip(roi_gray, 0, 255).astype(np.uint8)
                _, mask = cv2.threshold(roi_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                fg_pixels = roi_gray[mask == 0]
                bg_pixels = roi_gray[mask == 255]
                if fg_pixels.size < 10 or bg_pixels.size < 10:
                    continue
                contrast = float(np.mean(bg_pixels) - np.mean(fg_pixels))
                sharpness = float(cv2.Laplacian(roi_gray, cv2.CV_32F).var())

                # Stroke-width estimate via Euclidean distance transform on foreground ink
                ink_mask = (mask == 0).astype(np.uint8)
                dist = cv2.distanceTransform(ink_mask, cv2.DIST_L2, 3)
                ink_dists = dist[dist > 0]
                stroke_ratio = (float(np.median(ink_dists)) * 2.0) / char_height if ink_dists.size else 0.1

                # Compare box background Lab color against a 6px surrounding halo
                hx0, hy0 = max(0, x0 - 6), max(0, y0 - 6)
                hx1, hy1 = min(img_w, x1 + 6), min(img_h, y1 + 6)
                halo_mask = np.ones((hy1 - hy0, hx1 - hx0), dtype=bool)
                halo_mask[(y0 - hy0):(y1 - hy0), (x0 - hx0):(x1 - hx0)] = False
                halo_lab = lab[hy0:hy1, hx0:hx1][halo_mask]
                roi_lab_bg = lab[y0:y1, x0:x1][mask == 255]
                patch_delta = float(np.linalg.norm(np.mean(roi_lab_bg, axis=0) - np.mean(halo_lab, axis=0))) if halo_lab.size and roi_lab_bg.size else 0.0

                metrics.append({
                    "text": raw_text[:40],
                    "angle": round(angle, 2),
                    "height": round(char_height, 1),
                    "contrast": round(contrast, 1),
                    "sharpness": round(sharpness, 1),
                    "stroke_ratio": round(stroke_ratio, 3),
                    "patch_delta": round(patch_delta, 1),
                })
            except Exception:
                continue

        if len(metrics) < 3:
            return {"status": "not_checked", "expected_fonts": expected_fonts, "regions_analyzed": len(metrics), "anomalies": [], "summary": "Too few multi-character text regions to compare font consistency."}, []

        med_angle = statistics.median(m["angle"] for m in metrics)
        med_sharp = max(10.0, statistics.median(m["sharpness"] for m in metrics))
        med_contrast = max(10.0, statistics.median(m["contrast"] for m in metrics))
        med_stroke_all = max(0.04, statistics.median(m["stroke_ratio"] for m in metrics))
        latin_strokes = [m["stroke_ratio"] for m in metrics if not re.search(r"[\u0900-\u097f]", m["text"])]
        deva_strokes = [m["stroke_ratio"] for m in metrics if re.search(r"[\u0900-\u097f]", m["text"])]
        med_stroke_latin = max(0.04, statistics.median(latin_strokes)) if len(latin_strokes) >= 2 else med_stroke_all
        med_stroke_deva = max(0.04, statistics.median(deva_strokes)) if len(deva_strokes) >= 2 else med_stroke_all
        med_stroke = med_stroke_all
        banner_pattern = re.compile(r"government|india|income\s*tax|unique|identification|republic|aadhaa?r|permanent\s*account|proof\s*of\s*identity|verification|offline\s*xml|भारत|सरकार|आधार|पहचान|नागरिकता|प्रमाण|आयकर|विभाग|पासपोर्ट|गणराज्य", re.I)
        vertical_stamp_pattern = re.compile(r"issued|download|generated|aadhaa?r\s*no", re.I)
        anomalies = []
        for m in metrics:
            reasons = []
            angle_diff = abs(m["angle"] - med_angle)
            is_perpendicular_stamp = abs(angle_diff - 90.0) <= 16.0 or (vertical_stamp_pattern.search(m["text"]) and angle_diff > 45.0)
            if angle_diff > 4.5 and not is_perpendicular_stamp:
                reasons.append(f"baseline tilt {m['angle']}° vs card median {med_angle:.1f}°")
            if m["patch_delta"] > 38.0 and not banner_pattern.search(m["text"]):
                reasons.append(f"background patch shift (ΔLab {m['patch_delta']})")
            if m["sharpness"] > med_sharp * 3.8 and m["contrast"] > med_contrast * 1.45:
                reasons.append(f"sharpness/ink contrast spike ({m['sharpness']:.0f} vs median {med_sharp:.0f})")
            script_med_stroke = med_stroke_deva if re.search(r"[\u0900-\u097f]", m["text"]) else med_stroke_latin
            if (m["stroke_ratio"] > script_med_stroke * 2.2 or m["stroke_ratio"] < script_med_stroke * 0.42) and not banner_pattern.search(m["text"]):
                reasons.append(f"stroke-weight outlier ({m['stroke_ratio']:.2f} vs median {script_med_stroke:.2f})")
            if reasons:
                anomalies.append({"text": m["text"], "reasons": reasons})

        if anomalies:
            flagged_preview = "; ".join(f"'{a['text']}' ({', '.join(a['reasons'])})" for a in anomalies[:3])
            summary = f"Detected typographic/background inconsistencies in {len(anomalies)} text region(s): {flagged_preview}. Expected spec: {expected_fonts}."
            findings = [{"severity": "review", "title": "Inconsistent font or text-region patching detected", "detail": summary}]
            status = "inconsistent"
        else:
            summary = f"Analyzed {len(metrics)} text lines (median tilt {med_angle:.1f}°, sharpness {med_sharp:.0f}, stroke ratio {med_stroke:.2f}); matches expected {expected_fonts} consistency."
            findings = [{"severity": "info", "title": "Font and text-region consistency normal", "detail": summary}]
            status = "consistent"

        return {
            "status": status,
            "expected_fonts": expected_fonts,
            "standard": spec.get("standard", "Standard ID-1"),
            "regions_analyzed": len(metrics),
            "median_angle_deg": round(med_angle, 2),
            "median_sharpness": round(med_sharp, 1),
            "median_stroke_ratio": round(med_stroke, 3),
            "anomalies": anomalies,
            "summary": summary,
        }, findings
    except Exception:
        return {"status": "not_checked", "expected_fonts": expected_fonts, "regions_analyzed": 0, "anomalies": [], "summary": "Font consistency check could not run."}, []


def _decode_aadhaar_secure_qr(payload: str) -> dict[str, str] | None:
    """Decode UIDAI Secure QR big-integer zlib payload if valid."""
    if not payload.isdigit() or len(payload) < 80:
        return None
    try:
        val = int(payload)
        raw_bytes = val.to_bytes((val.bit_length() + 7) // 8, "big")
        decompressed = None
        for offset in (0, 1, 2):
            try:
                decompressed = zlib.decompress(raw_bytes[offset:], 16 + zlib.MAX_WBITS)
                break
            except Exception:
                try:
                    decompressed = zlib.decompress(raw_bytes[offset:])
                    break
                except Exception:
                    continue
        if not decompressed:
            return None
        parts = decompressed.split(b"\xff")
        decoded = [p.decode("utf-8", errors="ignore").strip() for p in parts[:16]]
        # UIDAI Secure QR v2/v3 layout: [email_mobile_flag, ref_id, name, dob, gender, care_of, district, landmark, house, location, pincode, po, state, street, subdist, vtc]
        idx_offset = 1 if len(decoded) > 5 and decoded[0] in {"0", "1", "2", "3", "V2", "V3", "V4"} else 0
        if len(decoded) <= idx_offset + 3:
            return None
        ref_id = decoded[idx_offset]
        name = decoded[idx_offset + 1]
        dob = decoded[idx_offset + 2]
        gender = decoded[idx_offset + 3]
        addr_parts = [p for p in decoded[idx_offset + 4:idx_offset + 15] if p]
        fields = {}
        if ref_id:
            fields["reference_id"] = ref_id
        if name:
            fields["name"] = name
        if dob:
            fields["date_of_birth"] = dob
        if gender:
            fields["gender"] = {"M": "Male", "F": "Female", "T": "Transgender"}.get(gender.upper(), gender)
        if addr_parts:
            fields["address"] = ", ".join(addr_parts)
        return fields if fields else None
    except Exception:
        return None


def _verify_qr_online(url: str, extracted_fields: dict[str, str]) -> dict[str, Any]:
    """Fetch a QR verification URL over HTTPS/HTTP and compare returned content against extracted fields."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return {"attempted": False, "reachable": False, "status": "invalid_url", "detail": "QR payload is not a valid HTTP/HTTPS URL."}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TraceX-Document-Verifier/2.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            http_status = getattr(resp, "status", 200)
            final_url = resp.geturl()
            content_type = resp.headers.get("Content-Type", "")
            raw_body = resp.read(65536).decode("utf-8", errors="replace")
        title_match = re.search(r"<title[^>]*>(.*?)</title>", raw_body, re.I | re.S)
        page_title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else ""
        matched_fields = []
        mismatched_note = []
        body_lower = raw_body.casefold()
        for fkey in ("name", "date_of_birth", "document_number"):
            val = extracted_fields.get(fkey)
            if not val:
                continue
            if val.casefold() in body_lower:
                matched_fields.append(fkey)
            elif len(val) >= 4:
                mismatched_note.append(fkey)
        return {
            "attempted": True,
            "reachable": 200 <= http_status < 400,
            "url": url,
            "final_url": final_url,
            "http_status": http_status,
            "content_type": content_type,
            "page_title": page_title[:120],
            "matched_fields": matched_fields,
            "status": "verified_online" if matched_fields else "url_reachable",
            "detail": (
                f"Connected to {parsed.netloc} (HTTP {http_status}); matched {', '.join(matched_fields)} in online response."
                if matched_fields
                else f"Connected to {parsed.netloc} (HTTP {http_status}{f' · {page_title[:60]}' if page_title else ''})."
            ),
        }
    except urllib.error.HTTPError as exc:
        return {"attempted": True, "reachable": False, "url": url, "http_status": exc.code, "status": "http_error", "detail": f"Verification server {parsed.netloc} returned HTTP {exc.code}."}
    except Exception as exc:
        return {"attempted": True, "reachable": False, "url": url, "status": "connection_failed", "detail": f"Could not reach {parsed.netloc} over the internet ({str(exc)[:100]})."}


def _scan_and_verify_qr(pages: list[Any], ocr_pages: list[Any], extracted_fields: dict[str, str], doc_type: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Detect QR codes in uploaded images, decode structured/URL payloads, and verify online when possible."""
    if cv2 is None or np is None or not (ocr_pages or pages):
        return {"found": False, "status": "unavailable", "detail": "QR detection dependencies unavailable."}, []
    detector = cv2.QRCodeDetector()
    candidates = []
    for src in (ocr_pages[:1] + pages[:1]):
        rgb = np.asarray(src.convert("RGB"))
        candidates.append(rgb)
        h, w = rgb.shape[:2]
        # Also test upscaled right half / bottom-right crops where ID QR codes commonly sit
        if h >= 120 and w >= 120:
            right_half = rgb[:, w // 2:]
            candidates.append(cv2.resize(right_half, (right_half.shape[1] * 2, right_half.shape[0] * 2), interpolation=cv2.INTER_CUBIC))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            candidates.append(cv2.cvtColor(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 10), cv2.COLOR_GRAY2RGB))

    raw_payload = ""
    for img in candidates:
        try:
            data, _, _ = detector.detectAndDecode(img)
            if data and data.strip():
                raw_payload = data.strip()
                break
        except Exception:
            continue

    if not raw_payload:
        hint = "No readable QR code was detected in this photo."
        if "Aadhaar" in doc_type:
            hint += " Aadhaar QR codes are typically on the back side or require a sharp, unblurred photo."
        return {"found": False, "status": "not_detected", "detail": hint}, [{"severity": "info", "title": "No QR code detected", "detail": hint}]

    qr_fields: dict[str, str] = {}
    qr_format = "text"
    online_check: dict[str, Any] = {"attempted": False, "status": "not_applicable", "detail": "QR payload does not contain an external verification URL."}

    # 1. URL QR
    url_match = re.search(r"https?://[^\s\"'<>]+", raw_payload, re.I)
    if raw_payload.lower().startswith(("http://", "https://")) or url_match:
        qr_format = "url"
        target_url = url_match.group(0) if url_match else raw_payload
        online_check = _verify_qr_online(target_url, extracted_fields)
        qr_fields["verification_url"] = target_url
    # 2. Aadhaar XML QR
    elif "<PrintLetterBarcodeData" in raw_payload:
        qr_format = "aadhaar_xml"
        try:
            root = ET.fromstring(raw_payload)
            attr = root.attrib
            if attr.get("uid"):
                qr_fields["document_number"] = attr["uid"]
            if attr.get("name"):
                qr_fields["name"] = attr["name"]
            if attr.get("dob") or attr.get("yob"):
                qr_fields["date_of_birth"] = attr.get("dob") or attr.get("yob", "")
            if attr.get("gender"):
                qr_fields["gender"] = {"M": "Male", "F": "Female"}.get(attr["gender"].upper(), attr["gender"])
            addr = ", ".join(attr[k] for k in ("house", "street", "lm", "loc", "vtc", "dist", "state", "pc") if attr.get(k))
            if addr:
                qr_fields["address"] = addr
        except Exception:
            pass
    # 3. UIDAI Secure QR
    elif raw_payload.isdigit() and len(raw_payload) >= 80:
        decoded_secure = _decode_aadhaar_secure_qr(raw_payload)
        if decoded_secure:
            qr_format = "aadhaar_secure_qr"
            qr_fields = decoded_secure
    # 4. JSON QR
    elif raw_payload.startswith("{"):
        try:
            parsed_json = json.loads(raw_payload)
            if isinstance(parsed_json, dict):
                qr_format = "json"
                qr_fields = {str(k): str(v) for k, v in parsed_json.items() if v is not None}
        except Exception:
            pass

    # If Aadhaar QR decoded, also check online connectivity to UIDAI portal honestly
    if qr_format in {"aadhaar_xml", "aadhaar_secure_qr"}:
        online_probe = _verify_qr_online("https://myaadhaar.uidai.gov.in/", {})
        online_check = {
            "attempted": True,
            "reachable": online_probe.get("reachable", False),
            "url": "https://myaadhaar.uidai.gov.in/",
            "http_status": online_probe.get("http_status"),
            "status": "uidai_portal_reachable" if online_probe.get("reachable") else "offline_qr_only",
            "detail": (
                f"Decoded UIDAI {qr_format.replace('_', ' ')} payload and verified internet connectivity to myaadhaar.uidai.gov.in (HTTP {online_probe.get('http_status')}). Live resident database lookup requires an authorized AUA/KUA license, so fields are cross-checked against OCR text."
                if online_probe.get("reachable")
                else "Decoded UIDAI QR payload locally; UIDAI portal could not be reached over the internet."
            ),
        }

    # Cross-check decoded QR fields vs OCR-extracted fields
    qr_ocr_comparisons = []
    mismatches = []
    for fkey in ("name", "date_of_birth", "gender", "document_number"):
        q_val = qr_fields.get(fkey)
        o_val = extracted_fields.get(fkey)
        if q_val and o_val:
            same = re.sub(r"\W", "", q_val).casefold() == re.sub(r"\W", "", o_val).casefold()
            if fkey == "document_number" and len(q_val) == 4 and len(o_val) == 12:
                same = o_val.endswith(q_val)
            qr_ocr_comparisons.append({"field": fkey, "qr": q_val, "ocr": o_val, "status": "match" if same else "mismatch"})
            if not same:
                mismatches.append(f"{fkey.replace('_', ' ')} (QR '{q_val}' vs OCR '{o_val}')")

    findings: list[dict[str, str]] = []
    if mismatches:
        findings.append({
            "severity": "review",
            "title": "QR code data conflicts with printed document text",
            "detail": f"Decoded QR payload does not match OCR-extracted text for: {', '.join(mismatches)}. This is a strong sign of printed text alteration.",
        })
    elif qr_format == "url" and online_check.get("attempted") and not online_check.get("reachable"):
        findings.append({
            "severity": "review",
            "title": "QR verification URL could not be verified online",
            "detail": online_check.get("detail", "QR URL unreachable."),
        })
    else:
        findings.append({
            "severity": "info",
            "title": f"QR code decoded ({qr_format.replace('_', ' ')})",
            "detail": online_check.get("detail") or "QR code decoded and cross-checked with document text.",
        })

    return {
        "found": True,
        "format": qr_format,
        "raw_preview": raw_payload[:220],
        "decoded_fields": qr_fields,
        "qr_ocr_comparisons": qr_ocr_comparisons,
        "online_verification": online_check,
        "status": "mismatch" if mismatches else online_check.get("status", "decoded"),
        "detail": findings[0]["detail"],
    }, findings


def _face_check(
    reference: bytes | None,
    documents: list[tuple[str, bytes, str]],
    analyzed_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if reference is None:
        return {"status": "not_provided", "message": "No live selfie provided."}
    if cv2 is None or np is None or Image is None:
        return {"status": "unavailable", "message": "Face comparison dependencies are missing; no comparison was performed."}
    try:
        ref_profile = _extract_face_profile(reference, ".jpg")
        if ref_profile is None:
            return {"status": "no_face", "message": "No face was detected in the live selfie / reference image."}
        best = None
        if analyzed_docs is not None:
            portrait_docs = [doc for doc in analyzed_docs if doc.get("expect_portrait", True)]
            for doc in portrait_docs:
                doc_profile = doc.get("face_profile")
                if doc_profile is None:
                    continue
                sim = _compare_face_profiles(ref_profile, doc_profile)
                if sim is not None and (best is None or sim > best["similarity"]):
                    best = {"filename": doc["filename"], "similarity": sim, "doc_face_preview": doc_profile.get("face_preview")}
        else:
            for filename, content, suffix in documents:
                doc_profile = _extract_face_profile(content, suffix)
                if doc_profile is None:
                    continue
                sim = _compare_face_profiles(ref_profile, doc_profile)
                if sim is not None and (best is None or sim > best["similarity"]):
                    best = {"filename": filename, "similarity": sim, "doc_face_preview": doc_profile.get("face_preview")}
    except Exception as exc:
        return {"status": "unavailable", "message": f"Face comparison could not run: {str(exc)[:160]}"}
    if best is None:
        return {"status": "no_face", "message": "No portrait photo was detected on the front/identity document page(s)."}
    score = best["similarity"]
    matched = score >= 0.68
    return {
        "status": "heuristic_match" if matched else "heuristic_mismatch",
        "filename": best["filename"],
        "similarity": score,
        "reference_face_preview": ref_profile.get("face_preview"),
        "document_face_preview": best.get("doc_face_preview"),
        "message": (
            f"Live selfie matches the photo on {best['filename']} (similarity {int(score * 100)}%)."
            if matched
            else f"Live selfie does NOT match the photo on {best['filename']} (similarity {int(score * 100)}%)."
        ),
    }


def analyze_screening(
    documents: list[tuple[str, bytes, str]],
    reference_face: bytes | None = None,
    reference_details: dict[str, str] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    historical_documents: list[dict[str, Any]] | None = None,
    selected_document_type: str = "",
    slot_labels: list[str] | None = None,
) -> dict[str, Any]:
    def push(stage: str, status: str, detail: str = "", filename: str | None = None, fields: dict[str, str] | None = None, document_regions: list[dict[str, Any]] | None = None, cropped_preview: str | None = None):
        if progress_callback:
            event = {"type": "progress", "stage": stage, "status": status, "detail": detail, "filename": filename, "fields": fields or {}, "document_regions": document_regions or []}
            if cropped_preview:
                event["cropped_preview"] = cropped_preview
            progress_callback(event)

    declared_type = (selected_document_type or "").strip()
    results = []
    for doc_index, (filename, content, suffix) in enumerate(documents):
        slot_label = slot_labels[doc_index] if slot_labels and doc_index < len(slot_labels) else f"Photo {doc_index + 1}"
        push("preprocess", "running", "Preparing and enhancing uploaded document", filename)
        page_error = None
        try:
            pages = _render_pages(content, suffix)
        except Exception as exc:
            pages, page_error = [], str(exc)
        push("preprocess", "complete" if pages else "warning", "Page preparation complete" if pages else "Could not prepare a readable page", filename)
        push("detect", "running", "Locating document edges in the uploaded image", filename)
        ocr_pages, document_regions = [], []
        for page in pages:
            cropped_page, region = _detect_and_crop_document(page)
            oriented_page = _auto_orient_upright(cropped_page)
            ocr_pages.append(oriented_page)
            document_regions.append(region)
        detected_regions = sum(1 for region in document_regions if region.get("detected"))
        push("detect", "complete" if detected_regions else "warning", f"Found document boundaries on {detected_regions} of {len(pages)} page(s)" if pages else "No page was available for boundary detection", filename, document_regions=document_regions)
        push("crop", "running", "Perspective-cropping & auto-orienting detected document areas", filename)
        crop_detail = "Document cropped and oriented upright for reading" if detected_regions else "No clear outer boundary found; using auto-oriented enhanced view"
        original_preview = _preview_data_url(pages[0]) if pages else None
        cropped_target = ocr_pages[0] if detected_regions and ocr_pages else (_enhance_for_ocr(ocr_pages[0]) if ocr_pages else None)
        cropped_preview = _preview_data_url(cropped_target) if cropped_target else None
        push("crop", "complete", crop_detail, filename, document_regions=document_regions, cropped_preview=cropped_preview)
        push("ocr", "running", "Reading visible document text and inspecting font regions", filename)
        text = ""
        first_page_detections: Any = []
        ocr_status = "unavailable" if RapidOCR is None else "no_text"
        if page_error:
            ocr_status = "error"
        elif ocr_pages and RapidOCR is not None:
            try:
                engine = _get_ocr()
                chunks = []
                for p_idx, page in enumerate(ocr_pages):
                    output, _ = engine(np.array(page))
                    page_lines = _ocr_detections_to_lines(output) if output else []
                    chosen_output = output or []
                    if sum(len(line) for line in page_lines) < 24:
                        enhanced = _enhance_for_ocr(page)
                        enhanced_output, _ = engine(np.array(enhanced))
                        enhanced_lines = _ocr_detections_to_lines(enhanced_output) if enhanced_output else []
                        if sum(len(line) for line in enhanced_lines) > sum(len(line) for line in page_lines):
                            page_lines = enhanced_lines
                            chosen_output = enhanced_output or []
                    if p_idx == 0:
                        first_page_detections = chosen_output
                    chunks.extend(page_lines)
                text = "\n".join(chunks)
                ocr_status = "complete" if text.strip() else "no_text"
            except Exception as exc:
                ocr_status, page_error = "error", str(exc)
        push("ocr", "complete" if ocr_status == "complete" else "warning", "Text extraction finished" if ocr_status == "complete" else "No readable text was extracted", filename)
        push("classification", "running", "Estimating document type from OCR text", filename)
        kind, confidence = _document_type(text, suffix)
        push("classification", "complete", f"Detected: {kind} ({int(confidence * 100)}%)", filename)
        push("fields", "running", "Extracting labeled identity fields", filename)
        is_back_side = _is_back_side_document(slot_label, kind, text)
        fields = _extract_fields(text, is_back_side=is_back_side)
        for field, value in fields.items():
            push("fields", "running", f"Identified {field.replace('_', ' ')}", filename, {field: value})
        push("validation", "running", "Validating official document specs, check digits & typography rules", filename)
        field_validation, spec_findings = validate_document_specs(kind, fields, text, first_page_detections, slot_label)
        push("validation", "complete", "Document specification checks finished", filename)
        push("fields", "complete" if fields else "warning", "Extracted document fields" if fields else "No supported labeled fields found", filename, fields)

        push("qr", "running", "Scanning for QR code and checking online verification", filename)
        qr_verification, qr_findings = _scan_and_verify_qr(pages, ocr_pages, fields, kind)
        push("qr", "complete" if qr_verification.get("status") != "mismatch" else "warning", qr_verification.get("detail", "QR scan finished"), filename)

        expect_portrait = not is_back_side
        push("integrity", "running", "Checking font consistency, image forensics, and AI metadata", filename)
        findings = _image_integrity(ocr_pages or pages, suffix, expect_portrait=expect_portrait)
        font_analysis, font_findings = _font_consistency_check(first_page_detections, ocr_pages[0] if ocr_pages else (pages[0] if pages else None), kind)
        findings.extend(font_findings)
        metadata, metadata_findings = _metadata_scan(content, suffix)
        findings.extend(metadata_findings)
        findings.extend(qr_findings)
        findings.extend(spec_findings)

        # Check declared document type vs detected document type
        if declared_type and declared_type.lower() not in {"other", "other document", "multiple", "auto"}:
            # Allow Back Side of Aadhaar/DL without strict front-side keywords, unless it strongly matches a DIFFERENT card type
            known_cards = {"Aadhaar Card", "PAN Card", "Passport", "Driving Licence"}
            if kind in known_cards and kind.casefold() != declared_type.casefold():
                findings.append({
                    "severity": "review",
                    "title": f"Uploaded document appears to be {kind}, not {declared_type}",
                    "detail": f"You selected '{declared_type}' ({slot_label}), but OCR text and structure strongly match '{kind}' ({int(confidence * 100)}% confidence).",
                })

        if page_error:
            findings.append({"severity": "review", "title": "Preprocessing issue", "detail": page_error[:240]})
        if ocr_status == "unavailable":
            findings.append({"severity": "info", "title": "OCR unavailable", "detail": "Install the OCR dependencies to extract fields; this document was not interpreted."})
        push("integrity", "complete", "Forensic, font, and metadata checks finished", filename)

        if expect_portrait:
            face_profile = _extract_face_profile_from_page(ocr_pages[0], try_rotations=True) if ocr_pages else (_extract_face_profile_from_page(pages[0], try_rotations=True) if pages else None)
            if face_profile is None and pages:
                face_profile = _extract_face_profile_from_page(pages[0], try_rotations=True)
        else:
            face_profile = None

        results.append({
            "filename": filename,
            "slot_label": slot_label,
            "expect_portrait": expect_portrait,
            "document_type": kind,
            "type_confidence": confidence,
            "ocr_status": ocr_status,
            "extracted_fields": fields,
            "field_validation": field_validation,
            "font_analysis": font_analysis,
            "qr_verification": qr_verification,
            "metadata": metadata,
            "document_regions": document_regions,
            "crop_detected": bool(detected_regions),
            "original_preview": original_preview,
            "cropped_preview": cropped_preview,
            "document_preview": cropped_preview or original_preview,
            "face_profile": face_profile,
            "text_preview": text[:1200],
            "sha256": hashlib.sha256(content).hexdigest(),
            "visual_hash": _perceptual_hash(content, suffix),
            "findings": findings,
        })

    previous_documents = historical_documents or []
    push("history", "running", f"Comparing photos & identity details against {len(previous_documents)} previous upload(s)")
    historical_comparisons = []
    photo_identity_alerts = []
    compare_fields = ("name", "date_of_birth", "document_number", "virtual_id", "address")

    def _clean_val(v: str | None) -> str:
        return re.sub(r"\W", "", v or "").casefold()

    def _fields_equivalent(field: str, old_val: str, new_val: str) -> bool:
        ca, cb = _clean_val(old_val), _clean_val(new_val)
        if ca == cb:
            return True
        if field == "address":
            if _text_similarity(old_val, new_val) >= 0.70:
                return True
            left = set(re.findall(r"[a-z0-9]+", old_val.casefold()))
            right = set(re.findall(r"[a-z0-9]+", new_val.casefold()))
            if min(len(left), len(right)) >= 4 and (len(left & right) / min(len(left), len(right))) >= 0.72:
                return True
            return False
        if field == "name" and min(len(ca), len(cb)) >= 6:
            return SequenceMatcher(None, ca, cb).ratio() >= 0.85
        return False

    def _evaluate_genuine_id_qualification(doc_item: dict[str, Any]) -> dict[str, Any]:
        """Verify whether a document passes every official checksum, validity, and forensic check."""
        doc_type = doc_item.get("document_type") or ""
        fields = doc_item.get("extracted_fields") or {}
        text = doc_item.get("text_preview") or ""
        slot_lbl = doc_item.get("slot_label") or ""
        is_back = not doc_item.get("expect_portrait", True) or "back" in slot_lbl.lower()

        validations = doc_item.get("field_validation")
        if not validations:
            validations, spec_f = validate_document_specs(doc_type, fields, text, [], slot_lbl)
        else:
            spec_f = []

        checks_passed: list[str] = []
        checks_failed: list[str] = []
        has_valid_id = False
        for v in validations or []:
            fname = str(v.get("field") or "").replace("_", " ").strip()
            vstatus = str(v.get("status") or "")
            if vstatus == "format_valid":
                checks_passed.append(f"{fname} valid")
                if v.get("field") in {"document_number", "icao_mrz_checksum", "virtual_id"}:
                    has_valid_id = True
            elif vstatus in {"review", "invalid_format", "expired"}:
                checks_failed.append(f"{fname} ({vstatus.replace('_', ' ')})")

        if not is_back and not fields.get("document_number") and not any(v.get("field") == "icao_mrz_checksum" and v.get("status") == "format_valid" for v in (validations or [])):
            checks_failed.append("missing verified document number")
        elif not is_back and doc_type in {"Aadhaar Card", "PAN Card", "Driving Licence", "Passport"} and not has_valid_id:
            checks_failed.append("unverified ID checksum/format")

        if not is_back and doc_type in {"Aadhaar Card", "PAN Card", "Passport", "Driving Licence"} and not fields.get("date_of_birth"):
            checks_failed.append("missing date of birth")
        if not is_back and doc_type == "Aadhaar Card" and not fields.get("name"):
            checks_failed.append("missing holder name")

        font_info = doc_item.get("font_analysis") or {}
        if font_info.get("status") == "inconsistent":
            checks_failed.append("inconsistent font/text patching")
        elif font_info.get("status") == "consistent":
            checks_passed.append("font consistency passed")

        qr_info = doc_item.get("qr_verification") or {}
        qr_verified = False
        if qr_info.get("status") == "mismatch":
            checks_failed.append("QR payload conflicts with OCR")
        elif qr_info.get("found") and qr_info.get("status") in {"verified", "decoded", "matched"}:
            checks_passed.append("QR payload consistent")
            qr_verified = True

        history_alert_prefixes = (
            "Same photo detected",
            "Same identity details",
            "Same ID number",
            "Recognized fields changed",
        )
        for f in list(doc_item.get("findings") or []) + list(spec_f):
            if f.get("severity") == "review":
                ftitle = str(f.get("title") or "integrity warning")
                if not ftitle.startswith(history_alert_prefixes) and ftitle not in checks_failed:
                    checks_failed.append(ftitle)

        qualified = (len(checks_failed) == 0) and (len(checks_passed) >= 1) and (has_valid_id or is_back)
        return {
            "qualified": qualified,
            "checks_passed": checks_passed,
            "checks_failed": checks_failed,
            "qr_verified": qr_verified,
        }

    selfie_preview_check = _face_check(reference_face, documents, analyzed_docs=results) if reference_face is not None else {"status": "not_provided"}

    for document in results:
        current_hash = document.get("visual_hash")
        current_face = document.get("face_profile")
        current_qual = _evaluate_genuine_id_qualification(document)
        curr_selfie_ok = (
            selfie_preview_check.get("status") == "heuristic_match"
            and selfie_preview_check.get("filename") == document["filename"]
        )
        candidates = []
        seen_history_keys = set()
        for previous in previous_documents:
            previous_hash = previous.get("visual_hash")
            previous_face = previous.get("face_profile")
            exact_match = bool(document.get("sha256") and document["sha256"] == previous.get("sha256"))
            visual_similarity = 1.0 if exact_match else (1 - bin(int(current_hash, 16) ^ int(previous_hash, 16)).count("1") / 64 if (current_hash and previous_hash) else 0.0)
            text_similarity = _text_similarity(document.get("text_preview", ""), previous.get("text_preview", ""))
            face_similarity = _compare_face_profiles(current_face, previous_face)

            prev_is_back = not previous.get("expect_portrait", True) or "back" in str(previous.get("slot_label") or "").lower()
            previous_fields = dict(previous.get("extracted_fields") or {})
            previous_fields.update(_extract_fields(previous.get("text_preview", ""), is_back_side=prev_is_back))

            # Compare core identity fields (tolerating minor OCR variance on reuploaded cards)
            field_comparisons = []
            field_status_map: dict[str, str] = {}
            for field in compare_fields:
                old_value = previous_fields.get(field)
                new_value = document["extracted_fields"].get(field)
                if old_value and new_value:
                    fstatus = "same" if _fields_equivalent(field, old_value, new_value) else "changed"
                elif old_value:
                    fstatus = "not_extracted"
                elif new_value:
                    fstatus = "newly_extracted"
                else:
                    continue
                field_status_map[field] = fstatus
                field_comparisons.append({"field": field, "previous": old_value, "current": new_value, "status": fstatus})

            prev_type = (previous.get("document_type") or "").casefold()
            curr_type = (document.get("document_type") or "").casefold()
            same_doc_type = (
                not prev_type
                or not curr_type
                or prev_type == curr_type
                or prev_type in {"image document", "pdf document", "identity card"}
                or curr_type in {"image document", "pdf document", "identity card"}
            )
            core_fields = {"name", "date_of_birth", "document_number"} if same_doc_type else {"name", "date_of_birth"}
            changed = [item for item in field_comparisons if item["status"] == "changed"]
            core_changed = [item for item in changed if item["field"] in core_fields]

            same_id_number = field_status_map.get("document_number") == "same" or field_status_map.get("virtual_id") == "same"
            same_name = field_status_map.get("name") == "same"
            same_dob = field_status_map.get("date_of_birth") == "same"
            same_identity_details = same_id_number or (same_name and same_dob)

            same_face_match = face_similarity is not None and face_similarity >= 0.75
            diff_face_match = face_similarity is not None and face_similarity < 0.62

            same_filename = document["filename"].casefold() == str(previous.get("filename", "")).casefold()
            text_threshold = 0.25 if same_filename else 0.42
            visual_match = exact_match or (visual_similarity >= 0.80 and text_similarity >= text_threshold)

            if not (visual_match or same_face_match or same_identity_details):
                continue

            hist_key = (previous.get("screening_id", ""), previous.get("filename", ""))
            if hist_key in seen_history_keys:
                continue
            seen_history_keys.add(hist_key)

            if same_face_match and core_changed:
                match_status = "same_face_different_details"
                match_method = "face photo & identity cross-check"
            elif same_identity_details and diff_face_match:
                match_status = "same_id_different_face"
                match_method = "identity details & photo cross-check"
            elif same_face_match or exact_match or (same_identity_details and not core_changed and not changed):
                match_status = "same_identity_reupload"
                match_method = "face photo & identity match"
            elif changed:
                match_status = "fields_changed"
                match_method = "exact file" if exact_match else "visual and OCR similarity"
            else:
                match_status = "similar_prior_upload"
                match_method = "exact file" if exact_match else "visual and OCR similarity"

            prev_eval_item = dict(previous)
            prev_eval_item["extracted_fields"] = previous_fields
            prev_qual = _evaluate_genuine_id_qualification(prev_eval_item)
            curr_ok = current_qual["qualified"]
            prev_ok = prev_qual["qualified"]
            prev_id_short = str(previous.get("screening_id", ""))[:8]
            prev_fname = str(previous.get("filename", "Previous document"))

            if match_status == "same_identity_reupload":
                if curr_ok and prev_ok:
                    g_winner, g_tag = "both", "Genuine ID (Verified Match)"
                    g_summary = f"Both '{document['filename']}' and matched record {prev_id_short} pass all official checksum (e.g. Verhoeff D5), date validity, and integrity checks."
                elif prev_ok:
                    g_winner, g_tag = "previous", f"Genuine ID: Record {prev_id_short}"
                    g_summary = f"Matched record {prev_id_short} ('{prev_fname}') qualifies as Genuine ID ({', '.join(prev_qual['checks_passed'][:3])}); current upload failed: {', '.join(current_qual['checks_failed'][:3])}."
                elif curr_ok:
                    g_winner, g_tag = "current", f"Genuine ID: {document['filename']}"
                    g_summary = f"Current upload '{document['filename']}' qualifies as Genuine ID ({', '.join(current_qual['checks_passed'][:3])}); previous record {prev_id_short} failed: {', '.join(prev_qual['checks_failed'][:3])}."
                else:
                    g_winner, g_tag = "neither", "Neither Qualified as Genuine ID"
                    g_summary = f"Neither side passed all official checks. Current failed: {', '.join(current_qual['checks_failed'][:2]) or 'incomplete data'}; Previous failed: {', '.join(prev_qual['checks_failed'][:2]) or 'incomplete data'}."
            else:
                if prev_ok and not curr_ok:
                    g_winner, g_tag = "previous", f"Genuine ID: Record {prev_id_short}"
                    g_summary = f"Matched record {prev_id_short} ('{prev_fname}') qualifies as Genuine ID (passed: {', '.join(prev_qual['checks_passed'][:3])}), while current upload failed: {', '.join(current_qual['checks_failed'][:3])}."
                elif curr_ok and not prev_ok:
                    g_winner, g_tag = "current", f"Genuine ID: {document['filename']}"
                    g_summary = f"Current upload '{document['filename']}' qualifies as Genuine ID (passed: {', '.join(current_qual['checks_passed'][:3])}), while matched record {prev_id_short} failed: {', '.join(prev_qual['checks_failed'][:3])}."
                elif curr_ok and prev_ok:
                    if (current_qual["qr_verified"] and not prev_qual["qr_verified"]) or (curr_selfie_ok and not prev_qual["qr_verified"]):
                        g_winner, g_tag = "current", f"Genuine ID: {document['filename']}"
                        g_summary = f"Both pass structural checksums, and current upload '{document['filename']}' is additionally backed by QR/live-selfie verification."
                    elif prev_qual["qr_verified"] and not current_qual["qr_verified"]:
                        g_winner, g_tag = "previous", f"Genuine ID: Record {prev_id_short}"
                        g_summary = f"Both pass structural checksums, and matched record {prev_id_short} is backed by QR payload verification."
                    else:
                        g_winner, g_tag = "tie", "Both Pass Checksums — Manual Review Needed"
                        g_summary = f"Both '{document['filename']}' and record {prev_id_short} pass official format/checksum checks despite conflicting identity signals; verify original physical cards manually."
                else:
                    g_winner, g_tag = "neither", "Neither Qualified as Genuine ID"
                    g_summary = f"Neither upload qualifies as Genuine ID. Current failed: {', '.join(current_qual['checks_failed'][:2]) or 'incomplete checks'}; Previous failed: {', '.join(prev_qual['checks_failed'][:2]) or 'incomplete checks'}."

            candidates.append({
                "filename": document["filename"],
                "previous_filename": prev_fname,
                "previous_screening_id": previous.get("screening_id", ""),
                "previous_created_at": previous.get("created_at", ""),
                "visual_similarity": round(visual_similarity, 3),
                "ocr_text_similarity": round(text_similarity, 3),
                "face_similarity": face_similarity,
                "current_face_preview": current_face.get("face_preview") if current_face else None,
                "previous_face_preview": previous_face.get("face_preview") if previous_face else None,
                "match_method": match_method,
                "status": match_status,
                "field_comparisons": field_comparisons,
                "genuine_assessment": {
                    "winner": g_winner,
                    "tag": g_tag,
                    "summary": g_summary,
                    "current_qualified": curr_ok,
                    "previous_qualified": prev_ok,
                    "current_passed": current_qual["checks_passed"],
                    "current_failed": current_qual["checks_failed"],
                    "previous_passed": prev_qual["checks_passed"],
                    "previous_failed": prev_qual["checks_failed"],
                },
            })

        candidates.sort(
            key=lambda item: (
                item["status"] in {"same_face_different_details", "same_id_different_face"},
                item["face_similarity"] or 0.0,
                item["visual_similarity"],
            ),
            reverse=True,
        )
        matches = candidates[:4]
        historical_comparisons.extend(matches)

        for m in matches:
            if m["status"] == "same_face_different_details":
                diff_str = ", ".join(
                    f"{c['field'].replace('_', ' ')}: '{c['previous']}' → '{c['current']}'"
                    for c in m["field_comparisons"] if c["status"] == "changed"
                )
                msg = (
                    f"The portrait photo on {document['filename']} matches the person in previous upload "
                    f"'{m['previous_filename']}' (Screening {m['previous_screening_id'][:8]}, face match {int((m['face_similarity'] or 0) * 100)}%), "
                    f"but identity details are different ({diff_str}). This strongly indicates synthetic identity creation or altered details."
                )
                document["findings"].append({"severity": "review", "title": "Same photo detected with different identity details", "detail": msg})
                photo_identity_alerts.append({"severity": "high", "title": "Same photo, different details", "detail": msg})
                break
            elif m["status"] == "same_id_different_face":
                msg = (
                    f"Identity details match previous upload '{m['previous_filename']}' (Screening {m['previous_screening_id'][:8]}), "
                    f"but the portrait photo belongs to a different person (similarity {int((m['face_similarity'] or 0) * 100)}%). Strong indicator of photo replacement fraud."
                )
                document["findings"].append({"severity": "review", "title": "Same identity details with a different face photo", "detail": msg})
                photo_identity_alerts.append({"severity": "high", "title": "Same details, different photo", "detail": msg})
                break

        if not any(m["status"] in {"same_face_different_details", "same_id_different_face"} for m in matches):
            changed_match = next((item for item in matches if item["status"] == "fields_changed"), None)
            if changed_match:
                changed_fields = [f"{item['field'].replace('_', ' ')} ('{item['previous']}' → '{item['current']}')" for item in changed_match["field_comparisons"] if item["status"] == "changed"]
                document["findings"].append({
                    "severity": "review",
                    "title": "Recognized fields changed compared to previous upload",
                    "detail": f"Visually similar document from Screening {changed_match['previous_screening_id'][:8]} ({changed_match['previous_filename']}) has different values for {', '.join(changed_fields)}.",
                })
    push("history", "complete", f"Analyzed {len(previous_documents)} previous upload(s) for matching faces & details" if previous_documents else "No previous uploads available yet for comparison")

    push("consistency", "running", "Comparing names, dates of birth, addresses, and faces across submitted files")
    consistency = []
    for field in ("name", "date_of_birth", "address"):
        values = [(item["filename"], item["extracted_fields"].get(field)) for item in results if item["extracted_fields"].get(field)]
        distinct = {value.strip().casefold() for _, value in values}
        if len(distinct) > 1:
            cstatus, detail = "mismatch", f"The extracted {field.replace('_', ' ')} differs between submitted documents."
        elif len(values) > 1:
            cstatus, detail = "consistent", f"The extracted {field.replace('_', ' ')} matches across submitted documents."
        else:
            cstatus, detail = "not_checked", "Not enough extracted values across multiple documents to compare."
        consistency.append({"field": field, "status": cstatus, "documents": values, "detail": detail})

    # Also compare faces across multiple documents submitted together
    docs_with_faces = [doc for doc in results if doc.get("face_profile")]
    if len(docs_with_faces) >= 2:
        base_doc = docs_with_faces[0]
        pair_sims = []
        mismatch_pair = None
        for other in docs_with_faces[1:]:
            sim = _compare_face_profiles(base_doc["face_profile"], other["face_profile"])
            if sim is not None:
                pair_sims.append((other["filename"], sim))
                if sim < 0.72 and mismatch_pair is None:
                    mismatch_pair = (base_doc["filename"], other["filename"], sim)
        if mismatch_pair:
            consistency.append({
                "field": "document_face",
                "status": "mismatch",
                "documents": [(mismatch_pair[0], "Face A"), (mismatch_pair[1], "Face B")],
                "detail": f"Portrait photo on {mismatch_pair[0]} does not match {mismatch_pair[1]} (similarity {int(mismatch_pair[2] * 100)}%).",
            })
        elif pair_sims:
            consistency.append({
                "field": "document_face",
                "status": "consistent",
                "documents": [(d["filename"], "Detected") for d in docs_with_faces],
                "detail": f"Portrait photos across submitted documents appear consistent (similarity {int(min(s for _, s in pair_sims) * 100)}%+).",
            })
    push("consistency", "complete", "Cross-document comparison finished")

    push("face", "running", "Checking optional live selfie against front/portrait document photo")
    face = selfie_preview_check if reference_face is not None else _face_check(reference_face, documents, analyzed_docs=results)
    push("face", "complete", face.get("message", "Face check finished"))

    # Weighted, transparent risk scoring
    risk_reasons_detailed: list[dict[str, str]] = []
    score_points = 0
    for doc in results:
        for finding in doc["findings"]:
            if finding["severity"] != "review":
                continue
            title = finding["title"]
            pts = 20
            severity_tag = "medium"
            if any(k in title for k in ("Same photo detected with different identity details", "Same identity details with a different face photo", "Same ID number with a different face photo")):
                pts = 60
                severity_tag = "high"
            elif any(k in title for k in ("QR code data conflicts", "MRZ check-digit failure", "surname mismatch", "Portrait photo noise mismatch", "Impossible age")):
                pts = 40
                severity_tag = "high"
            elif any(k in title for k in ("Font", "Checksum", "appears to be", "Localized JPEG tampering", "hallucinated", "Garbled")):
                pts = 25
                severity_tag = "medium"
            score_points += pts
            risk_reasons_detailed.append({
                "title": title,
                "document": doc["filename"],
                "severity": severity_tag,
                "points": f"+{pts}",
                "explanation": finding["detail"],
            })

    for check in consistency:
        if check["status"] == "mismatch":
            same_details_across_docs = any(c["field"] in {"name", "date_of_birth"} and c["status"] == "consistent" for c in consistency)
            pts = (60 if same_details_across_docs else 35) if check["field"] == "document_face" else 25
            score_points += pts
            risk_reasons_detailed.append({
                "title": f"Cross-document {check['field'].replace('_', ' ')} mismatch",
                "document": "Multiple documents",
                "severity": "high" if check["field"] == "document_face" else "medium",
                "points": f"+{pts}",
                "explanation": check["detail"],
            })

    if face.get("status") == "heuristic_mismatch":
        score_points += 35
        risk_reasons_detailed.append({
            "title": "Live selfie does not match document photo",
            "document": face.get("filename", "Document"),
            "severity": "high",
            "points": "+35",
            "explanation": face.get("message", "Selfie comparison failed."),
        })

    score = min(100, score_points)
    flags = len(risk_reasons_detailed)
    insufficient = all(doc["ocr_status"] != "complete" for doc in results) and not flags and face.get("status") in {"not_provided", "unavailable", "no_face"}
    status = "review_recommended" if flags else ("insufficient_data" if insufficient else "no_strong_indicators")
    if status == "insufficient_data":
        verdict = "Insufficient Data"
        summary = "Could not extract enough readable text or visual signals; upload a clearer image."
    elif score >= 55:
        verdict = "Fake"
        summary = f"High-risk fraud indicators detected ({flags} issue{'s' if flags != 1 else ''}); strong signs of manipulation or identity mismatch."
    elif flags > 0:
        verdict = "Suspicious"
        summary = f"Flagged {flags} suspicious indicator{'s' if flags != 1 else ''} — inspect the exact reasons below before trusting this document."
    else:
        verdict = "Genuine"
        summary = "All automated checks (document structure, checksums, font consistency, forensics, and history cross-checks) passed cleanly."

    risk_reasons = [f"{r['title']} ({r['document']}): {r['explanation']}" for r in risk_reasons_detailed]
    if not risk_reasons:
        risk_reasons = ["All automated checks passed with zero tampering, font, checksum, or cross-upload mismatch flags."]

    # Surface a top-level Genuine ID callout ONLY when a matching/conflicting candidate positively qualifies
    # all official checksum (Verhoeff D5, PAN, MRZ, DL), detail validity, and forensic integrity checks.
    genuine_id_notice = None
    qualified_matches = [
        m for m in historical_comparisons
        if (m.get("genuine_assessment") or {}).get("winner") in {"current", "both", "previous"}
    ]
    if qualified_matches:
        priority_rank = {"current": 0, "both": 1, "previous": 2}
        chosen_m = min(
            qualified_matches,
            key=lambda m: (
                priority_rank.get(m["genuine_assessment"]["winner"], 9),
                0 if m.get("face_similarity") is not None else 1,
            ),
        )
        ga = chosen_m["genuine_assessment"]
        w = ga["winner"]
        prev_short = str(chosen_m.get("previous_screening_id") or "")[:8]
        if w == "current":
            passed_str = ", ".join(ga.get("current_passed") or ["all official checks"])
            failed_str = ", ".join(ga.get("previous_failed") or ["official validation"])
            detail_msg = (
                f"Even though this screening flagged a conflict with record {prev_short} ('{chosen_m['previous_filename']}'), "
                f"this uploaded ID ('{chosen_m['filename']}') passes all official checks ({passed_str}) and qualifies as a Genuine ID. "
                f"Conflicting record {prev_short} failed: {failed_str}."
            )
            if face.get("status") == "heuristic_mismatch":
                detail_msg += " (Note: live selfie check did not match this card's portrait.)"
            genuine_id_notice = {
                "badge": "GENUINE ID VERIFIED",
                "scope": "current",
                "title": f"This uploaded ID ('{chosen_m['filename']}') is a Genuine ID",
                "detail": detail_msg,
            }
        elif w == "both" and verdict == "Genuine":
            genuine_id_notice = {
                "badge": "GENUINE ID VERIFIED",
                "scope": "both",
                "title": f"Verified Genuine ID — matches authentic record {prev_short}",
                "detail": ga["summary"],
            }
        elif w == "previous":
            genuine_id_notice = {
                "badge": "GENUINE ID IDENTIFIED ON FILE",
                "scope": "previous",
                "title": f"Previous matched record {prev_short} ('{chosen_m['previous_filename']}') is the Genuine ID",
                "detail": ga["summary"],
            }

    push("report", "running", "Assembling explainable screening report")
    reference_comparisons = []
    for field, expected in (reference_details or {}).items():
        expected = expected.strip()
        if not expected:
            continue
        for document in results:
            extracted = document["extracted_fields"].get(field)
            result_status = "not_extracted" if not extracted else ("match" if extracted.casefold() == expected.casefold() else "mismatch")
            reference_comparisons.append({"filename": document["filename"], "field": field, "extracted": extracted, "reference": expected, "status": result_status})

    report = {
        "screening_id": "",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selected_document_type": declared_type or "Auto-Detect",
        "status": status,
        "verdict": verdict,
        "risk_score": score,
        "risk_reasons": risk_reasons,
        "risk_reasons_detailed": risk_reasons_detailed,
        "genuine_id_notice": genuine_id_notice,
        "photo_identity_alerts": photo_identity_alerts,
        "score_label": "Weighted risk score (0–100 · Genuine / Suspicious / Fake)",
        "documents": results,
        "reference_comparisons": reference_comparisons,
        "historical_comparisons": historical_comparisons,
        "historical_document_count": len(previous_documents),
        "consistency_checks": consistency,
        "face_comparison": face,
        "limitations": [
            "Academic prototype heuristics support human review and do not replace official UIDAI/government API authentication.",
            "Font, ELA, and noise checks detect visual anomalies but may be affected by heavy WhatsApp/social compression.",
        ],
        "summary": summary,
    }
    push("report", "complete", "Explainable report is ready")
    return report
