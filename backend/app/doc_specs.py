"""Official document specifications, typography expectations, and rule validators.

Covers Indian & ICAO standards:
- Aadhaar (UIDAI): Arial / Noto Sans / Mangal, 12-digit & 16-digit VID Verhoeff D5 checksum, layout & artifact checks
- PAN (Income Tax Dept / NSDL / UTIITSL): Arial / Helvetica Bold, 10-char format + 4th-char entity + 5th-char surname rule
- Passport (ICAO Doc 9303 TD3): OCR-B monospace MRZ, 7-3-1 Mod-10 check digits, VIZ vs MRZ consistency
- Driving Licence (MoRTH Form 7 / Sarathi): Myriad Pro, SSRRYYYYNNNNNNN state/RTO code + issue age plausibility
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

DOCUMENT_TYPOGRAPHY_SPECS: dict[str, dict[str, str]] = {
    "Aadhaar Card": {
        "official_fonts": "Arial / Noto Sans (English) & Mangal (Devanagari)",
        "standard": "UIDAI ISO/IEC 7810 ID-1 PVC & e-Aadhaar",
        "layout_rules": "National Emblem + tricolor stripe top, left portrait, 12-digit spaced ID + 16-digit VID, red rule & Mera Aadhaar tagline.",
    },
    "PAN Card": {
        "official_fonts": "Arial / Helvetica Bold Sans-Serif",
        "standard": "Income Tax Dept (Protean NSDL / UTIITSL) ID-1",
        "layout_rules": "INCOME TAX DEPARTMENT / GOVT. OF INDIA header, 10-char PAN (5th letter = surname initial), Name, Father's Name, DOB, signature & QR.",
    },
    "Passport": {
        "official_fonts": "OCR-B Monospace (MRZ) + Sans-Serif (VIZ)",
        "standard": "ICAO Doc 9303 TD3 (2x44 char MRZ)",
        "layout_rules": "1 letter + 7 digits (Indian), 2-line 44-char MRZ with 7-3-1 Mod-10 check digits for Passport No, DOB, Expiry & Composite.",
    },
    "Driving Licence": {
        "official_fonts": "Myriad Pro (Bold headers 8-9pt, Regular fields 5-7pt)",
        "standard": "MoRTH Form 7 / Sarathi SCOSTA Smart Card",
        "layout_rules": "SS-RR-YYYYNNNNNNN (State + RTO + Issue Year + 7-digit serial), holder photo, DOB, validity & COV matrix + QR.",
    },
}

INDIAN_STATE_RTO_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
    "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP",
    "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK",
    "UA", "UP", "WB",
}

PAN_ENTITY_TYPES = {
    "P": "Individual",
    "C": "Company",
    "H": "Hindu Undivided Family (HUF)",
    "F": "Firm / LLP",
    "A": "Association of Persons (AOP)",
    "T": "Trust",
    "B": "Body of Individuals (BOI)",
    "L": "Local Authority",
    "J": "Artificial Juridical Person",
    "G": "Government",
}

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(number: str) -> bool:
    if not number or not number.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def _mrz_char_val(ch: str) -> int:
    if ch == "<":
        return 0
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    return 0


def mrz_check_digit(field: str) -> str:
    weights = (7, 3, 1)
    total = sum(_mrz_char_val(ch) * weights[i % 3] for i, ch in enumerate(field))
    return str(total % 10)


def parse_and_validate_mrz(text: str) -> dict[str, Any] | None:
    """Detect ICAO 9303 TD3 2-line MRZ from OCR text and verify 7-3-1 check digits."""
    lines = [re.sub(r"\s+", "", ln).upper() for ln in text.splitlines() if ln.strip()]
    line1 = next((ln for ln in lines if ln.startswith("P<") and len(ln) >= 34), None)
    line2 = next((ln for ln in lines if len(ln) >= 38 and re.match(r"^[A-Z0-9<]{9}[0-9<][A-Z<]{3}\d{6}[0-9<][MFX<]\d{6}[0-9<]", ln)), None)
    if not line1 and not line2:
        return None

    result: dict[str, Any] = {"found": True, "line1": line1 or "", "line2": line2 or "", "checks": [], "fields": {}}
    if line1:
        issuing = line1[2:5].replace("<", "")
        name_part = line1[5:]
        if "<<" in name_part:
            surname, given = name_part.split("<<", 1)
            full_name = f"{given.replace('<', ' ').strip()} {surname.replace('<', ' ').strip()}".strip()
        else:
            full_name = name_part.replace("<", " ").strip()
        if full_name:
            result["fields"]["name"] = full_name.title()
        if issuing:
            result["fields"]["issuing_country"] = issuing

    if line2 and len(line2) >= 28:
        pno_raw = line2[0:9]
        pno_chk = line2[9]
        nat = line2[10:13].replace("<", "")
        dob_raw = line2[13:19]
        dob_chk = line2[19]
        sex = line2[20]
        exp_raw = line2[21:27]
        exp_chk = line2[27]

        pno_ok = pno_chk.isdigit() and mrz_check_digit(pno_raw) == pno_chk
        dob_ok = dob_chk.isdigit() and mrz_check_digit(dob_raw) == dob_chk
        exp_ok = exp_chk.isdigit() and mrz_check_digit(exp_raw) == exp_chk

        result["checks"] = [
            {"field": "mrz_passport_number", "passed": pno_ok, "expected": mrz_check_digit(pno_raw), "found": pno_chk},
            {"field": "mrz_date_of_birth", "passed": dob_ok, "expected": mrz_check_digit(dob_raw), "found": dob_chk},
            {"field": "mrz_expiry_date", "passed": exp_ok, "expected": mrz_check_digit(exp_raw), "found": exp_chk},
        ]
        if len(line2) >= 44:
            comp_raw = line2[0:10] + line2[13:20] + line2[21:43]
            comp_chk = line2[43]
            comp_ok = comp_chk.isdigit() and mrz_check_digit(comp_raw) == comp_chk
            result["checks"].append({"field": "mrz_composite", "passed": comp_ok, "expected": mrz_check_digit(comp_raw), "found": comp_chk})

        result["fields"]["document_number"] = pno_raw.replace("<", "")
        if nat:
            result["fields"]["nationality"] = nat
        if sex in {"M", "F"}:
            result["fields"]["gender"] = "Male" if sex == "M" else "Female"
        result["fields"]["mrz_dob_yymmdd"] = dob_raw
        result["fields"]["mrz_expiry_yymmdd"] = exp_raw
    return result


def parse_date_safe(value: str | None):
    if not value:
        return None
    for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y", "%m.%d.%Y", "%d/%m/%y", "%m/%d/%y"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    return None


def validate_document_specs(
    doc_type: str,
    fields: dict[str, str],
    raw_text: str,
    detections: Any,
    slot_label: str = "",
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Run deep document-specific rule and nit-pick layout/artifact checks.

    Returns (validations, findings).
    """
    validations: list[dict[str, str]] = []
    findings: list[dict[str, str]] = []
    normalized = re.sub(r"\s+", " ", raw_text or "")
    is_back_slot = "back" in (slot_label or "").lower()

    # 1. Generic Date Plausibility (DOB & Expiry)
    today = datetime.now(timezone.utc).date()
    for field in ("date_of_birth", "expiry_date"):
        val = fields.get(field)
        if not val:
            continue
        if field == "date_of_birth" and re.fullmatch(r"(?:19|20)\d{2}", val.strip()):
            yr = int(val.strip())
            ok = 1900 <= yr <= today.year
            validations.append({
                "field": field,
                "status": "format_valid" if ok else "review",
                "detail": "Year of birth (YOB) is within plausible range." if ok else f"Year of birth {yr} is outside plausible range.",
            })
            if not ok:
                findings.append({"severity": "review", "title": f"Implausible birth year ({yr})", "detail": f"Extracted Year of Birth '{yr}' is outside 1900–{today.year}."})
            continue
        dt = parse_date_safe(val)
        if not dt:
            validations.append({"field": field, "status": "invalid_format", "detail": f"Date '{val}' does not match standard numeric formats (DD/MM/YYYY)."})
            findings.append({"severity": "review", "title": f"Invalid {field.replace('_', ' ')} format ({val})", "detail": f"Extracted value '{val}' could not be parsed as a valid calendar date."})
        elif field == "date_of_birth" and (dt.year < 1900 or dt > today):
            validations.append({"field": field, "status": "review", "detail": f"Birth date '{val}' is in the future or pre-1900."})
            findings.append({"severity": "review", "title": f"Implausible date of birth ({val})", "detail": f"Extracted DOB '{val}' lies outside plausible human birth dates."})
        elif field == "expiry_date" and dt < today:
            validations.append({"field": field, "status": "expired", "detail": f"Expiry date '{val}' is in the past."})
            findings.append({"severity": "review", "title": f"Document expired ({val})", "detail": f"The extracted expiry date '{val}' has already passed."})
        else:
            validations.append({"field": field, "status": "format_valid", "detail": f"Valid calendar date ({val})."})

    # 2. Aadhaar Card Nit-Pick Rules
    if doc_type == "Aadhaar Card":
        num = re.sub(r"[\s-]", "", fields.get("document_number") or "")
        if num:
            starts_bad = num.startswith(("0", "1"))
            chk_ok = len(num) == 12 and num.isdigit() and verhoeff_valid(num) and not starts_bad
            if chk_ok:
                validations.append({"field": "document_number", "status": "format_valid", "detail": "12-digit Aadhaar format, leading digit (2-9), and UIDAI Verhoeff D5 checksum passed."})
            else:
                reason = "starts with 0 or 1 (disallowed by UIDAI)" if starts_bad else "failed the official UIDAI Verhoeff D5 check-digit formula"
                validations.append({"field": "document_number", "status": "review", "detail": f"Aadhaar number '{num}' {reason}."})
                findings.append({"severity": "review", "title": f"Invalid Aadhaar Checksum ({num})", "detail": f"UIDAI 12-digit Aadhaar numbers must start with 2–9 and satisfy the Verhoeff D5 check digit; '{num}' {reason}."})

        vid = re.sub(r"[\s-]", "", fields.get("virtual_id") or "")
        if vid:
            vid_ok = len(vid) == 16 and vid.isdigit() and verhoeff_valid(vid)
            validations.append({
                "field": "virtual_id",
                "status": "format_valid" if vid_ok else "review",
                "detail": "16-digit VID passed UIDAI Verhoeff D5 checksum." if vid_ok else f"16-digit VID '{vid}' failed UIDAI Verhoeff D5 checksum.",
            })
            if not vid_ok:
                findings.append({"severity": "review", "title": f"Invalid Aadhaar VID Checksum ({vid})", "detail": f"Official 16-digit Virtual IDs use the Verhoeff check-digit algorithm; '{vid}' failed verification."})

        # AI-Generated / Hallucinated Script Artifact Check on Aadhaar
        # Filter out RapidOCR's known Devanagari->CJK transliteration artifact on bilingual label lines
        non_label_lines = [
            ln for ln in (raw_text or "").splitlines()
            if not re.search(r"d\s*[o0]\s*b|yob|year\s*of\s*birth|male|female|transgender|father|husband|address|uidai|\bvid\b", ln, re.I)
        ]
        cjk_hits = re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", "\n".join(non_label_lines))
        if len(cjk_hits) >= 3:
            findings.append({
                "severity": "review",
                "title": "Non-Indian / hallucinated script glyphs detected",
                "detail": f"OCR detected foreign/garbled characters ({''.join(cjk_hits[:6])}) on an Indian Aadhaar card — a common artifact of AI-generated synthetic IDs where Devanagari script is distorted.",
            })

        # Low-confidence gibberish clusters (typical when generative AI renders background/Devanagari text)
        gibberish = []
        for item in detections or []:
            try:
                txt = str(item[1]).strip()
                conf = float(item[2]) if len(item) > 2 else 1.0
                if conf < 0.60 and len(txt) >= 4 and not re.search(r"^(dob|vid|male|female|india)$", txt, re.I) and not (re.search(r"[\u0900-\u097f]", txt) and conf >= 0.45):
                    gibberish.append(f"'{txt}' ({int(conf * 100)}%)")
            except Exception:
                continue
        if (len(gibberish) >= 3 or (len(gibberish) >= 2 and cjk_hits)) and not is_back_slot:
            findings.append({
                "severity": "review",
                "title": "Garbled or hallucinated text fragments detected",
                "detail": f"Multiple low-confidence unrecognizable text fragments were found ({', '.join(gibberish[:4])}), which frequently indicates AI-generated or poorly altered regional/header text.",
            })

        # Mandatory Front-Side Anchor Check (supports English or Hindi Aadhaar headers)
        if not is_back_slot and not re.search(r"government\s*of\s*india|uidai|unique\s*identification|भारत\s*सरकार|भारतीय\s*विशिष्ट", normalized, re.I):
            findings.append({
                "severity": "review",
                "title": "Missing official UIDAI / Government of India header",
                "detail": "Standard Aadhaar front cards print 'GOVERNMENT OF INDIA' in the header strip, which was not clearly readable.",
            })

    # 3. PAN Card Nit-Pick Rules
    elif doc_type == "PAN Card":
        pan = re.sub(r"\s+", "", (fields.get("document_number") or "")).upper()
        if pan:
            pan_match = re.fullmatch(r"([A-Z]{3})([PCHFATBLJG])([A-Z])(\d{4})([A-Z])", pan)
            if not pan_match:
                validations.append({"field": "document_number", "status": "invalid_format", "detail": f"'{pan}' does not match the mandatory 10-character PAN pattern (AAAAA9999A with valid 4th-letter entity code)."})
                findings.append({"severity": "review", "title": f"Invalid PAN Number Structure ({pan})", "detail": f"PAN '{pan}' violates the Income Tax Dept AAAAA9999A structure or entity code rule."})
            else:
                entity_char = pan_match.group(2)
                surname_initial = pan_match.group(3)
                entity_label = PAN_ENTITY_TYPES.get(entity_char, "Entity")
                validations.append({"field": "document_number", "status": "format_valid", "detail": f"Valid 10-character PAN structure ({entity_label}, 5th char '{surname_initial}')."})

                # 5th-character Surname Initial Check for Individuals ('P')
                holder_name = (fields.get("name") or "").strip()
                if entity_char == "P" and holder_name:
                    words = [re.sub(r"[^A-Za-z]", "", w).upper() for w in holder_name.split() if re.sub(r"[^A-Za-z]", "", w)]
                    if words:
                        last_initial = words[-1][0]
                        any_initial = {w[0] for w in words}
                        if surname_initial != last_initial and surname_initial not in any_initial:
                            validations.append({
                                "field": "pan_surname_rule",
                                "status": "review",
                                "detail": f"PAN 5th letter '{surname_initial}' does not match surname initial '{last_initial}' in '{holder_name}'.",
                            })
                            findings.append({
                                "severity": "review",
                                "title": f"PAN 5th-character surname mismatch ({pan})",
                                "detail": f"For individual PAN cards ('P' at 4th char), the 5th character must be the first letter of the holder's surname. '{pan}' has '{surname_initial}', whereas '{holder_name}' ends with '{words[-1]}' ('{last_initial}').",
                            })
                        elif surname_initial == last_initial:
                            validations.append({
                                "field": "pan_surname_rule",
                                "status": "format_valid",
                                "detail": f"PAN 5th character '{surname_initial}' matches holder surname '{words[-1]}'.",
                            })

        if not re.search(r"income\s*tax\s*department|permanent\s*account\s*number|आयकर\s*विभाग|स्थायी\s*खाता", normalized, re.I):
            findings.append({"severity": "review", "title": "Missing Income Tax Department anchor", "detail": "Official PAN cards must display 'INCOME TAX DEPARTMENT' / 'PERMANENT ACCOUNT NUMBER'."})

    # 4. Passport Nit-Pick Rules (ICAO 9303 TD3 + MRZ)
    elif doc_type == "Passport":
        pnum = re.sub(r"\s+", "", (fields.get("document_number") or "")).upper()
        is_indian = bool(re.search(r"\bIND\b|republic\s*of\s*india", normalized, re.I))
        if pnum and is_indian:
            ind_ok = bool(re.fullmatch(r"[A-Z]\d{7}", pnum))
            validations.append({
                "field": "document_number",
                "status": "format_valid" if ind_ok else "review",
                "detail": "Matches Indian passport format (1 uppercase letter + 7 digits)." if ind_ok else f"'{pnum}' does not match standard Indian passport format (1 letter + 7 digits).",
            })
            if not ind_ok:
                findings.append({"severity": "review", "title": f"Non-standard Indian passport number ({pnum})", "detail": f"Standard Indian passport numbers use 1 letter followed by 7 digits (e.g. Z1234567); extracted '{pnum}'."})

        mrz = parse_and_validate_mrz(raw_text or "")
        if mrz:
            failed_mrz = [c for c in mrz.get("checks", []) if not c["passed"]]
            if failed_mrz:
                bad_list = ", ".join(f"{c['field']} (expected {c['expected']}, found {c['found']})" for c in failed_mrz)
                validations.append({"field": "icao_mrz_checksum", "status": "review", "detail": f"ICAO 9303 7-3-1 Mod-10 check digit failed: {bad_list}."})
                findings.append({"severity": "review", "title": "Passport MRZ check-digit failure (ICAO 9303)", "detail": f"Machine Readable Zone failed mathematical 7-3-1 check-digit validation for: {bad_list}. Indicates forged or altered MRZ data."})
            elif mrz.get("checks"):
                validations.append({"field": "icao_mrz_checksum", "status": "format_valid", "detail": "All ICAO Doc 9303 7-3-1 Mod-10 MRZ check digits passed."})

            # Cross-check MRZ passport number vs Visual Inspection Zone (VIZ)
            mrz_pnum = mrz.get("fields", {}).get("document_number", "")
            if pnum and mrz_pnum and pnum != mrz_pnum:
                findings.append({"severity": "review", "title": "Passport VIZ vs MRZ number mismatch", "detail": f"Printed passport number '{pnum}' does not match MRZ-encoded number '{mrz_pnum}'."})

    # 5. Driving Licence Nit-Pick Rules (MoRTH / Sarathi)
    elif doc_type == "Driving Licence":
        dl_raw = re.sub(r"[\s-]", "", (fields.get("document_number") or "")).upper()
        if dl_raw:
            dl_match = re.fullmatch(r"([A-Z]{2})(\d{2})((?:19|20)\d{2})(\d{6,8})", dl_raw)
            if dl_match:
                state_code, rto_code, issue_year_str, _ = dl_match.groups()
                issue_year = int(issue_year_str)
                state_ok = state_code in INDIAN_STATE_RTO_CODES
                year_ok = 1950 <= issue_year <= today.year
                if not state_ok:
                    validations.append({"field": "document_number", "status": "review", "detail": f"State code '{state_code}' is not a valid Indian State/UT RTO code."})
                    findings.append({"severity": "review", "title": f"Invalid Indian State RTO Code ({state_code})", "detail": f"DL prefix '{state_code}' in '{dl_raw}' does not match any recognized Indian State/UT transport code."})
                elif not year_ok:
                    validations.append({"field": "document_number", "status": "review", "detail": f"DL issue year '{issue_year}' is out of range."})
                    findings.append({"severity": "review", "title": f"Implausible DL Issue Year ({issue_year})", "detail": f"Driving Licence issue year '{issue_year}' cannot be in the future or pre-1950."})
                else:
                    validations.append({"field": "document_number", "status": "format_valid", "detail": f"Valid MoRTH Sarathi DL format (State '{state_code}', RTO '{rto_code}', Year {issue_year})."})

                dob_dt = parse_date_safe(fields.get("date_of_birth"))
                if dob_dt and (issue_year - dob_dt.year) < 16:
                    validations.append({"field": "dl_issue_age", "status": "review", "detail": f"Holder age at DL issue year ({issue_year - dob_dt.year} yrs) is below legal minimum (16/18 yrs)."})
                    findings.append({"severity": "review", "title": "Impossible age at Driving Licence issue date", "detail": f"DOB year {dob_dt.year} with DL issue year {issue_year} implies license was issued at age {issue_year - dob_dt.year}."})
            else:
                valid_basic = bool(re.fullmatch(r"[A-Z0-9]{10,18}", dl_raw))
                validations.append({"field": "document_number", "status": "format_valid" if valid_basic else "invalid_format", "detail": "Matched legacy/non-standard alphanumeric DL pattern; standard Sarathi format is SSRRYYYYNNNNNNN."})

    return validations, findings
