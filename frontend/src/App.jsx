import { useCallback, useEffect, useState } from "react";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const allowed = ".png,.jpg,.jpeg,.pdf";

const DOCUMENT_PROFILES = [
  {
    id: "Aadhaar Card",
    label: "Aadhaar Card",
    badge: "2 PHOTOS",
    requiredCount: 2,
    hint: "Upload both Front Side (photo, name, DOB, 12-digit number) and Back Side (address & QR code).",
    slots: [
      { key: "front", label: "Front Side", desc: "Photo, Name, DOB & Aadhaar No" },
      { key: "back", label: "Back Side", desc: "Address, VID & QR Code" },
    ],
  },
  {
    id: "PAN Card",
    label: "PAN Card",
    badge: "1 PHOTO",
    requiredCount: 1,
    hint: "Upload the front side showing the 10-character PAN number, name, DOB, and photo.",
    slots: [
      { key: "front", label: "PAN Front Side", desc: "PAN Number, Name, DOB & Photo" },
    ],
  },
  {
    id: "Passport",
    label: "Passport",
    badge: "1 PHOTO",
    requiredCount: 1,
    hint: "Upload the passport bio/identity page showing photo, passport number, and MRZ.",
    slots: [
      { key: "bio", label: "Bio / Identity Page", desc: "Photo, Passport No & MRZ" },
    ],
  },
  {
    id: "Driving Licence",
    label: "Driving Licence",
    badge: "2 PHOTOS",
    requiredCount: 2,
    hint: "Upload both Front Side (photo, DL number, validity) and Back Side (address & QR).",
    slots: [
      { key: "front", label: "Front Side", desc: "Photo, DL No & Holder Name" },
      { key: "back", label: "Back Side", desc: "Address, Classes & QR Code" },
    ],
  },
  {
    id: "Other",
    label: "Other / Multi-ID",
    badge: "1–5 PHOTOS",
    requiredCount: 1,
    hint: "Upload 1 to 5 documents (e.g., Aadhaar + PAN together for cross-document verification).",
    slots: [],
  },
];

const overviewConcepts = [
  {
    num: "01",
    tone: "",
    title: "Multi-Signal Screening",
    subtitle: "Beyond single-factor checks",
    detail: "Combines document layout, printed text extraction, portrait photo comparison, and QR code verification so tampered IDs cannot slip past a single check.",
  },
  {
    num: "02",
    tone: "amber",
    title: "Tampering & Font Integrity",
    subtitle: "Detects subtle alterations",
    detail: "Inspects uploaded documents for inconsistent fonts, edited text regions, invalid ID number structures, and conflicting identity details across photos.",
  },
  {
    num: "03",
    tone: "green",
    title: "Explainable Risk Verdict",
    subtitle: "Transparent human review",
    detail: "Generates a clear Genuine, Suspicious, or Fake verdict with a 0–100 risk score and plain-English reasons explaining every signal found.",
  },
];

const pipelineStages = [
  { id: "input", num: "01", title: "Document & Selfie Input", tech: "Guided Upload Slots", detail: "Select the document type (Aadhaar, PAN, Passport, Driving Licence, or Multi-ID) to provide the required front/back photos and an optional live selfie." },
  { id: "preprocess", num: "02", title: "Image Alignment & Clarity", tech: "Boundary Crop & Enhancement", detail: "Automatically locates the document edges, straightens perspective distortion, reduces camera noise, and enhances clarity for accurate reading." },
  { id: "ocr", num: "03", title: "Text & Field Extraction", tech: "Structured Identity Reading", detail: "Reads printed details such as Name, Date of Birth, Gender, ID Number, Virtual ID, and Address while checking how text lines appear on the card." },
  { id: "classify", num: "04A", title: "Document Type & QR Check", tech: "Category + Online Verification", detail: "Confirms the uploaded card matches the declared category, decodes any embedded QR code, compares QR data against printed text, and verifies links online." },
  { id: "tamper", num: "04B", title: "Font & Tampering Analysis", tech: "Typography & Visual Forensics", detail: "Looks for mismatched font alignment, background patching around edited text, localized image tampering signals, and suspicious metadata markers." },
  { id: "face", num: "04C", title: "Photo & History Cross-Check", tech: "Identity Reuse Detection", detail: "Privately compares portrait photos and extracted details against previously screened records and live selfies to catch reused photos under different identities." },
  { id: "validate", num: "05", title: "Rule & Consistency Check", tech: "Format & Cross-Photo Logic", detail: "Validates ID number checksums, date plausibility, and ensures names, dates, addresses, and faces agree across all submitted photos." },
  { id: "score", num: "06", title: "Explainable Screening Report", tech: "Genuine / Suspicious / Fake", detail: "Combines all module findings into a final verdict, risk score, plain-English reasons, and a downloadable formatted PDF report." },
];

const liveChecks = [
  ["upload", "Receive and validate files"],
  ["preprocess", "Prepare & enhance document"],
  ["detect", "Locate document edges"],
  ["crop", "Perspective-crop document"],
  ["ocr", "Extract text & fields"],
  ["classification", "Verify document type"],
  ["fields", "Extract name, DOB, ID, gender"],
  ["validation", "Validate formats & rules"],
  ["qr", "Scan QR code & check online"],
  ["integrity", "Font consistency & tampering checks"],
  ["history", "Cross-check prior uploads privately"],
  ["consistency", "Cross-document consistency"],
  ["face", "Optional live selfie verification"],
  ["report", "Build explainable report"],
];

function FingerprintIcon({ className = "fingerprint-svg", gradientId = "tx-fp-grad" }) {
  return (
    <svg className={className} viewBox="0 0 48 48" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id={gradientId} x1="8" y1="8" x2="40" y2="40" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#67e8f9" />
          <stop offset="55%" stopColor="#38d9f5" />
          <stop offset="100%" stopColor="#5b8def" />
        </linearGradient>
      </defs>
      <g stroke={`url(#${gradientId})`} strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <path d="M11 22.5C11 15 16.8 9 24 9c4.2 0 8 2 10.4 5.1" />
        <path d="M36.5 19c.3 1.1.5 2.3.5 3.5v3.2c0 4.8-1.5 9.2-4.2 12.7" />
        <path d="M11.4 27.2c.4 3.8 1.9 7.3 4.3 10.1" />
        <path d="M15.4 25.4v-3.1c0-4.8 3.9-8.7 8.6-8.7 4.7 0 8.6 3.9 8.6 8.7v3.2c0 3.7-1.1 7.2-3.2 10.2" />
        <path d="M15.8 30.2c1 3.3 2.9 6.2 5.4 8.3" />
        <path d="M19.8 23.4v-1.2c0-2.3 1.9-4.2 4.2-4.2s4.2 1.9 4.2 4.2v3.3c0 4.4-1.5 8.5-4.3 11.7" />
        <path d="M24 22.2v4.6c0 3-.9 5.9-2.6 8.3" />
      </g>
    </svg>
  );
}

function getVerdict(report) {
  if (!report) return "Insufficient Data";
  if (report.verdict) return report.verdict;
  if (report.status === "insufficient_data") return "Insufficient Data";
  if ((report.risk_score || 0) >= 55) return "Fake";
  if (report.status === "review_recommended" || (report.risk_score || 0) > 0) return "Suspicious";
  return "Genuine";
}

function getVerdictKey(verdict) {
  return String(verdict || "genuine").toLowerCase().replace(/\s+/g, "_");
}

function FileThumb({ file }) {
  const [src, setSrc] = useState("");
  useEffect(() => {
    if (!file || !file.type.startsWith("image/")) {
      setSrc("");
      return;
    }
    const url = URL.createObjectURL(file);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  if (!file) return null;
  return src
    ? <img className="file-thumb-image" src={src} alt={`Preview of ${file.name}`} />
    : <span className="file-type">{file.name.split(".").pop()?.toUpperCase()}</span>;
}

function DocumentPreview({ file, croppedPreview, mode }) {
  const [src, setSrc] = useState("");
  const isImage = file && (file.type.startsWith("image/") || /\.(png|jpe?g)$/i.test(file.name));
  useEffect(() => {
    if (!isImage) {
      setSrc("");
      return;
    }
    const url = URL.createObjectURL(file);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [file, isImage]);

  if (!isImage) {
    if (croppedPreview && mode === "cropped") {
      return <img className="document-preview-image" src={croppedPreview} alt={`Processed preview of ${file?.name}`} />;
    }
    return <div className="document-pdf-preview"><span>PDF</span><strong>{file?.name}</strong><small>Document preview</small></div>;
  }

  const effectiveMode = croppedPreview ? mode : "original";
  if (effectiveMode === "split" && croppedPreview) {
    return <div className="preview-split-grid">
      <figure className="preview-split-pane">
        <span>ORIGINAL</span>
        {src && <img src={src} alt={`Original ${file.name}`} />}
      </figure>
      <figure className="preview-split-pane">
        <span>CROPPED / OCR</span>
        <img src={croppedPreview} alt={`Cropped ${file.name}`} />
      </figure>
    </div>;
  }

  return <div className="preview-crossfade-stack">
    {src && <img className={`document-preview-image preview-layer ${effectiveMode === "original" ? "visible" : "hidden"}`} src={src} alt={`Original preview of ${file.name}`} />}
    {croppedPreview && <img className={`document-preview-image preview-layer ${effectiveMode === "cropped" ? "visible" : "hidden"}`} src={croppedPreview} alt={`Cropped preview of ${file.name}`} />}
  </div>;
}

function ReportDocPreview({ doc }) {
  const [mode, setMode] = useState(doc.cropped_preview ? "cropped" : "original");
  const hasBoth = Boolean(doc.original_preview && doc.cropped_preview);
  const originalSrc = doc.original_preview || doc.document_preview;
  const croppedSrc = doc.cropped_preview || doc.document_preview;
  if (!originalSrc && !croppedSrc) return null;

  return <div className="report-doc-preview">
    <div className="report-doc-preview-bar">
      <span>{doc.crop_detected ? "PERSPECTIVE CROP READY" : "OCR VIEW"}</span>
      {hasBoth && <div className="preview-mode-toggle" role="group" aria-label={`Preview mode for ${doc.filename}`}>
        <button type="button" className={mode === "original" ? "active" : ""} onClick={() => setMode("original")}>Original</button>
        <button type="button" className={mode === "cropped" ? "active" : ""} onClick={() => setMode("cropped")}>Crop</button>
      </div>}
    </div>
    <div className="report-doc-preview-frame">
      {originalSrc && <img className={`preview-layer ${mode === "original" || !croppedSrc ? "visible" : "hidden"}`} src={originalSrc} alt={`Original ${doc.filename}`} />}
      {croppedSrc && <img className={`preview-layer ${mode === "cropped" ? "visible" : "hidden"}`} src={croppedSrc} alt={`Cropped ${doc.filename}`} />}
    </div>
  </div>;
}

function formatDate(value) {
  return new Date(value).toLocaleString();
}

function InteractiveReport({ report, onDownloadPdf, onDownloadJson, pdfBusy }) {
  const [reportTab, setReportTab] = useState("overview");
  useEffect(() => { setReportTab("overview"); }, [report?.screening_id]);

  if (!report) return null;
  const reportVerdict = getVerdict(report);
  const reportVerdictKey = getVerdictKey(reportVerdict);
  const totalQrFound = report.documents?.filter(d => d.qr_verification?.found).length || 0;
  const totalPhotoAlerts = report.photo_identity_alerts?.length || 0;

  return <article className={`panel report-panel verdict-border-${reportVerdictKey}`}>
    <div className="report-hero-bar">
      <div className="report-hero-main">
        <div className="report-badge-row">
          <span className={`verdict-pill large ${reportVerdictKey}`}>{reportVerdict}</span>
          <span className="eyebrow">REPORT #{report.screening_id.slice(0, 8).toUpperCase()}</span>
          {report.selected_document_type && <span className="doc-declared-tag">Declared: {report.selected_document_type}</span>}
        </div>
        <h3>{report.summary}</h3>
        <small className="report-timestamp">Screened on {formatDate(report.created_at)} · Checked against {report.historical_document_count || 0} indexed record(s)</small>
      </div>
      <div className="report-score-actions">
        <div className={`score-box ${reportVerdictKey}`} aria-label={`Risk score ${report.risk_score} out of 100`}>
          <strong>{report.risk_score}<small> / 100</small></strong>
          <span>RISK SCORE</span>
          <div className="score-meter"><div className="score-meter-fill" style={{ width: `${Math.max(4, report.risk_score)}%` }}/></div>
        </div>
        <div className="report-export-buttons">
          <button type="button" className="primary-button pdf-btn" disabled={pdfBusy} onClick={() => onDownloadPdf(report.screening_id, report.report_token)}>
            {pdfBusy ? "Building PDF…" : "Download PDF"}
          </button>
          <button type="button" className="secondary-button export-btn" onClick={() => onDownloadJson(report)}>Export JSON</button>
        </div>
      </div>
    </div>

    <div className={`why-verdict-panel ${reportVerdictKey}`}>
      <div className="why-verdict-head">
        <strong>Why was this marked {reportVerdict}?</strong>
        <span>{report.risk_reasons_detailed?.length ? `${report.risk_reasons_detailed.length} issue(s) flagged` : "No anomalies detected"}</span>
      </div>
      {report.risk_reasons_detailed?.length > 0 ? <div className="reason-cards">
        {report.risk_reasons_detailed.map((reason, idx) => <div className={`reason-card sev-${reason.severity}`} key={idx}>
          <div className="reason-card-top">
            <span className={`sev-badge ${reason.severity}`}>{reason.severity.toUpperCase()} RISK · {reason.points}</span>
            <small>{reason.document}</small>
          </div>
          <strong>{reason.title}</strong>
          <p>{reason.explanation}</p>
        </div>)}
      </div> : <div className="reason-pass-box">
        <span>✓</span>
        <p>{report.risk_reasons?.[0] || "All automated checks passed cleanly without tampering, font, checksum, or photo-mismatch warnings."}</p>
      </div>}
      {report.genuine_id_notice && <div className={`genuine-top-callout scope-${report.genuine_id_notice.scope}`}>
        <div className="genuine-top-callout-head">
          <span className="genuine-id-badge ok">✓ {report.genuine_id_notice.badge}</span>
          <strong>{report.genuine_id_notice.title}</strong>
        </div>
        <p>{report.genuine_id_notice.detail}</p>
      </div>}
    </div>

    <div className="report-tabs" role="tablist" aria-label="Report details sections">
      <button type="button" role="tab" aria-selected={reportTab === "overview"} className={reportTab === "overview" ? "active" : ""} onClick={() => setReportTab("overview")}>
        Extracted Details ({report.documents.length})
      </button>
      <button type="button" role="tab" aria-selected={reportTab === "history"} className={reportTab === "history" ? "active" : ""} onClick={() => setReportTab("history")}>
        Photo &amp; History Match {totalPhotoAlerts > 0 ? <em className="tab-alert">{totalPhotoAlerts}</em> : null}
      </button>
      <button type="button" role="tab" aria-selected={reportTab === "forensics"} className={reportTab === "forensics" ? "active" : ""} onClick={() => setReportTab("forensics")}>
        Forensics &amp; Font Check
      </button>
      <button type="button" role="tab" aria-selected={reportTab === "qr"} className={reportTab === "qr" ? "active" : ""} onClick={() => setReportTab("qr")}>
        QR &amp; Online Check {totalQrFound > 0 ? <em className="tab-ok">QR</em> : null}
      </button>
      <button type="button" role="tab" aria-selected={reportTab === "ocr"} className={reportTab === "ocr" ? "active" : ""} onClick={() => setReportTab("ocr")}>
        Raw OCR Text
      </button>
    </div>

    {reportTab === "overview" && <div className="report-tab-body">
      <div className="report-grid">{report.documents.map((doc, index) => <div className="document-result" key={`${doc.filename}-${index}`}>
        <div className="doc-result-header">
          {(doc.face_preview || doc.document_preview) && <img className="doc-mini-thumb" src={doc.face_preview || doc.document_preview} alt={doc.face_preview ? `Face from ${doc.filename}` : doc.filename} />}
          <div className="document-title">
            <div className="doc-slot-line">
              {doc.slot_label && <span className="slot-pill">{doc.slot_label}</span>}
              <strong>{doc.filename}</strong>
            </div>
            <span>Detected: {doc.document_type}{doc.type_confidence != null ? ` (${Math.round(doc.type_confidence * 100)}%)` : ""} · OCR {doc.ocr_status}</span>
          </div>
        </div>
        <ReportDocPreview doc={doc} />
        <div className="field-grid">
          {Object.entries(doc.extracted_fields).length
            ? Object.entries(doc.extracted_fields).map(([field, value]) => <div className="field-kv-card" key={field}><span>{field.replaceAll("_", " ")}</span><strong>{value}</strong></div>)
            : <div className="empty-result">No structured fields detected on this photo (common for back-side or low-contrast scans).</div>}
        </div>
        {doc.field_validation?.length > 0 && <div className="validation-list">
          <strong>Rule &amp; Checksum Validation</strong>
          {doc.field_validation.map(check => <div className="validation-row" key={check.field}>
            <b className={check.status}>{check.field.replaceAll("_", " ")} · {check.status.replaceAll("_", " ")}</b>
            <span>{check.detail}</span>
          </div>)}
        </div>}
      </div>)}</div>
    </div>}

    {reportTab === "history" && <div className="report-tab-body">
      <div className="consistency-block top-clean">
        <h4>Automatic Photo &amp; Identity Cross-Check</h4>
        <p className="muted">TraceX automatically compares portrait faces and identity fields against {report.historical_document_count || 0} indexed record(s) to detect reused photos with altered details.</p>
        {report.historical_comparisons?.length ? <div className="history-match-grid">
          {report.historical_comparisons.map((match, idx) => {
            const ga = match.genuine_assessment;
            const currIsGenuine = ga && (ga.winner === "current" || ga.winner === "both");
            const prevIsGenuine = ga && (ga.winner === "previous" || ga.winner === "both");
            return <div className={`historical-match ${match.status}`} key={`${match.previous_screening_id}-${idx}`}>
            <div className="historical-match-heading">
              <div className="face-pair-thumbs">
                {match.current_face_preview && <figure>
                  <img src={match.current_face_preview} alt="Current upload face"/>
                  <figcaption>Current</figcaption>
                  {currIsGenuine && <span className="thumb-genuine-tag">GENUINE ID</span>}
                </figure>}
                {match.previous_face_preview && <figure>
                  <img src={match.previous_face_preview} alt="Previous upload face"/>
                  <figcaption>Matched</figcaption>
                  {prevIsGenuine && <span className="thumb-genuine-tag">GENUINE ID</span>}
                </figure>}
              </div>
              <span>
                <strong>{match.filename} vs {match.previous_filename}</strong>
                <small>Record {match.previous_screening_id.slice(0, 8)} · {formatDate(match.previous_created_at)}</small>
                <small>Method: {match.match_method}{match.face_similarity != null ? ` · Face Match ${Math.round(match.face_similarity * 100)}%` : ""} · Visual {Math.round(match.visual_similarity * 100)}%</small>
              </span>
              <b className={match.status}>{match.status.replaceAll("_", " ")}</b>
            </div>
            {ga && <div className={`genuine-id-panel winner-${ga.winner}`}>
              <div className="genuine-id-head">
                <span className={`genuine-id-badge ${ga.winner === "neither" ? "bad" : ga.winner === "tie" ? "warn" : "ok"}`}>
                  {ga.winner === "neither" ? "✕" : ga.winner === "tie" ? "⚠" : "✓"} {ga.tag}
                </span>
                <small>Checksum (Verhoeff / PAN / MRZ / DL) &amp; Integrity Audit</small>
              </div>
              <p>{ga.summary}</p>
            </div>}
            {match.field_comparisons?.length > 0 && <div className="historical-fields">
              {match.field_comparisons.map(item => <div className="historical-field-row" key={item.field}>
                <span>{item.field.replaceAll("_", " ")}</span>
                <small>{item.previous || "—"} <i>→</i> {item.current || "—"}</small>
                <b className={item.status}>{item.status.replaceAll("_", " ")}</b>
              </div>)}
            </div>}
          </div>;
          })}
        </div> : <div className="empty-tab-box">Checked {report.historical_document_count || 0} indexed record(s): no matching portrait face or duplicate document template was found.</div>}
      </div>

      <div className="consistency-block">
        <h4>Cross-document consistency (within this submission)</h4>
        {report.consistency_checks.map(item => <div className="consistency-row" key={item.field}><span>{item.field.replaceAll("_", " ")}</span><b className={item.status}>{item.status.replaceAll("_", " ")}</b><small>{item.detail}</small></div>)}
      </div>

      <div className="consistency-block">
        <h4>Live selfie vs document photo <b className={`face-status ${report.face_comparison.status}`}>{report.face_comparison.status.replaceAll("_", " ")}</b></h4>
        <div className="selfie-compare-row">
          {report.face_comparison.reference_face_preview && <figure><img src={report.face_comparison.reference_face_preview} alt="Live selfie"/><figcaption>Live Selfie</figcaption></figure>}
          {report.face_comparison.document_face_preview && <figure><img src={report.face_comparison.document_face_preview} alt="Document face"/><figcaption>Document Photo</figcaption></figure>}
          <p className="muted">{report.face_comparison.message}</p>
        </div>
      </div>
    </div>}

    {reportTab === "forensics" && <div className="report-tab-body">
      <div className="report-grid">{report.documents.map((doc, index) => <div className="document-result" key={`for-${doc.filename}-${index}`}>
        <div className="document-title"><strong>{doc.filename}</strong><span>Font Consistency, Visual Forensics &amp; Metadata</span></div>
        {doc.font_analysis && <div className={`forensic-box ${doc.font_analysis.status}`}>
          <div className="forensic-box-head">
            <strong>Font &amp; Typography Consistency</strong>
            <span className={`forensic-pill ${doc.font_analysis.status}`}>{doc.font_analysis.status}</span>
          </div>
          {doc.font_analysis.expected_fonts && <p><b>Official Font Spec:</b> {doc.font_analysis.expected_fonts}{doc.font_analysis.standard ? ` (${doc.font_analysis.standard})` : ""}</p>}
          <p>{doc.font_analysis.summary}</p>
          {doc.font_analysis.regions_analyzed > 0 && <small>Text lines analyzed: {doc.font_analysis.regions_analyzed} · Median tilt: {doc.font_analysis.median_angle_deg}° · Sharpness: {doc.font_analysis.median_sharpness}{doc.font_analysis.median_stroke_ratio != null ? ` · Stroke ratio: ${doc.font_analysis.median_stroke_ratio}` : ""}</small>}
        </div>}
        <div className="findings-stack">
          {doc.findings.map((finding, i) => <div className={`finding ${finding.severity}`} key={`${finding.title}-${i}`}><strong>{finding.title}</strong><span>{finding.detail}</span></div>)}
        </div>
      </div>)}</div>
    </div>}

    {reportTab === "qr" && <div className="report-tab-body">
      <div className="report-grid">{report.documents.map((doc, index) => {
        const qr = doc.qr_verification;
        return <div className="document-result" key={`qr-${doc.filename}-${index}`}>
          <div className="document-title"><strong>{doc.filename}</strong><span>QR Code &amp; Online Verification</span></div>
          {qr?.found ? <>
            <div className={`forensic-box ${qr.status === "mismatch" ? "inconsistent" : "consistent"}`}>
              <div className="forensic-box-head">
                <strong>QR Format: {(qr.format || "text").replaceAll("_", " ").toUpperCase()}</strong>
                <span className={`forensic-pill ${qr.status === "mismatch" ? "inconsistent" : "consistent"}`}>{qr.status.replaceAll("_", " ")}</span>
              </div>
              <p>{qr.detail}</p>
            </div>
            {qr.online_verification?.attempted && <div className="qr-online-box">
              <strong>Internet Verification Result</strong>
              <div><span>URL Checked:</span><code>{qr.online_verification.url}</code></div>
              <div><span>Status:</span><b>{qr.online_verification.reachable ? `Reachable (HTTP ${qr.online_verification.http_status})` : qr.online_verification.status}</b></div>
              <p>{qr.online_verification.detail}</p>
            </div>}
            {qr.decoded_fields && Object.keys(qr.decoded_fields).length > 0 && <div className="field-grid">
              {Object.entries(qr.decoded_fields).map(([k, v]) => <div className="field-kv-card" key={k}><span>QR {k.replaceAll("_", " ")}</span><strong>{v}</strong></div>)}
            </div>}
            {qr.qr_ocr_comparisons?.length > 0 && <div className="validation-list">
              <strong>QR Payload vs Printed OCR Text</strong>
              {qr.qr_ocr_comparisons.map(c => <div className="historical-field-row" key={c.field}>
                <span>{c.field.replaceAll("_", " ")}</span>
                <small>QR: {c.qr} <i>vs</i> OCR: {c.ocr}</small>
                <b className={c.status === "match" ? "same" : "changed"}>{c.status}</b>
              </div>)}
            </div>}
          </> : <div className="empty-tab-box">{qr?.detail || "No QR code detected in this image."}</div>}
        </div>;
      })}</div>
    </div>}

    {reportTab === "ocr" && <div className="report-tab-body">
      <div className="report-grid">{report.documents.map((doc, index) => <div className="document-result" key={`ocr-${doc.filename}-${index}`}>
        <div className="document-title"><strong>{doc.filename}</strong><span>OCR Status: {doc.ocr_status}</span></div>
        <pre className="ocr-full-pre">{doc.text_preview || "No OCR text extracted."}</pre>
      </div>)}</div>
    </div>}

    <p className="report-footnote">ⓘ {report.limitations?.[0] || "Academic prototype heuristics assist human review and do not replace official issuer verification."}</p>
  </article>;
}

export default function App() {
  const [page, setPage] = useState("overview");
  const [apiStatus, setApiStatus] = useState("Checking");
  const [selectedDocType, setSelectedDocType] = useState("Aadhaar Card");
  const [slotFiles, setSlotFiles] = useState({});
  const [otherFiles, setOtherFiles] = useState([]);
  const [previewIndex, setPreviewIndex] = useState(0);
  const [previewMode, setPreviewMode] = useState("original");
  const [referenceFace, setReferenceFace] = useState(null);
  const [busy, setBusy] = useState(false);
  const [pdfBusy, setPdfBusy] = useState(false);
  const [error, setError] = useState("");
  const [report, setReport] = useState(null);
  const [selectedStage, setSelectedStage] = useState(0);
  const [dragging, setDragging] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState({
    checks: {},
    currentStage: "",
    currentFile: "",
    detail: "",
    liveFields: {},
    documentRegions: [],
    croppedPreviews: {},
    active: false,
  });

  // Admin state (sessionStorage keeps admin logged in during browser tab session)
  const [adminToken, setAdminToken] = useState(() => sessionStorage.getItem("tracex_admin_token") || "");
  const [adminUser, setAdminUser] = useState(() => sessionStorage.getItem("tracex_admin_user") || "");
  const [adminForm, setAdminForm] = useState({ username: "", password: "" });
  const [adminError, setAdminError] = useState("");
  const [adminBusy, setAdminBusy] = useState(false);
  const [adminDashboard, setAdminDashboard] = useState(null);
  const [adminCategory, setAdminCategory] = useState("all");
  const [adminSearch, setAdminSearch] = useState("");
  const [adminSelectedReport, setAdminSelectedReport] = useState(null);

  const activeProfile = DOCUMENT_PROFILES.find(p => p.id === selectedDocType) || DOCUMENT_PROFILES[0];
  const isSlotMode = activeProfile.slots.length > 0;
  const activeFiles = isSlotMode
    ? activeProfile.slots.map(slot => slotFiles[slot.key]).filter(Boolean)
    : otherFiles;
  const activeSlotLabels = isSlotMode
    ? activeProfile.slots.filter(slot => slotFiles[slot.key]).map(slot => slot.label)
    : otherFiles.map((_, idx) => `Document ${idx + 1}`);
  const missingRequiredCount = isSlotMode
    ? activeProfile.slots.filter(slot => !slotFiles[slot.key]).length
    : (otherFiles.length === 0 ? 1 : 0);

  const refreshHealth = useCallback(async () => {
    try {
      const healthResponse = await fetch(`${API}/api/health`);
      if (!healthResponse.ok) throw new Error("Service unavailable");
      const health = await healthResponse.json();
      setApiStatus(health.status === "healthy" ? "Connected" : "Offline");
    } catch {
      setApiStatus("Offline");
    }
  }, []);

  useEffect(() => { refreshHealth(); }, [refreshHealth]);

  const loadAdminDashboard = useCallback(async (tokenOverride) => {
    const activeToken = tokenOverride || adminToken;
    if (!activeToken) return;
    setAdminBusy(true);
    setAdminError("");
    try {
      const response = await fetch(`${API}/api/admin/dashboard`, {
        headers: { Authorization: `Bearer ${activeToken}` },
      });
      if (response.status === 401) {
        sessionStorage.removeItem("tracex_admin_token");
        sessionStorage.removeItem("tracex_admin_user");
        setAdminToken("");
        setAdminUser("");
        setAdminDashboard(null);
        setAdminError("Admin session expired. Please sign in again.");
        return;
      }
      if (!response.ok) throw new Error("Failed to load admin records.");
      setAdminDashboard(await response.json());
    } catch (err) {
      setAdminError(err.message || "Could not load admin dashboard.");
    } finally {
      setAdminBusy(false);
    }
  }, [adminToken]);

  useEffect(() => {
    if (page === "admin" && adminToken) {
      loadAdminDashboard(adminToken);
    }
  }, [page, adminToken, loadAdminDashboard]);

  async function handleAdminLogin(event) {
    event.preventDefault();
    setAdminBusy(true);
    setAdminError("");
    try {
      const response = await fetch(`${API}/api/admin/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(adminForm),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Invalid credentials.");
      sessionStorage.setItem("tracex_admin_token", data.token);
      sessionStorage.setItem("tracex_admin_user", data.username);
      setAdminToken(data.token);
      setAdminUser(data.username);
      setAdminForm({ username: "", password: "" });
      await loadAdminDashboard(data.token);
    } catch (err) {
      setAdminError(err.message || "Login failed.");
    } finally {
      setAdminBusy(false);
    }
  }

  async function handleAdminLogout() {
    if (adminToken) {
      fetch(`${API}/api/admin/logout`, {
        method: "POST",
        headers: { Authorization: `Bearer ${adminToken}` },
      }).catch(() => {});
    }
    sessionStorage.removeItem("tracex_admin_token");
    sessionStorage.removeItem("tracex_admin_user");
    setAdminToken("");
    setAdminUser("");
    setAdminDashboard(null);
    setAdminSelectedReport(null);
    setAdminError("");
  }

  async function openAdminReport(screeningId) {
    if (!adminToken) return;
    setAdminBusy(true);
    setAdminError("");
    try {
      const response = await fetch(`${API}/api/admin/screenings/${screeningId}`, {
        headers: { Authorization: `Bearer ${adminToken}` },
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not open report.");
      setAdminSelectedReport(data);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setAdminError(err.message);
    } finally {
      setAdminBusy(false);
    }
  }

  async function deleteAdminScreening(screeningId) {
    if (!adminToken) return;
    setAdminError("");
    try {
      const response = await fetch(`${API}/api/admin/screenings/${screeningId}`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${adminToken}` },
      });
      if (!response.ok) throw new Error("Could not delete record.");
      if (adminSelectedReport?.screening_id === screeningId) setAdminSelectedReport(null);
      await loadAdminDashboard(adminToken);
    } catch (err) {
      setAdminError(err.message);
    }
  }

  function handleDocTypeChange(nextType) {
    setSelectedDocType(nextType);
    setSlotFiles({});
    setOtherFiles([]);
    setPreviewIndex(0);
    setPreviewMode("original");
    setError("");
  }

  function setSlotFile(slotKey, file) {
    if (!file) return;
    setError("");
    setSlotFiles(prev => ({ ...prev, [slotKey]: file }));
    setPreviewMode("original");
  }

  function removeSlotFile(slotKey) {
    setSlotFiles(prev => {
      const copy = { ...prev };
      delete copy[slotKey];
      return copy;
    });
    setPreviewIndex(0);
  }

  function addOtherFiles(incoming) {
    const picked = Array.from(incoming || []);
    if (otherFiles.length + picked.length > 5) {
      setError("A screening can include up to 5 documents.");
      return;
    }
    setError("");
    setPreviewIndex(otherFiles.length);
    setPreviewMode("original");
    setOtherFiles(current => [...current, ...picked]);
  }

  async function runScreening(event) {
    event.preventDefault();
    if (!activeFiles.length) return;
    if (missingRequiredCount > 0) {
      setError(`Please upload all ${activeProfile.requiredCount} required photo(s) for ${activeProfile.label}.`);
      return;
    }
    const checks = Object.fromEntries(liveChecks.map(([key]) => [key, "pending"]));
    checks.upload = "running";
    setAnalysisProgress({
      checks,
      currentStage: "upload",
      currentFile: "",
      detail: "Sending files to the local analysis service",
      liveFields: {},
      documentRegions: [],
      croppedPreviews: {},
      active: true,
    });
    setBusy(true);
    setError("");
    setReport(null);

    const body = new FormData();
    activeFiles.forEach(file => body.append("files", file));
    if (referenceFace) body.append("reference_face", referenceFace);
    body.append("selected_document_type", selectedDocType);
    body.append("slot_labels", JSON.stringify(activeSlotLabels));

    async function handleStreamEvent(message) {
      if (message.type === "error") throw new Error(message.message || "Screening failed.");
      if (message.type === "progress") {
        setAnalysisProgress(current => {
          const nextChecks = { ...current.checks, [message.stage]: message.status };
          if (message.stage === "face" && message.detail?.startsWith("No live selfie")) nextChecks.face = "skipped";
          const hasFields = message.fields && Object.keys(message.fields).length > 0;
          const liveFields = hasFields && message.filename
            ? { ...current.liveFields, [message.filename]: { ...(current.liveFields[message.filename] || {}), ...message.fields } }
            : current.liveFields;
          const croppedPreviews = message.cropped_preview && message.filename
            ? { ...current.croppedPreviews, [message.filename]: message.cropped_preview }
            : current.croppedPreviews;
          return {
            ...current,
            checks: nextChecks,
            currentStage: message.stage,
            currentFile: message.filename || current.currentFile,
            detail: message.detail || "",
            liveFields,
            croppedPreviews,
            documentRegions: message.document_regions?.length ? message.document_regions : current.documentRegions,
            active: true,
          };
        });
        const matchingFile = activeFiles.findIndex(file => file.name === message.filename);
        if (matchingFile >= 0) {
          setPreviewIndex(matchingFile);
          if (message.cropped_preview) setPreviewMode("cropped");
        }
        const hasField = message.fields && Object.keys(message.fields).length > 0;
        const stageHold = message.status === "running"
          ? ({ detect: 420, crop: 460, ocr: 420, qr: 360, fields: hasField ? 180 : 320, history: 420 }[message.stage] || 0)
          : (["detect", "crop", "ocr", "history"].includes(message.stage) ? 200 : 0);
        if (stageHold) await new Promise(resolve => window.setTimeout(resolve, stageHold));
      }
      if (message.type === "complete") {
        setReport(message.report);
        setAnalysisProgress(current => ({ ...current, active: false, currentStage: "complete", detail: "Report ready" }));
      }
      return message.type === "complete";
    }

    try {
      const response = await fetch(`${API}/api/screenings/stream`, { method: "POST", body });
      if (!response.ok) {
        let message = "Screening failed.";
        try { message = (await response.json()).detail || message; } catch { /* keep fallback */ }
        throw new Error(message);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let complete = false;
      while (!complete) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() || "";
        for (const block of blocks) {
          const data = block.split(/\r?\n/).find(line => line.startsWith("data:"))?.slice(5).trim();
          if (data) complete = await handleStreamEvent(JSON.parse(data)) || complete;
        }
        if (done) break;
      }
      if (buffer.trim()) {
        const data = buffer.split(/\r?\n/).find(line => line.startsWith("data:"))?.slice(5).trim();
        if (data) complete = await handleStreamEvent(JSON.parse(data)) || complete;
      }
      if (!complete) throw new Error("The analysis connection ended before the report was ready.");
      await refreshHealth();
      const reportEl = document.getElementById("screening-report-anchor");
      if (reportEl) reportEl.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      setError(err.message);
      setAnalysisProgress(current => ({ ...current, active: false }));
    } finally {
      setBusy(false);
    }
  }

  const changePage = next => { setPage(next); setError(""); window.scrollTo({ top: 0, behavior: "smooth" }); };
  const previewFile = activeFiles.length ? activeFiles[Math.min(previewIndex, activeFiles.length - 1)] : null;
  const croppedPreview = previewFile ? analysisProgress.croppedPreviews[previewFile.name] : null;
  const previewStages = {
    detect: "Locating document edges",
    crop: "Cropping document area",
    ocr: "Reading printed text & fonts",
    qr: "Scanning QR & online check",
    fields: "Extracting document details",
  };
  const previewStatus = busy ? (previewStages[analysisProgress.currentStage] || "Processing document") : report ? "Analysis complete" : "Preview ready";
  const completedChecksCount = liveChecks.filter(([key]) => ["complete", "warning", "skipped"].includes(analysisProgress.checks[key])).length;
  const progressPercent = Math.round((completedChecksCount / liveChecks.length) * 100);

  function resetScreening() {
    setSlotFiles({});
    setOtherFiles([]);
    setReferenceFace(null);
    setReport(null);
    setError("");
    setPreviewIndex(0);
    setPreviewMode("original");
    setAnalysisProgress({ checks: {}, currentStage: "", currentFile: "", detail: "", liveFields: {}, documentRegions: [], croppedPreviews: {}, active: false });
  }

  function downloadReportJson(targetReport) {
    if (!targetReport) return;
    const blob = new Blob([JSON.stringify(targetReport, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `tracex-report-${targetReport.screening_id?.slice(0, 8) || "local"}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  async function downloadReportPdf(screeningId, reportToken) {
    if (!screeningId || pdfBusy) return;
    setPdfBusy(true);
    setError("");
    setAdminError("");
    try {
      const headers = {};
      const qs = reportToken ? `?token=${encodeURIComponent(reportToken)}` : "";
      if (adminToken && !reportToken) headers.Authorization = `Bearer ${adminToken}`;
      if (adminToken && page === "admin") headers.Authorization = `Bearer ${adminToken}`;
      const response = await fetch(`${API}/api/screenings/${screeningId}/pdf${qs}`, { headers });
      if (!response.ok) throw new Error("Could not generate PDF report.");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `TraceX-Report-${screeningId.slice(0, 8)}.pdf`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      if (page === "admin") setAdminError(err.message || "PDF download failed.");
      else setError(err.message || "PDF download failed.");
    } finally {
      setPdfBusy(false);
    }
  }

  const categoryMap = {
    all: adminDashboard?.all_screenings || [],
    fraud: adminDashboard?.categories?.fraud_ids || [],
    suspicious: adminDashboard?.categories?.suspicious_ids || [],
    real: adminDashboard?.categories?.real_ids || [],
    insufficient: adminDashboard?.categories?.insufficient_ids || [],
  };
  const visibleAdminItems = (categoryMap[adminCategory] || []).filter(item => {
    if (!adminSearch.trim()) return true;
    const q = adminSearch.toLowerCase();
    return (
      item.screening_id.toLowerCase().includes(q)
      || (item.selected_document_type || "").toLowerCase().includes(q)
      || item.holder_names.some(n => n.toLowerCase().includes(q))
      || item.document_numbers.some(n => n.toLowerCase().includes(q))
      || item.filenames.some(f => f.toLowerCase().includes(q))
    );
  });

  const headingTitle = page === "overview" ? "Overview" : page === "screening" ? "Document screening" : "Admin portal";

  return <div className="workspace-shell">
    <header className="workspace-bar" id="top">
      <a className="brand" href="#top" onClick={() => changePage("overview")} aria-label="TraceX home">
        <span className="brand-mark"><FingerprintIcon gradientId="tx-brand-fp" /></span>
        <span className="brand-copy">
          <span className="brand-name">Trace<span className="accent">X</span></span>
          <small className="brand-sub">IDENTITY INTELLIGENCE</small>
        </span>
      </a>
      <div className="workspace-heading"><span className="eyebrow">TRACEX <b>/</b> WORKSPACE</span><h1>{headingTitle}</h1></div>
      <nav className="top-navigation" aria-label="Workspace pages">
        <button type="button" className={page === "overview" ? "selected" : ""} onClick={() => changePage("overview")}>Overview</button>
        <button type="button" className={page === "screening" ? "selected" : ""} onClick={() => changePage("screening")}>Document screening</button>
      </nav>
      <div className="header-right-controls">
        <span className={`api-corner-status ${apiStatus.toLowerCase()}`} role="status" aria-live="polite"><i/>API {apiStatus}</span>
        <button
          type="button"
          className={`admin-corner-button ${page === "admin" ? "active" : ""} ${adminToken ? "authed" : ""}`}
          onClick={() => changePage("admin")}
        >
          <span>{adminToken ? "🔓" : "🔒"}</span>
          <span>{adminToken ? `Admin · ${adminUser}` : "Admin"}</span>
        </button>
      </div>
    </header>

    <main className={`page-content ${page}-page`} key={page}>
      {page === "overview" ? <>
        <section className="welcome overview-hero">
          <div className="hero-copy"><div className="eyebrow cyan">AI-POWERED IDENTITY SCREENING</div>
            <h2>Detect. Analyze.<br/><span>Verify every signal.</span></h2>
            <p>TraceX helps reviewers screen identity documents by combining visual alignment, text reading, font forensics, QR verification, and photo matching in one explainable workflow.</p>
            <button type="button" className="primary-button" onClick={() => changePage("screening")}>Start a screening <span>↗</span></button>
          </div>
          <div className="hero-scanner-stage" aria-hidden="true">
            <div className="scanner-aura" />
            <div className="scanner-ring ring-outer" />
            <div className="scanner-ring ring-pulse-a" />
            <div className="scanner-ring ring-pulse-b" />
            <div className="scanner-ring ring-mid" />
            <div className="scanner-core">
              <div className="scanner-core-glow" />
              <FingerprintIcon className="scanner-fingerprint" gradientId="tx-hero-fp" />
              <div className="scanner-beam" />
            </div>
            <div className="scanner-chip chip-ocr">
              <i className="chip-dot cyan" />
              <span>OCR extraction</span>
              <strong>READY</strong>
            </div>
            <div className="scanner-chip chip-evidence">
              <svg className="chip-shield" viewBox="0 0 20 20" fill="none">
                <path d="M10 2.5 16 5v4.6c0 3.7-2.5 6.8-6 7.9-3.5-1.1-6-4.2-6-7.9V5l6-2.5Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
                <path d="m7.6 10.1 1.6 1.6 3.3-3.4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span>Evidence-linked</span>
            </div>
            <div className="scanner-chip chip-visual">
              <i className="chip-dot violet" />
              <span>Visual analysis</span>
              <strong>ACTIVE</strong>
            </div>
          </div>
          <div className="grid-glow"/>
          <div className="hero-foot"><span><i className="status-dot"/> PRIVACY-FIRST SCREENING WORKSPACE</span><span>TRACEX · CONCEPT OVERVIEW</span></div>
        </section>

        <section className="metrics overview-metrics" aria-label="Core project concepts">
          {overviewConcepts.map(concept => <article className="metric concept-card" key={concept.num}>
            <span className={`metric-icon ${concept.tone}`}>{concept.num}</span>
            <small>{concept.subtitle}</small>
            <strong className="concept-title">{concept.title}</strong>
            <p className="concept-desc">{concept.detail}</p>
          </article>)}
        </section>

        <section className="overview-section pipeline-section">
          <div className="section-title"><div><span className="eyebrow">HOW THE SYSTEM WORKS</span><h2>Conceptual workflow</h2></div><span className="step-tag">END-TO-END FLOW</span></div>
          <div className="pipeline-layout">
            <div className="flowchart-stack" role="list" aria-label="TraceX conceptual stages">
              {pipelineStages.slice(0, 3).map((stage, index) => <button type="button" className={`pipeline-step ${selectedStage === index ? "active" : ""}`} key={stage.id} onClick={() => setSelectedStage(index)}>
                <span className="pipeline-step-number">{stage.num}</span><span className="pipeline-step-copy"><strong>{stage.title}</strong><small>{stage.tech}</small></span><span className="pipeline-step-arrow">›</span>
              </button>)}
              <div className="flowchart-connector" aria-hidden="true"><span>PARALLEL CHECKS</span></div>
              <div className="flowchart-parallel">
                {pipelineStages.slice(3, 6).map((stage, offset) => {
                  const index = offset + 3;
                  return <button type="button" className={`pipeline-step parallel-card ${selectedStage === index ? "active" : ""}`} key={stage.id} onClick={() => setSelectedStage(index)}>
                    <span className="pipeline-step-number">{stage.num}</span>
                    <span className="pipeline-step-copy"><strong>{stage.title}</strong><small>{stage.tech}</small></span>
                  </button>;
                })}
              </div>
              <div className="flowchart-connector" aria-hidden="true"><span>FINAL ASSESSMENT</span></div>
              {pipelineStages.slice(6).map((stage, offset) => {
                const index = offset + 6;
                return <button type="button" className={`pipeline-step ${selectedStage === index ? "active" : ""}`} key={stage.id} onClick={() => setSelectedStage(index)}>
                  <span className="pipeline-step-number">{stage.num}</span><span className="pipeline-step-copy"><strong>{stage.title}</strong><small>{stage.tech}</small></span><span className="pipeline-step-arrow">›</span>
                </button>;
              })}
            </div>
            <article className="panel pipeline-detail">
              <span className="detail-index">STAGE {pipelineStages[selectedStage].num}</span>
              <h3>{pipelineStages[selectedStage].title}</h3>
              <span className="detail-tech-pill">{pipelineStages[selectedStage].tech}</span>
              <p>{pipelineStages[selectedStage].detail}</p>
              <div className="detail-actions">
                <button type="button" className="secondary-button" onClick={() => changePage("screening")}>Screen a Document →</button>
              </div>
              <div className="detail-status"><i className="status-dot"/> PRIVATE BY DEFAULT · ADMIN-ONLY HISTORY</div>
            </article>
          </div>
        </section>
      </> : page === "screening" ? <>
        <section className="screening-intro"><div><span className="eyebrow cyan">NEW ANALYSIS <b>/</b> PRIVATE SESSION</span><h2>Document screening</h2><p>Choose your document type, upload the required photo(s), and TraceX will screen text, fonts, QR codes, image integrity, and identity consistency.</p></div><div className="screening-step-tag"><span>STEP</span><strong>01</strong><small>UPLOAD</small></div></section>
        <div className="screening-layout">
          <section className="panel upload-panel">
            <div className="panel-heading">
              <div><span className="eyebrow">1. SELECT DOCUMENT TYPE</span><h3>Which document are you screening?</h3></div>
              <span className="step-tag">{isSlotMode ? `${activeFiles.length}/${activeProfile.requiredCount} REQUIRED` : `${activeFiles.length}/5 SELECTED`}</span>
            </div>

            <div className="doc-type-grid" role="radiogroup" aria-label="Document type">
              {DOCUMENT_PROFILES.map(profile => <button
                type="button"
                key={profile.id}
                role="radio"
                aria-checked={selectedDocType === profile.id}
                className={`doc-type-card ${selectedDocType === profile.id ? "active" : ""}`}
                onClick={() => handleDocTypeChange(profile.id)}
              >
                <strong>{profile.label}</strong>
                <span>{profile.badge}</span>
              </button>)}
            </div>
            <p className="muted doc-type-hint">{activeProfile.hint}</p>

            <form onSubmit={runScreening}>
              {isSlotMode ? <div className={`slot-upload-grid cols-${activeProfile.slots.length}`}>
                {activeProfile.slots.map((slot, sIdx) => {
                  const file = slotFiles[slot.key];
                  return <div className={`slot-card ${file ? "filled" : ""}`} key={slot.key}>
                    <div className="slot-card-head">
                      <div>
                        <span className="eyebrow">PHOTO {sIdx + 1}</span>
                        <strong>{slot.label}</strong>
                      </div>
                      {file ? <button type="button" className="preview-file-remove" aria-label={`Remove ${slot.label}`} onClick={() => removeSlotFile(slot.key)}>×</button> : <span className="slot-req">REQUIRED</span>}
                    </div>
                    {file ? <div className="slot-preview-box" onClick={() => {
                      const idx = activeFiles.findIndex(f => f === file);
                      if (idx >= 0) setPreviewIndex(idx);
                    }}>
                      <FileThumb file={file} />
                      <div className="slot-file-meta">
                        <strong>{file.name}</strong>
                        <small>{(file.size / 1024).toFixed(1)} KB · Click to preview</small>
                      </div>
                    </div> : <label className="slot-drop-label">
                      <input type="file" accept={allowed} onChange={event => { setSlotFile(slot.key, event.target.files?.[0]); event.target.value = ""; }} />
                      <span className="upload-icon small">↑</span>
                      <strong>Upload {slot.label}</strong>
                      <small>{slot.desc}</small>
                    </label>}
                  </div>;
                })}
              </div> : null}

              {previewFile ? <div className={`document-preview-stage ${busy ? `phase-${analysisProgress.currentStage}` : report ? "phase-complete" : ""}`}>
                <div className="document-preview-toolbar"><div className="preview-file-heading"><span className={`preview-live-dot ${busy ? "pulsing" : ""}`}/><span><strong>{previewFile.name}</strong><small>{previewStatus} · {(previewFile.size / 1024).toFixed(1)} KB</small></span></div><div className="preview-toolbar-actions">{croppedPreview && <div className="preview-mode-toggle" role="group" aria-label="Preview version"><button type="button" className={previewMode === "original" ? "active" : ""} onClick={() => setPreviewMode("original")}>Original</button><button type="button" className={previewMode === "cropped" ? "active" : ""} onClick={() => setPreviewMode("cropped")}>Crop</button><button type="button" className={previewMode === "split" ? "active" : ""} onClick={() => setPreviewMode("split")}>Split</button></div>}{!isSlotMode && <><label className="preview-add-button">＋ Add photo<input type="file" accept={allowed} multiple onChange={event => { addOtherFiles(event.target.files); event.target.value = ""; }}/></label><button className="preview-remove-current" type="button" onClick={() => { setOtherFiles(current => current.filter((_, i) => i !== previewIndex)); setPreviewIndex(0); }} aria-label={`Remove ${previewFile.name}`}>×</button></>}</div></div>
                <div className="document-preview-window"><DocumentPreview file={previewFile} croppedPreview={croppedPreview} mode={previewMode}/><div className="document-preview-overlay" aria-hidden="true"><div className="document-detection-frame"><i/><i/><i/><i/></div><div className="document-scan-line"/><span className="document-phase-label">{previewStatus}</span></div>{previewMode === "cropped" && croppedPreview && <span className="crop-success-badge">CROPPED · OCR SOURCE</span>}</div>
                {activeFiles.length > 1 && <div className="preview-file-strip">{activeFiles.map((file, index) => <div className={`preview-file-chip ${index === previewIndex ? "active" : ""}`} key={`${file.name}-${index}`}><button className="preview-file-select" type="button" onClick={() => setPreviewIndex(index)}><FileThumb file={file}/><span>{activeSlotLabels[index] ? `${activeSlotLabels[index]}: ${file.name}` : file.name}</span></button></div>)}</div>}
              </div> : (!isSlotMode && <label className={`dropzone ${dragging ? "dragging" : ""}`} onDragOver={event => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={event => { event.preventDefault(); setDragging(false); addOtherFiles(event.dataTransfer.files); }}>
                <input type="file" accept={allowed} multiple onChange={event => { addOtherFiles(event.target.files); event.target.value = ""; }}/>
                <span className="upload-icon">↑</span><strong>Drop documents here or <u>browse files</u></strong><small>PNG, JPG or PDF · Up to 5 photos</small>
              </label>)}

              <div className="reference-picker">
                <span><strong>Live selfie (optional)</strong><small>Compare live selfie against the portrait photo on the uploaded card</small></span>
                <div className="reference-picker-controls">
                  {referenceFace && <div className="reference-preview-chip">
                    <FileThumb file={referenceFace}/>
                    <small className="reference-name">{referenceFace.name}</small>
                    <button type="button" className="preview-file-remove" aria-label="Remove selfie" onClick={() => setReferenceFace(null)}>×</button>
                  </div>}
                  <label className="preview-add-button">
                    {referenceFace ? "Change selfie" : "＋ Upload selfie"}
                    <input type="file" accept=".png,.jpg,.jpeg" onChange={event => { setReferenceFace(event.target.files?.[0] || null); event.target.value = ""; }}/>
                  </label>
                </div>
              </div>

              <div className="submit-row">
                <button type="submit" className="primary-button submit" disabled={!activeFiles.length || missingRequiredCount > 0 || busy || apiStatus !== "Connected"}>
                  {busy
                    ? <><span className="spinner"/> Screening {selectedDocType}…</>
                    : missingRequiredCount > 0 && activeFiles.length > 0
                      ? <>Upload remaining {missingRequiredCount} photo to continue</>
                      : <>Run {selectedDocType} screening <span>→</span></>}
                </button>
                {(activeFiles.length > 0 || referenceFace || report) && !busy && <button type="button" className="secondary-button clear-btn" onClick={resetScreening}>Reset</button>}
              </div>
            </form>
            {error && <div className="notice error">{error}</div>}
          </section>

          <aside className="panel screening-sidecard analysis-checks" aria-live="polite">
            <div className="analysis-check-header"><div><span className="eyebrow">LIVE PIPELINE</span><h3>{busy ? "Analyzing document" : report ? "Analysis complete" : "Screening checks"}</h3></div><span className={`analysis-state ${busy ? "running" : report ? "complete" : "ready"}`}>{busy ? "LIVE" : report ? "DONE" : "READY"}</span></div>
            <div className="progress-track" aria-hidden="true"><div className="progress-fill" style={{ width: `${busy || report ? progressPercent : 0}%` }}/></div>
            <p className="analysis-current">{analysisProgress.currentFile ? <><strong>{analysisProgress.currentFile}</strong><br/></> : null}{analysisProgress.detail || "Select your document type and upload photos to begin."}</p>
            <div className="checklist">{liveChecks.map(([key, label]) => { const state = analysisProgress.checks[key] || "pending"; return <div className={`checklist-row ${state}`} key={key}><span className="check-icon">{state === "complete" ? "✓" : state === "warning" ? "!" : state === "skipped" ? "–" : state === "running" ? <i/> : ""}</span><span className="check-label">{label}</span><small>{state === "complete" ? "DONE" : state === "running" ? "RUNNING" : state === "warning" ? "ALERT" : state === "skipped" ? "SKIPPED" : "WAIT"}</small></div>; })}</div>
            {analysisProgress.currentFile && analysisProgress.liveFields[analysisProgress.currentFile] && <div className="live-fields"><span className="eyebrow">FIELDS EXTRACTED · LIVE</span>{Object.entries(analysisProgress.liveFields[analysisProgress.currentFile]).map(([field, value]) => <div className="live-field-row" key={field}><span>{field.replaceAll("_", " ")}</span><strong>{value}</strong></div>)}</div>}
          </aside>
        </div>

        <section className="reports-section screening-reports" id="screening-report-anchor">
          <div className="section-title"><div><span className="eyebrow">SCREENING RESULT</span><h2>Interactive report</h2></div><span className="step-tag">PRIVATE SESSION</span></div>
          {report
            ? <InteractiveReport report={report} onDownloadPdf={downloadReportPdf} onDownloadJson={downloadReportJson} pdfBusy={pdfBusy} />
            : <div className="report-empty"><span className="empty-report-icon">▤</span><strong>Your interactive screening report will appear here</strong><p>Past screening records are kept private in the database and are accessible only from the Admin portal.</p></div>}
        </section>
      </> : <>
        {/* Admin Portal */}
        {!adminToken ? <section className="admin-login-wrap">
          <article className="panel admin-login-card">
            <span className="eyebrow cyan">RESTRICTED ACCESS</span>
            <h2>Admin Portal Sign In</h2>
            <p className="muted">Sign in to inspect saved screening history, download reports, and browse categorized Fraud, Suspicious, and Real ID records.</p>
            <form className="admin-login-form" onSubmit={handleAdminLogin}>
              <label>
                <span>Username</span>
                <input
                  type="text"
                  autoComplete="username"
                  required
                  value={adminForm.username}
                  onChange={e => setAdminForm(f => ({ ...f, username: e.target.value }))}
                  placeholder="Enter admin username"
                />
              </label>
              <label>
                <span>Password</span>
                <input
                  type="password"
                  autoComplete="current-password"
                  required
                  value={adminForm.password}
                  onChange={e => setAdminForm(f => ({ ...f, password: e.target.value }))}
                  placeholder="Enter admin password"
                />
              </label>
              <button type="submit" className="primary-button submit" disabled={adminBusy}>
                {adminBusy ? "Signing in…" : "Sign in to Admin Portal →"}
              </button>
            </form>
            {adminError && <div className="notice error">{adminError}</div>}
          </article>
        </section> : <section className="admin-dashboard">
          <div className="admin-topbar">
            <div>
              <span className="eyebrow cyan">ADMIN INTELLIGENCE · SIGNED IN AS {adminUser.toUpperCase()}</span>
              <h2>Categorized Screening Records</h2>
            </div>
            <div className="admin-topbar-actions">
              <button type="button" className="secondary-button" disabled={adminBusy} onClick={() => loadAdminDashboard()}>
                {adminBusy ? "Refreshing…" : "Refresh"}
              </button>
              <button type="button" className="secondary-button" onClick={handleAdminLogout}>Sign Out</button>
            </div>
          </div>

          {adminError && <div className="notice error">{adminError}</div>}

          {adminSelectedReport ? <div className="admin-report-inspector">
            <div className="admin-inspector-bar">
              <button type="button" className="secondary-button" onClick={() => setAdminSelectedReport(null)}>← Back to Admin List</button>
              <span className="eyebrow">INSPECTING REPORT #{adminSelectedReport.screening_id.slice(0, 8).toUpperCase()}</span>
            </div>
            <InteractiveReport report={adminSelectedReport} onDownloadPdf={downloadReportPdf} onDownloadJson={downloadReportJson} pdfBusy={pdfBusy} />
          </div> : <>
            <div className="admin-kpi-grid">
              <button type="button" className={`admin-kpi-card ${adminCategory === "all" ? "active" : ""}`} onClick={() => setAdminCategory("all")}>
                <small>All Saved Reports</small>
                <strong>{adminDashboard?.counts?.total ?? 0}</strong>
                <span>Total stored in SQLite</span>
              </button>
              <button type="button" className={`admin-kpi-card fraud ${adminCategory === "fraud" ? "active" : ""}`} onClick={() => setAdminCategory("fraud")}>
                <small>Fraud IDs (Fake)</small>
                <strong>{adminDashboard?.counts?.fraud ?? 0}</strong>
                <span>High-risk / fake verdicts</span>
              </button>
              <button type="button" className={`admin-kpi-card suspicious ${adminCategory === "suspicious" ? "active" : ""}`} onClick={() => setAdminCategory("suspicious")}>
                <small>Suspicious IDs</small>
                <strong>{adminDashboard?.counts?.suspicious ?? 0}</strong>
                <span>Review recommended</span>
              </button>
              <button type="button" className={`admin-kpi-card real ${adminCategory === "real" ? "active" : ""}`} onClick={() => setAdminCategory("real")}>
                <small>Real IDs (Genuine)</small>
                <strong>{adminDashboard?.counts?.real ?? 0}</strong>
                <span>Passed all checks</span>
              </button>
            </div>

            <div className="admin-controls-bar">
              <div className="report-tabs admin-cat-tabs" role="tablist" aria-label="Filter screening category">
                <button type="button" className={adminCategory === "all" ? "active" : ""} onClick={() => setAdminCategory("all")}>All ({adminDashboard?.counts?.total ?? 0})</button>
                <button type="button" className={adminCategory === "fraud" ? "active" : ""} onClick={() => setAdminCategory("fraud")}>Fraud IDs ({adminDashboard?.counts?.fraud ?? 0})</button>
                <button type="button" className={adminCategory === "suspicious" ? "active" : ""} onClick={() => setAdminCategory("suspicious")}>Suspicious IDs ({adminDashboard?.counts?.suspicious ?? 0})</button>
                <button type="button" className={adminCategory === "real" ? "active" : ""} onClick={() => setAdminCategory("real")}>Real IDs ({adminDashboard?.counts?.real ?? 0})</button>
                {(adminDashboard?.counts?.insufficient || 0) > 0 && <button type="button" className={adminCategory === "insufficient" ? "active" : ""} onClick={() => setAdminCategory("insufficient")}>Insufficient ({adminDashboard.counts.insufficient})</button>}
              </div>
              <input
                type="search"
                className="admin-search-input"
                placeholder="Search by name, ID number, document type, or report ID…"
                value={adminSearch}
                onChange={e => setAdminSearch(e.target.value)}
              />
            </div>

            <div className="admin-records-list">
              {visibleAdminItems.length ? visibleAdminItems.map(item => {
                const vKey = getVerdictKey(item.verdict);
                return <article className={`panel admin-record-card border-${vKey}`} key={item.screening_id}>
                  <div className="admin-record-main">
                    {item.face_preview ? <img className="admin-face-thumb" src={item.face_preview} alt="Extracted holder face" /> : <div className="admin-face-placeholder">ID</div>}
                    <div className="admin-record-info">
                      <div className="admin-record-badges">
                        <span className={`verdict-pill ${vKey}`}>{item.verdict}</span>
                        <span className="eyebrow">#{item.screening_id.slice(0, 8).toUpperCase()}</span>
                        <span className="doc-declared-tag">{item.selected_document_type}</span>
                        {item.qr_detected && <span className="slot-pill">QR DECODED</span>}
                      </div>
                      <h4>{item.holder_names.length ? item.holder_names.join(" / ") : (item.filenames.join(", ") || "Unnamed Document")}</h4>
                      <div className="admin-meta-row">
                        {item.document_numbers.length > 0 && <span>ID No: <b>{item.document_numbers.join(", ")}</b></span>}
                        {item.dates_of_birth.length > 0 && <span>DOB: <b>{item.dates_of_birth.join(", ")}</b></span>}
                        <span>Files: <b>{item.document_count}</b></span>
                        <span>Screened: <b>{formatDate(item.created_at)}</b></span>
                      </div>
                      <p className="admin-record-reason">{item.risk_reasons?.[0] || item.summary}</p>
                    </div>
                  </div>
                  <div className="admin-record-right">
                    <div className={`admin-score-pill ${vKey}`}>
                      <strong>{item.risk_score}</strong>
                      <small>/100</small>
                    </div>
                    <div className="admin-record-actions">
                      <button type="button" className="secondary-button" onClick={() => openAdminReport(item.screening_id)}>View Report</button>
                      <button type="button" className="secondary-button" onClick={() => downloadReportPdf(item.screening_id, item.report_token)}>PDF</button>
                      <button type="button" className="danger-button" onClick={() => deleteAdminScreening(item.screening_id)}>Delete</button>
                    </div>
                  </div>
                </article>;
              }) : <div className="empty-tab-box">No screening records match this category or search query.</div>}
            </div>
          </>}
        </section>}
      </>}
    </main>
    <footer className="workspace-footer">TraceX <span>·</span> AI-Based Fake Identity &amp; Document Screening System <span>·</span> Academic research prototype</footer>
  </div>;
}
