# TraceX analysis pipeline

Implemented in `backend/app/analysis.py`:

- Image loading and PDF page rendering (first three pages)
- RapidOCR text recognition and basic passport, driver-license, and identity-card keyword detection
- Extraction of names, dates of birth, addresses, expiry dates, and labeled document numbers
- Basic date and document-number format checks
- A coarse JPEG recompression indicator and common AI-generator metadata marker scan
- Cross-document name and date-of-birth comparison
- Optional experimental face detection and HOG similarity against a reference image
- An explainable heuristic review-priority score and local report storage

These techniques are classroom prototype heuristics. They are not calibrated fraud detection, validated document forensics, or a validated biometric model. See the project README for data handling and operating limitations.