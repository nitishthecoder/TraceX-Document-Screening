# TraceX acceptance checklist

Run the backend and frontend as described in README.md. The list below is a manual acceptance plan; items are unchecked until a human runs them in the target environment.

- [ ] `GET /api/health` returns `healthy` and reports installed analysis capabilities.
- [ ] Dashboard shows API Connected while the backend is available and disables screening while offline.
- [ ] Upload one valid PNG, JPG, JPEG, and PDF under 10 MB; each creates a screening report.
- [ ] Upload multiple documents and confirm OCR fields and name/date-of-birth comparisons appear in the report.
- [ ] Upload an optional reference face image and confirm the report shows comparison status or an explicit reason it could not run.
- [ ] Confirm unsupported extensions, empty files, files over 10 MB, and more than five documents are rejected.
- [ ] Confirm extracted dates and document numbers display field-format checks; expired and invalid dates show review findings.
- [ ] Confirm a report survives API restart and can be opened from the dashboard history.
- [ ] Confirm report text explains the heuristic score and prototype limitations.