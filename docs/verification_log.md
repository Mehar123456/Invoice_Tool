# Verification Log — 6 Test Invoices (Including Messy & Scanned Cases)

All 6 test cases below were executed directly against the InvoiceGuard ingestion, OCR, extraction, and deterministic verification pipeline (`DocumentService`, `extract_document_pages`, `generate_verification_report`), alongside the 20-test automated `pytest` suite.

| # | Test Invoice | Input Type / Condition | Expected Behaviour | Observed Result | What Went Wrong / Limitations | How I Checked It |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `council_clean_inv.pdf` + `council_po_01.pdf` | Clean digital PDF invoice (`INV-1001`, 10 × 25.00 + 25.00 tax = 275.00 GBP) with matching PO | All math, PO vendor/currency/qty/price, and duplicate checks pass | **`PASS`** — *"Checks passed based on available evidence. Proceed to human approval and ERP payment verification."* | None. | Verified via `generate_verification_report()` and automated `test_verification.py`. |
| **2** | `messy_math_error.pdf` | Digital PDF where `subtotal (400.00) + tax (40.00) = 440.00`, but invoice states `Grand Total: 490.00` | Arithmetic check must catch the 50.00 discrepancy and block approval | **`FAIL`** — *"Expected 440.00 (subtotal 400.00 + tax 40.00 - discount 0), but grand total is 490.00."* | None on math detection. | Verified exact `Decimal` explanation in `arithmetic_checks`. |
| **3** | `council_clean_inv_resubmitted.pdf` | Duplicate upload of `INV-1001` (`Metro Paper Ltd`, `275.00 GBP`) | Duplicate guard blocks accidental re-upload by default; when allowed for testing, duplicate check flags it | Blocked by default (`DuplicateDocumentError` / HTTP 409). When allowed, flagged **`WARNING`** — *"Found 1 possible business-level duplicate match(es) requiring human review."* | Exact SHA-256 match returns `FAIL` if file bytes are identical; business-metadata match returns `WARNING`. Cannot check external ERP payment history. | Verified both default upload rejection (`test_pdf_extraction.py`) and report duplicate check (`test_duplicates.py`). |
| **4** | `incomplete_scan_sim.txt` | Messy/incomplete text invoice missing invoice number, date, currency, line items, and PO | Missing fields must stay `null` (never guessed) and flag human review | **`WARNING`** — `missing_fields`: `['invoice_number', 'invoice_date', 'currency', 'line_items']`, PO comparison skipped with warning | Arithmetic line-item multiplication cannot run when line items are absent (properly marked `WARNING`, not `PASS`). | Verified `_compute_deterministic_missing_fields()` and `VerificationReport`. |
| **5** | `rvl_invoice_01.jpg` (from `data/sample_invoices/rvl_cdip/`) | Real messy scanned 1990s accounts payable voucher image (low-contrast scan, stamps, faint text) | Image ingested via Tesseract OCR (`ocr_used=True`) and indexed | **`Indexed`** (`ocr_used=True`, 495 chars extracted). Snippet: `"ACCOUNTS PAYABLE VOUCHER RURT Foon $7 - We 17008 5 AMOUNT OF CHECK November 20, 1994..."` | **OCR errors on noisy scan:** Tesseract misread parts of the stamp/handwritten header (`"RURT Foon $7 - We 17008"`). Gemini extraction on noisy OCR text requires human review of flagged fields. | Executed `DocumentService.ingest_document_bytes()` with live Tesseract OCR and inspected extracted text. |
| **6** | `rvl_invoice_02.jpg` (from `data/sample_invoices/rvl_cdip/`) | Real scanned German-language research invoice image (`INBIFO Institut für biologische Forschung GmbH`) | Image ingested via Tesseract OCR and indexed | **`Indexed`** (`ocr_used=True`, 911 chars extracted). Snippet: `"INBIFO Institut fiir biologische Forschung GmbH ... Kau fmannische Abteilunc"` | **OCR character errors:** English Tesseract model misread umlauts/characters (`"fiir"` instead of `"für"`, `"Abteilunc"` instead of `"Abteilung"`), and non-English labels can reduce field-extraction confidence. | Executed `DocumentService.ingest_document_bytes()` with live Tesseract OCR and inspected output. |

---

## Automated Test Suite Summary
- **Command:** `.venv/bin/pytest -v -rs`
- **Result:** **20 passed** across:
  - FastAPI REST API + HTML/CSS/JS frontend + Whisper voice endpoint (`tests/test_api.py`)
  - PDF & multi-format ingestion + OCR fallback (`tests/test_pdf_extraction.py`, `tests/test_multi_format_ingestion.py`)
  - Text splitting & metadata sanitization (`tests/test_text_splitting.py`, `tests/test_metadata.py`)
  - Hybrid RAG retrieval, citations & in-memory checkpointer (`tests/test_rag.py`)
  - Structured Gemini extraction & missing-field validation (`tests/test_invoice_extraction.py`)
  - Deterministic `Decimal` arithmetic, PO matching, duplicate detection & PDF report generation (`tests/test_verification.py`, `tests/test_duplicates.py`)
