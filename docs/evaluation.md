# InvoiceGuard Evaluation Methodology & Test Results

## 1. Evaluation Principles
- **No fabricated metrics:** InvoiceGuard never displays hardcoded or invented evaluation scores.
- **Deterministic vs. AI boundary:** Financial arithmetic (`Decimal`), purchase-order line comparisons, and duplicate matching are evaluated with deterministic assertions. Gemini structured extraction and RAG Q&A are evaluated with mocked responses in offline unit tests and optionally against a live `GEMINI_API_KEY` in integration checks.

## 2. Test Coverage Areas
1. **PDF Extraction & OCR (`tests/test_pdf_extraction.py`)**:
   - Digital multi-page PDF text extraction with page-number preservation.
   - Text cleaning preserving currency symbols (`₹`, `$`), invoice/PO IDs, and line-item values.
   - Empty, invalid-header, wrong-extension, and corrupted PDF rejection.
   - Duplicate ingestion prevention (SHA-256), safe reprocessing without vector duplication, and clean deletion.
   - Graceful failure reporting when scanned PDFs require Tesseract OCR and the binary is absent (live OCR tests skip explicitly if Tesseract is not installed).
2. **Chunking & Metadata (`tests/test_text_splitting.py`, `tests/test_metadata.py`)**:
   - LangChain `RecursiveCharacterTextSplitter` chunk size/overlap behavior.
   - Page-number and multi-page span tracking (`page_number`, `page_numbers`).
   - Standardized metadata generation, unique chunk IDs (`DOC-XXX-CHUNK-NNN`), and ChromaDB metadata sanitization.
3. **ChromaDB & Hybrid RAG (`tests/test_rag.py`)**:
   - Persistent insertion, duplicate chunk prevention, metadata filtering (`document_id`, `document_type`).
   - Hybrid retrieval combining exact identifier matching (`INV-...`, `PO-...`) and vector similarity.
   - Source citation generation (`file_name, Page X`) and honest insufficient-context fallback.
4. **Structured Extraction (`tests/test_invoice_extraction.py`)**:
   - Pydantic v2 schema validation, `null` preservation for missing fields, JSON caching under `storage/extracted/`, and missing API key / malformed numeric handling.
5. **Verification & Duplicates (`tests/test_verification.py`, `tests/test_duplicates.py`)**:
   - `Decimal` arithmetic checks (line multiplication, subtotal sum, grand total, negative values, rounding tolerance).
   - Purchase order matching (exact match, quantity/price mismatches, extra/missing items, missing PO handling).
   - Two-level duplicate detection (exact SHA-256 and normalized vendor/invoice-number business metadata).
   - Explainable `PASS` / `WARNING` / `FAIL` report generation and JSON/PDF export.

## 3. Observed Test Run Results
*Pending final test run after dependency installation completes.*
