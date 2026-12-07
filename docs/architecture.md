# InvoiceGuard Architecture

## 1. Design Principles
- **Simple local-first modular Python:** Streamlit drives the 7-page UI (`app.py`) directly on top of cohesive Python services (`services/`, `document_processing/`, `ai/`, `rag/`, `vectorstore/`).
- **Deterministic financial truth:** Gemini performs unstructured-to-structured extraction and grounded RAG synthesis, while Python `Decimal` and normalized database/registry comparisons perform all arithmetic, PO matching, and duplicate checks.
- **Prompt-injection & secret safety:** System prompts treat all PDF text as untrusted data; `core/logging_config.py` redacts API keys from logs; `.env` is excluded from Git.

## 2. Document Ingestion Pipeline

```text
PDF Upload (Streamlit)
  └─> sanitize_pdf_filename + validate_pdf_bytes (%PDF-, size limit)
  └─> SHA-256 hash + duplicate upload guard
  └─> Save original PDF under storage/uploads/
  └─> [Extracting] PyMuPDF per-page text extraction; Tesseract OCR fallback on low-text pages
  └─> [Cleaning] Normalize noise while preserving currency symbols, IDs, amounts, and line items
  └─> Classify document type (Gemini or deterministic fallback heuristic)
  └─> [Chunking] LangChain RecursiveCharacterTextSplitter preserving exact page_number / page_numbers
  └─> Generate standardized metadata + unique chunk IDs (DOC-XXX-CHUNK-NNN)
  └─> [Embedding] BAAI/bge-small-en-v1.5 normalized embeddings
  └─> [Indexed] Upsert into persistent ChromaDB (storage/chroma_db/) + save content JSON (storage/extracted/)
```

On any error during ingestion, partial chunks are deleted from ChromaDB and the document is recorded as `Failed` with an actionable `error_message`.

## 3. Hybrid RAG Pipeline

```text
User Question + Optional Filters (document_id, document_type)
  ├─> Extract invoice/PO identifiers -> ChromaDB metadata + exact substring lookup
  └─> Embed query (BAAI/bge-small-en-v1.5) -> ChromaDB cosine similarity query (top_k)
  └─> Merge & deduplicate retrieved chunks preserving page numbers & file names
  └─> Empty chunks? -> Return "I could not find sufficient supporting information in the uploaded documents."
  └─> Build cited context blocks -> Gemini (gemini-3.5-flash-lite) -> Grounded answer + citations
```

## 4. Extraction & Verification Pipeline

1. **Extraction (`ai/llm_extractor.py`, `services/invoice_service.py`)**:
   - Sends page-annotated cleaned text to `GeminiClient.extract_invoice_data()` with `response_schema=GeminiInvoiceExtractionPayload`.
   - Validates fields and coerces numeric strings into `Decimal` via Pydantic v2.
   - Missing fields stay `null` and are listed in `missing_fields`.
   - Saves JSON to `storage/extracted/{document_id}_invoice.json` and enriches ChromaDB chunk metadata (`vendor_name`, `invoice_number`, `po_number`).
2. **Verification (`services/verification_service.py`, `duplicate_service.py`, `report_service.py`)**:
   - **Arithmetic:** Checks non-negative values, `quantity * unit_price == line_total`, `sum(line_totals) == subtotal`, `sum(line_taxes) == tax_amount`, `subtotal + tax - discount == grand_total` within configurable `ROUNDING_TOLERANCE`.
   - **PO Matching:** Compares PO number, normalized vendor, currency, total difference, and line items (by `item_code` then description) to detect quantity/price mismatches, missing PO items, or extra invoice lines.
   - **Duplicates:** Checks exact SHA-256 hash (`FAIL`) and normalized vendor + invoice number / date+currency+total (`WARNING`).
   - **Reporting:** Produces `VerificationReport` (`PASS` / `WARNING` / `FAIL`) saved as JSON under `storage/reports/` and downloadable as JSON or PDF (`fpdf2`).
