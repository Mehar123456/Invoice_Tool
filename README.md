# InvoiceGuard — AI-Powered Invoice Intelligence & Verification

InvoiceGuard is a local-first **Streamlit + Google Gemini + LangChain + ChromaDB** application for accounts payable teams. It ingests PDF invoices, purchase orders, GRNs, procurement policies, and supplier agreements; extracts and cleans page-level text (with selective Tesseract OCR fallback); indexes chunked embeddings in ChromaDB; enables grounded RAG chat with page citations; extracts structured invoice JSON via Gemini; and performs deterministic Python `Decimal` arithmetic checks, purchase-order matching, and duplicate detection.

> **Decision-support boundary:** InvoiceGuard never automatically approves invoices, initiates payments, or claims to establish fraud. A human reviewer makes all final decisions.

---

## Architecture Overview

1. **Streamlit UI (`app.py`)**: Seven-page interactive interface (Dashboard, Upload Documents, Document Library, Chat with Documents, Invoice Extraction, Invoice Verification, Evaluation).
2. **Document Ingestion Pipeline (`document_processing/` + `services/document_service.py`)**:
   - Validates PDF files (extension, size, `%PDF-` signature, page limit) and prevents accidental duplicate ingestion via SHA-256 hashing.
   - Extracts digital text page-by-page using **PyMuPDF**, falling back to **Tesseract OCR + Pillow** only on scanned/low-text pages.
   - Cleans extraction noise while preserving currency symbols, invoice/PO numbers, dates, tax IDs, and line items (retaining raw original text alongside cleaned text).
   - Splits text using LangChain's `RecursiveCharacterTextSplitter` while tracking exact page boundaries (`page_number` and `page_numbers`).
   - Attaches standardized chunk metadata and stores normalized `BAAI/bge-small-en-v1.5` embeddings persistently in **ChromaDB** (`storage/chroma_db/`).
3. **Structured Invoice Extraction (`ai/gemini_client.py`, `ai/llm_extractor.py`)**:
   - Uses a single reusable `GeminiClient` configured via `.env` (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`) with Pydantic v2 schema validation.
   - Persists extracted JSON under `storage/extracted/` and syncs discovered `vendor_name`, `invoice_number`, and `po_number` back to ChromaDB chunk metadata.
4. **RAG Document Chat (`rag/`)**:
   - Combines exact identifier lookup (metadata + exact-text matching for invoice/PO numbers) with ChromaDB semantic similarity and metadata filtering.
   - Enforces grounded answers with `file_name, Page X` citations and honest `"I could not find sufficient supporting information in the uploaded documents."` responses when context is missing.
5. **Deterministic Verification & Explainable Reports (`services/verification_service.py`, `duplicate_service.py`, `report_service.py`)**:
   - Uses Python `Decimal` (never floating-point math) to check line items, subtotals, taxes, discounts, grand totals, and negative values.
   - Compares invoices against purchase orders (vendor, currency, PO number, quantities, unit prices, missing/extra items).
   - Flags exact SHA-256 and business-level duplicate matches for human review.
   - Exports explainable `PASS` / `WARNING` / `FAIL` verification reports as JSON (`storage/reports/`) and downloadable PDF.

---

## Folder Structure

```text
Invoice_tool/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── config/
│   ├── __init__.py
│   └── settings.py
├── core/
│   ├── __init__.py
│   ├── exceptions.py
│   └── logging_config.py
├── document_processing/
│   ├── __init__.py
│   ├── pdf_extractor.py
│   ├── ocr_processor.py
│   ├── text_cleaner.py
│   ├── text_splitter.py
│   ├── metadata_generator.py
│   └── document_processor.py
├── ai/
│   ├── __init__.py
│   ├── gemini_client.py
│   ├── embeddings.py
│   ├── prompts.py
│   └── llm_extractor.py
├── vectorstore/
│   ├── __init__.py
│   └── chroma_store.py
├── rag/
│   ├── __init__.py
│   ├── retriever.py
│   ├── rag_chain.py
│   └── citation_formatter.py
├── schemas/
│   ├── __init__.py
│   ├── document.py
│   ├── invoice.py
│   └── verification.py
├── services/
│   ├── __init__.py
│   ├── document_service.py
│   ├── invoice_service.py
│   ├── verification_service.py
│   ├── duplicate_service.py
│   └── report_service.py
├── storage/
│   ├── uploads/
│   ├── extracted/
│   ├── reports/
│   └── chroma_db/
├── tests/
│   ├── conftest.py
│   ├── test_pdf_extraction.py
│   ├── test_text_splitting.py
│   ├── test_metadata.py
│   ├── test_rag.py
│   ├── test_invoice_extraction.py
│   ├── test_verification.py
│   └── test_duplicates.py
└── docs/
    ├── architecture.md
    └── evaluation.md
```

---

## Prerequisites & Installation

1. **Python 3.11+**
2. **Tesseract OCR** (optional for digital PDFs; required for scanned PDFs):
   - Windows: install from UB-Mannheim (`winget install UB-Mannheim.TesseractOCR`) and set `TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe` in `.env` if not on `PATH`.
   - Linux/macOS: `sudo apt install tesseract-ocr` / `brew install tesseract`.

### Setup

```powershell
cd C:\Users\User\Desktop\Invoice_tool
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
```

Never commit `.env` or expose your API key in frontend code or logs.

---

## How to Run

```powershell
cd C:\Users\User\Desktop\Invoice_tool
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Usage Workflow

1. **Upload Documents**: Upload one or more PDFs (invoices, POs, policies, agreements). Watch live progress across `Uploaded -> Extracting -> Cleaning -> Chunking -> Embedding -> Indexed`.
2. **Document Library**: Inspect raw vs cleaned page-level text, inspect chunk metadata, reprocess failed files, rebuild ChromaDB, or delete documents cleanly.
3. **Chat with Documents**: Ask questions across all documents or filter to a specific document/type. Inspect source citations and retrieved chunks.
4. **Invoice Extraction**: Run Gemini extraction to produce validated structured JSON (`storage/extracted/{doc_id}_invoice.json`) with missing-field flags and page evidence.
5. **Invoice Verification**: Select an invoice and optional purchase order, run deterministic Decimal arithmetic, PO matching, and duplicate checks, and download the JSON or PDF verification report.

---

## Running Tests

Core unit and integration tests mock Gemini API calls and use isolated temporary directories:

```powershell
cd C:\Users\User\Desktop\Invoice_tool
.\.venv\Scripts\python.exe -m pytest -v -rs
```

To optionally run live Gemini integration checks when a valid `GEMINI_API_KEY` is configured in `.env`, see `docs/evaluation.md`.

---

## Known Limitations

- **Tesseract OCR dependency:** Scanned PDFs require the external `tesseract` binary installed on the host machine; if missing, scanned pages fail cleanly with an actionable error message while digital PDFs continue working normally.
- **First-time embedding download:** `BAAI/bge-small-en-v1.5` downloads from Hugging Face on first embedding use unless already cached locally.
- **No external ERP/payment connection:** Duplicate detection checks only documents uploaded into this InvoiceGuard workspace; it cannot verify whether an invoice was paid in an external ERP system.
- **Single-user local persistence:** Uses local filesystem JSON registries and local ChromaDB persistence; not hardened for concurrent multi-user writes without an external database.
"# Invoice_Tool" 
