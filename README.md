# The Invoice That Almost Got Paid (InvoiceGuard): Thirunagari Sri Mehar

## The problem, in my words
A city council's accounts team receives hundreds of supplier invoices every week as digital PDFs and scanned documents. Clerks currently retype invoice details into the payment system manually, which is slow and error-prone—and even led to an invoice being paid twice.

They need a reliable, easy-to-use web tool where an accounts clerk can upload an invoice (and optionally a matching purchase order), immediately see the extracted fields (`vendor`, `invoice number`, `dates`, `line items`, `totals`), and know clearly **what is safe to approve (`PASS`)** versus **what needs a human look (`WARNING` / `FAIL`)**—without ever letting AI silently guess numbers or auto-approve payments.

---

## Questions I asked (and the answers), and questions I'd still ask
*(Full details in [docs/questions_and_assumptions.md](docs/questions_and_assumptions.md).)*

Questions I would ask the council before production rollout:
1. **Duplicate payment scope:** Should duplicate detection check only newly uploaded batches, or must it query your existing ERP/payment ledger for invoices already paid in prior months? How should credit notes or partial invoices be handled?
2. **PO & approval thresholds:** Are all supplier invoices required to have a Purchase Order, or are low-value invoices exempt? What penny rounding tolerance (e.g., `0.02`) is acceptable?
3. **Scan quality & volume:** What percentage of weekly invoices are low-DPI/skewed scans or multi-invoice PDFs?
4. **Data privacy & retention:** Can invoice text be sent to a cloud LLM (Google Gemini), or does council policy require an on-premises model?
5. **Clerk workflow:** When an invoice is flagged `WARNING` or `FAIL`, what downstream action/export format does your payment team need?

---

## Assumptions I made
- **Decision-support only (human-in-the-loop):** InvoiceGuard never automatically approves invoices or initiates payments; a human clerk makes every final decision.
- **Deterministic math over AI math:** Gemini extracts unstructured text into Pydantic-validated JSON, while Python `Decimal` performs all line-item, subtotal, tax, grand-total, and PO matching checks (with a configurable `ROUNDING_TOLERANCE=0.02`).
- **Never guess missing data:** Unreadable or absent fields remain `null` and are surfaced in `missing_fields` for human review.
- **Two-level duplicate detection:** Checks both exact file duplicates (`SHA-256` → `FAIL`) and business-level matches (normalized vendor + invoice number, or vendor + date + currency + total → `WARNING`) across all documents in the workspace.
- **Local-first persistence:** Uses local filesystem storage (`storage/`) and local ChromaDB (`storage/chroma_db/`) rather than an external ERP or multi-user database.

---

## What I built and how to run it
**InvoiceGuard** is a **FastAPI + HTML5/CSS3/Vanilla JS** web application backed by **Google Gemini**, **PyMuPDF + Tesseract OCR**, **LangChain (`RecursiveCharacterTextSplitter`)**, **SentenceTransformers (`BAAI/bge-small-en-v1.5`)**, **ChromaDB**, **LangGraph (`MemorySaver`)**, and **Whisper (`faster-whisper`)** voice input.

### Key Capabilities
- **7-Page Responsive Web UI (`frontend/`):** Dashboard, Upload Documents (drag-and-drop, multi-format: PDF, PNG/JPG/TIFF, DOCX, XLSX, CSV, TXT, JSON), My Documents (search, filter, view, reprocess, delete), Ask Questions (Hybrid RAG with page citations + Whisper voice input + in-memory conversation checkpointer), Extract Invoice Details, Verify Invoice (math, PO match, duplicate detection, PDF/JSON report downloads), and Evaluation.
- **Single-command backend & frontend (`app.py`):** FastAPI serves both the REST API (`/api/*`) and the static HTML/CSS/JS frontend (`/`).

### Setup & Run
1. **Prerequisites:** Python 3.10+ (3.11+ recommended) and optional `tesseract-ocr` (`sudo apt install -y tesseract-ocr` on Linux) for scanned PDFs/images.
2. **Install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Configure environment:**
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY in .env
   ```
4. **Start the application:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:8000` in your browser.

---

## How I checked it works
- **Automated Test Suite:** `.venv/bin/pytest -v -rs` → **21 passed** covering FastAPI API routes & static assets (`tests/test_api.py`), Whisper voice endpoint, PDF & multi-format ingestion, OCR fallback, LangChain chunking, Hybrid RAG + `MemorySaver` checkpointer, Gemini structured extraction, `Decimal` arithmetic, PO matching, duplicate detection, and PDF/JSON report generation.
- **6-Invoice Verification Log (including messy & scanned invoices):** Documented in [docs/verification_log.md](docs/verification_log.md) — covering a clean digital invoice + PO (`PASS`), an arithmetic mismatch (`FAIL`), a duplicate resubmission (`WARNING`), an incomplete text invoice (`WARNING`), and 2 real noisy scanned invoices from `data/sample_invoices/rvl_cdip/` via Tesseract OCR.
- **Sample Test Invoices (for Developers & Reviewers):**
  - **Scanned invoice images:** Included locally in `data/sample_invoices/rvl_cdip/` (10 noisy/scanned samples).
  - **1,000+ Digital PDF Invoices:** Download from [femstac/Sample-Pdf-invoices](https://github.com/femstac/Sample-Pdf-invoices) (kept external rather than committed so the repo and Docker image stay fast and lightweight).

---

## How I used AI tools
- **Coding & Architecture Assistance:** Used an AI coding assistant to scaffold and iterate on the FastAPI endpoints, responsive HTML5/CSS3/Vanilla JS frontend, Whisper voice integration, and unit/integration test suite, reviewing and running `pytest` after every change.
- **Application AI (Runtime):**
  - **Google Gemini (`google-genai`)** for document classification, structured invoice JSON extraction (validated with Pydantic v2), and grounded RAG Q&A with page citations.
  - **`BAAI/bge-small-en-v1.5`** local embeddings + **ChromaDB** for semantic + exact-ID hybrid search.
  - **`faster-whisper`** for local speech-to-text voice questions.

---

## What I'd do next with more time
- Connect to the council's ERP/payment database so duplicate detection checks historical paid invoices, not just workspace uploads.
- Add image pre-processing (deskew, adaptive thresholding) before Tesseract OCR to improve accuracy on noisy/skewed scans.
- Add multi-user authentication, audit logging, and cloud deployment (e.g., Docker + Render/Railway) with persistent object storage.

---

## Demo
- **Demo Video (3–5 minutes):** [Watch on Google Drive](https://drive.google.com/file/d/1B68oN4Wd5PUmmwS3hMuM4KVL_c-asIF0/view?usp=sharing)
- **Live Deployed App:** https://invoiceguard-kmgv.onrender.com
