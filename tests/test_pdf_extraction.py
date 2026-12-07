"""Tests for PDF extraction, OCR fallback, text cleaning, validation, and lifecycle."""

from pathlib import Path

import pytest

from config.settings import Settings
from core.exceptions import DocumentValidationError, DuplicateDocumentError, PDFExtractionError
from document_processing.ocr_processor import is_ocr_available
from document_processing.pdf_extractor import extract_pdf_pages
from document_processing.text_cleaner import clean_extracted_text
from services.document_service import DocumentService
from tests.conftest import (
    DeterministicFakeEmbedder,
    make_digital_pdf_bytes,
    make_scanned_pdf_bytes,
)
from vectorstore.chroma_store import ChromaVectorStore


def _make_settings(tmp_path: Path, max_mb: int = 1) -> Settings:
    return Settings(
        gemini_api_key="",
        upload_directory=str(tmp_path / "uploads"),
        extracted_directory=str(tmp_path / "extracted"),
        report_directory=str(tmp_path / "reports"),
        chroma_persist_directory=str(tmp_path / "chroma_db"),
        registry_file=str(tmp_path / "documents_registry.json"),
        max_file_size_mb=max_mb,
        max_pdf_pages=10,
        min_digital_text_chars_per_page=30,
    )


def test_digital_pdf_extraction_preserves_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "digital.pdf"
    pdf_path.write_bytes(
        make_digital_pdf_bytes(
            [
                "Invoice No: INV-2026-001\nVendor: Civic Supplies Ltd\nAmount: $1,250.00",
                "Page 2 Details\nPurchase Order: PO-2026-88\nTotal Due: $1,250.00",
            ]
        )
    )
    pages, warnings = extract_pdf_pages(pdf_path, min_digital_chars=30)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[0].extraction_method == "pdf_extraction"
    assert pages[0].ocr_used is False
    assert "INV-2026-001" in pages[0].cleaned_text
    assert pages[1].page_number == 2
    assert "PO-2026-88" in pages[1].cleaned_text
    assert warnings == []


def test_text_cleaning_preserves_financial_symbols_and_ids() -> None:
    raw = "Invoice #INV-2026-009\r\n====================\r\nTotal: ₹25,000.50\x00   \n\n\n\nPO-4410\t\t\t\tUSD 100.00"
    cleaned = clean_extracted_text(raw)
    assert "INV-2026-009" in cleaned
    assert "₹25,000.50" in cleaned
    assert "PO-4410" in cleaned
    assert "USD 100.00" in cleaned
    assert "\x00" not in cleaned
    assert "\r" not in cleaned


def test_empty_and_corrupted_pdf_rejection(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = ChromaVectorStore(settings.chroma_dir_path)
    service = DocumentService(settings, store, DeterministicFakeEmbedder())

    with pytest.raises(DocumentValidationError, match="empty"):
        service.ingest_pdf_bytes(file_name="empty.pdf", file_bytes=b"")

    with pytest.raises(DocumentValidationError, match="Invalid PDF"):
        service.ingest_pdf_bytes(file_name="fake.pdf", file_bytes=b"not a pdf")

    with pytest.raises(DocumentValidationError, match="Only PDF"):
        service.ingest_pdf_bytes(file_name="notes.txt", file_bytes=b"hello")

    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"%PDF-1.4\n<< /broken >>\n%%EOF")
    with pytest.raises(PDFExtractionError):
        extract_pdf_pages(corrupt_path)


def test_document_ingestion_duplicate_prevention_reprocess_and_delete(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = ChromaVectorStore(settings.chroma_dir_path)
    service = DocumentService(settings, store, DeterministicFakeEmbedder())

    pdf_bytes = make_digital_pdf_bytes(
        ["TAX INVOICE INV-101\nVendor: Metro Paper Co.\nSubtotal: 500.00\nGrand Total: 500.00"]
    )
    record = service.ingest_pdf_bytes(
        file_name="../../evil/invoice_101.pdf",
        file_bytes=pdf_bytes,
        document_type="invoice",
    )
    assert record.document_id == "DOC-001"
    assert record.file_name == "invoice_101.pdf"
    assert record.processing_status == "Indexed"
    assert record.chunk_count >= 1
    assert store.count_chunks({"document_id": "DOC-001"}) == record.chunk_count

    # Duplicate ingestion prevented by default
    with pytest.raises(DuplicateDocumentError):
        service.ingest_pdf_bytes(
            file_name="invoice_101_copy.pdf",
            file_bytes=pdf_bytes,
            document_type="invoice",
        )

    # Reprocessing succeeds cleanly without duplicating chunks
    before_count = store.count_chunks({"document_id": "DOC-001"})
    reprocessed = service.reprocess_document("DOC-001")
    assert reprocessed.processing_status == "Indexed"
    assert store.count_chunks({"document_id": "DOC-001"}) == before_count

    # Deletion cleans up ChromaDB, disk files, and registry
    assert service.delete_document("DOC-001") is True
    assert store.count_chunks({"document_id": "DOC-001"}) == 0
    assert service.get_document("DOC-001") is None


@pytest.mark.skipif(
    not is_ocr_available(),
    reason="Tesseract OCR executable is not installed on this system.",
)
def test_scanned_pdf_ocr_extraction(tmp_path: Path) -> None:
    scanned_path = tmp_path / "scanned.pdf"
    scanned_path.write_bytes(make_scanned_pdf_bytes(["INVOICE INV-555", "TOTAL 200.00"]))
    pages, _ = extract_pdf_pages(scanned_path, min_digital_chars=30)
    assert len(pages) == 1
    assert pages[0].ocr_used is True
    assert pages[0].extraction_method == "ocr"
    assert pages[0].cleaned_text


def test_scanned_pdf_without_tesseract_marks_failed_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "document_processing.ocr_processor.resolve_tesseract_executable",
        lambda _cmd="": None,
    )
    settings = _make_settings(tmp_path)
    store = ChromaVectorStore(settings.chroma_dir_path)
    service = DocumentService(settings, store, DeterministicFakeEmbedder())

    record = service.ingest_pdf_bytes(
        file_name="scan_no_ocr.pdf",
        file_bytes=make_scanned_pdf_bytes(["SCANNED INVOICE"]),
        document_type="invoice",
    )
    assert record.processing_status == "Failed"
    assert record.error_message and "Tesseract" in record.error_message
    assert store.count_chunks({"document_id": record.document_id}) == 0
