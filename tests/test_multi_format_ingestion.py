"""Tests for multi-format document ingestion (TXT, CSV, DOCX, XLSX, Images, binary rejection)."""

import io
from pathlib import Path
import zipfile

from PIL import Image
import pytest

from config.settings import Settings
from core.exceptions import DocumentValidationError
from services.document_service import DocumentService
from tests.conftest import DeterministicFakeEmbedder
from vectorstore.chroma_store import ChromaVectorStore


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        upload_directory=str(tmp_path / "uploads"),
        extracted_directory=str(tmp_path / "extracted"),
        report_directory=str(tmp_path / "reports"),
        chroma_persist_directory=str(tmp_path / "chroma"),
        registry_file=str(tmp_path / "documents_registry.json"),
    )


def _make_minimal_docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>"
                "</w:document>"
            ),
        )
    return buf.getvalue()


def _make_minimal_xlsx_bytes(cell_value: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"<si><t>{cell_value}</t></si>"
                "</sst>"
            ),
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row></sheetData>'
                "</worksheet>"
            ),
        )
    return buf.getvalue()


def test_ingest_text_csv_docx_xlsx_and_reject_binary(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = ChromaVectorStore(settings.chroma_dir_path)
    service = DocumentService(settings, store, DeterministicFakeEmbedder())

    txt_rec = service.ingest_document_bytes(
        file_name="invoice_notes.txt",
        file_bytes=b"Invoice INV-9001\nVendor: Acme Corp\nTotal: $150.00",
        document_type="invoice",
    )
    assert txt_rec.processing_status == "Indexed"
    assert txt_rec.chunk_count >= 1

    csv_rec = service.ingest_document_bytes(
        file_name="line_items.csv",
        file_bytes=b"item,qty,price\nPaper,2,25.00\n",
        document_type="supporting",
    )
    assert csv_rec.processing_status == "Indexed"

    docx_rec = service.ingest_document_bytes(
        file_name="agreement.docx",
        file_bytes=_make_minimal_docx_bytes("Master Service Agreement with Acme Corp"),
        document_type="agreement",
    )
    assert docx_rec.processing_status == "Indexed"

    xlsx_rec = service.ingest_document_bytes(
        file_name="po_schedule.xlsx",
        file_bytes=_make_minimal_xlsx_bytes("PO-4410"),
        document_type="purchase_order",
    )
    assert xlsx_rec.processing_status == "Indexed"

    bin_rec = service.ingest_document_bytes(
        file_name="unknown.bin",
        file_bytes=b"\x00\x01\x02\x03binarydata",
        document_type="supporting",
    )
    assert bin_rec.processing_status == "Failed"
    assert bin_rec.error_message and "Binary file format" in bin_rec.error_message


def test_ingest_image_document_uses_ocr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "document_processing.multi_format_extractor.run_ocr_on_image",
        lambda _img, tesseract_cmd="": "INVOICE INV-IMG-01\nTotal: USD 420.00",
    )
    settings = _make_settings(tmp_path)
    store = ChromaVectorStore(settings.chroma_dir_path)
    service = DocumentService(settings, store, DeterministicFakeEmbedder())

    buf = io.BytesIO()
    Image.new("RGB", (60, 20), color="white").save(buf, format="PNG")

    img_rec = service.ingest_document_bytes(
        file_name="receipt.png",
        file_bytes=buf.getvalue(),
        document_type="invoice",
    )
    assert img_rec.processing_status == "Indexed"
    assert img_rec.ocr_used is True
    assert img_rec.chunk_count >= 1
