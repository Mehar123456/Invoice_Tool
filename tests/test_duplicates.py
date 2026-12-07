"""Tests for exact SHA-256 and business-level duplicate invoice detection."""

from decimal import Decimal

from schemas.document import DocumentRecord
from schemas.invoice import ExtractedInvoiceData
from services.duplicate_service import (
    detect_duplicate_invoices,
    normalize_invoice_number,
    normalize_vendor_name,
)


def _doc(doc_id: str, file_name: str, sha: str) -> DocumentRecord:
    return DocumentRecord(
        document_id=doc_id,
        file_name=file_name,
        stored_filename=f"{doc_id}.pdf",
        file_path=f"storage/uploads/{doc_id}.pdf",
        file_size=500,
        sha256_hash=sha,
        document_type="invoice",
        processing_status="Indexed",
        page_count=1,
        chunk_count=1,
        upload_timestamp="2026-12-07T10:00:00+00:00",
        updated_timestamp="2026-12-07T10:00:00+00:00",
    )


def test_normalization_and_two_level_duplicate_detection() -> None:
    assert normalize_vendor_name("Civic Supplies, Ltd.") == "civic supplies"
    assert normalize_invoice_number("INV - 2026 / 001") == "inv2026001"

    doc1 = _doc("DOC-001", "inv_a.pdf", "same-hash-123")
    doc2 = _doc("DOC-002", "inv_a_reupload.pdf", "same-hash-123")
    doc3 = _doc("DOC-003", "inv_b_scanned.pdf", "different-hash-456")

    ext1 = ExtractedInvoiceData(
        document_id="DOC-001",
        vendor_name="Civic Supplies Ltd.",
        invoice_number="INV-2026-001",
        invoice_date="2026-12-01",
        currency="USD",
        grand_total=Decimal("500.00"),
    )
    ext2 = ext1.model_copy(update={"document_id": "DOC-002"})
    ext3 = ExtractedInvoiceData(
        document_id="DOC-003",
        vendor_name="CIVIC SUPPLIES, INC",
        invoice_number="INV 2026/001",
        invoice_date="2026-12-01",
        currency="USD",
        grand_total=Decimal("500.00"),
    )

    # Exact SHA-256 duplicate check
    res_exact = detect_duplicate_invoices(
        target_doc=doc2,
        target_invoice=ext2,
        all_documents=[doc1, doc2],
        extracted_by_doc_id={"DOC-001": ext1, "DOC-002": ext2},
    )
    assert res_exact.status == "FAIL"
    assert any(m.match_level == "exact_sha256" for m in res_exact.matches)

    # Business-level duplicate check (different file hash, same normalized vendor + invoice #)
    res_business = detect_duplicate_invoices(
        target_doc=doc3,
        target_invoice=ext3,
        all_documents=[doc1, doc3],
        extracted_by_doc_id={"DOC-001": ext1, "DOC-003": ext3},
    )
    assert res_business.status == "WARNING"
    assert len(res_business.matches) == 1
    assert res_business.matches[0].match_level == "business_metadata"
