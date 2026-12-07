"""Tests for Decimal arithmetic checks, PO matching, and JSON/PDF verification reports."""

from decimal import Decimal
from pathlib import Path

from config.settings import Settings
from schemas.document import DocumentRecord
from schemas.invoice import EvidenceRef, ExtractedInvoiceData, InvoiceLineItem
from services.report_service import generate_verification_report, render_report_pdf_bytes
from services.verification_service import match_invoice_against_po, verify_invoice_arithmetic


def _doc(doc_id: str, file_name: str, doc_type: str = "invoice") -> DocumentRecord:
    return DocumentRecord(
        document_id=doc_id,
        file_name=file_name,
        stored_filename=f"{doc_id}.pdf",
        file_path=f"storage/uploads/{doc_id}.pdf",
        file_size=1024,
        sha256_hash=f"hash-{doc_id}",
        document_type=doc_type,  # type: ignore[arg-type]
        processing_status="Indexed",
        page_count=1,
        chunk_count=1,
        upload_timestamp="2026-12-07T10:00:00+00:00",
        updated_timestamp="2026-12-07T10:00:00+00:00",
    )


def test_arithmetic_verification_pass_and_fail_with_decimal() -> None:
    valid_invoice = ExtractedInvoiceData(
        document_id="DOC-001",
        invoice_number="INV-100",
        vendor_name="Civic Supplies Ltd",
        currency="USD",
        subtotal=Decimal("200.00"),
        tax_amount=Decimal("20.00"),
        discount=Decimal("10.00"),
        grand_total=Decimal("210.00"),
        line_items=[
            InvoiceLineItem(
                description="Printer Paper",
                quantity=Decimal("10"),
                unit_price=Decimal("20.00"),
                line_total=Decimal("200.00"),
            )
        ],
    )
    checks = verify_invoice_arithmetic(valid_invoice)
    assert all(c.status == "PASS" for c in checks)

    bad_invoice = ExtractedInvoiceData(
        document_id="DOC-002",
        invoice_number="INV-101",
        vendor_name="Civic Supplies Ltd",
        currency="USD",
        subtotal=Decimal("200.00"),
        tax_amount=Decimal("20.00"),
        grand_total=Decimal("250.00"),  # Should be 220.00
        line_items=[
            InvoiceLineItem(
                description="Printer Paper",
                quantity=Decimal("10"),
                unit_price=Decimal("20.00"),
                line_total=Decimal("190.00"),  # Should be 200.00
            )
        ],
    )
    bad_checks = verify_invoice_arithmetic(bad_invoice)
    failed = [c for c in bad_checks if c.status == "FAIL"]
    assert len(failed) == 3  # line multiplication, line sum vs subtotal, subtotal+tax vs grand total


def test_po_matching_and_report_json_pdf_generation(tmp_path: Path) -> None:
    settings = Settings(report_directory=str(tmp_path / "reports"))
    inv_doc = _doc("DOC-001", "inv_001.pdf", "invoice")
    po_doc = _doc("DOC-002", "po_001.pdf", "purchase_order")

    inv = ExtractedInvoiceData(
        document_id="DOC-001",
        invoice_number="INV-501",
        invoice_date="2026-12-01",
        vendor_name="Metro Office Supplies Inc.",
        purchase_order_number="PO-8801",
        currency="USD",
        subtotal=Decimal("100.00"),
        tax_amount=Decimal("10.00"),
        grand_total=Decimal("110.00"),
        line_items=[
            InvoiceLineItem(
                description="Laser Toner",
                item_code="TNR-10",
                quantity=Decimal("2"),
                unit_price=Decimal("50.00"),
                line_total=Decimal("100.00"),
                source_page=1,
            )
        ],
        evidence=[
            EvidenceRef(field_name="grand_total", page_number=1, snippet="Grand Total: $110.00")
        ],
    )
    matching_po = ExtractedInvoiceData(
        document_id="DOC-002",
        vendor_name="Metro Office Supplies",
        purchase_order_number="PO-8801",
        currency="USD",
        grand_total=Decimal("110.00"),
        line_items=[
            InvoiceLineItem(
                description="Laser Toner",
                item_code="TNR-10",
                quantity=Decimal("2"),
                unit_price=Decimal("50.00"),
                line_total=Decimal("100.00"),
            )
        ],
    )

    po_pass = match_invoice_against_po(inv, matching_po)
    assert po_pass.status == "PASS"

    report = generate_verification_report(
        target_doc=inv_doc,
        target_invoice=inv,
        po_invoice=matching_po,
        all_documents=[inv_doc, po_doc],
        extracted_by_doc_id={"DOC-001": inv, "DOC-002": matching_po},
        settings=settings,
    )
    assert report.overall_status == "PASS"
    assert (tmp_path / "reports" / "DOC-001_report.json").is_file()
    pdf_bytes = render_report_pdf_bytes(report)
    assert pdf_bytes.startswith(b"%PDF")

    # Mismatched PO quantity -> FAIL
    mismatched_po = matching_po.model_copy(
        update={
            "line_items": [
                InvoiceLineItem(
                    description="Laser Toner",
                    item_code="TNR-10",
                    quantity=Decimal("1"),
                    unit_price=Decimal("50.00"),
                    line_total=Decimal("50.00"),
                )
            ]
        }
    )
    po_fail = match_invoice_against_po(inv, mismatched_po)
    assert po_fail.status == "FAIL"
