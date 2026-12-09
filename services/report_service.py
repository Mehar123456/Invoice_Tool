"""Explainable verification report generation and JSON/PDF export."""

from datetime import datetime, timezone
from pathlib import Path
import uuid

from fpdf import FPDF, XPos, YPos

from config.settings import Settings
from schemas.document import DocumentRecord
from schemas.invoice import ExtractedInvoiceData
from schemas.verification import (
    CheckStatus,
    VerificationReport,
)
from services.duplicate_service import detect_duplicate_invoices
from services.verification_service import (
    match_invoice_against_po,
    verify_invoice_arithmetic,
)


def _pdf_safe_text(text: str) -> str:
    """Convert text to Latin-1 safe characters for standard PDF core fonts."""
    replacements = {
        "₹": "INR ",
        "€": "EUR ",
        "—": "-",
        "–": "-",
        "’": "'",
        "“": '"',
        "”": '"',
        "×": "x",
    }
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def generate_verification_report(
    *,
    target_doc: DocumentRecord,
    target_invoice: ExtractedInvoiceData,
    po_invoice: ExtractedInvoiceData | None,
    all_documents: list[DocumentRecord],
    extracted_by_doc_id: dict[str, ExtractedInvoiceData],
    settings: Settings,
) -> VerificationReport:
    """Run deterministic arithmetic, PO matching, and duplicate checks to build a report."""
    arithmetic_checks = verify_invoice_arithmetic(
        target_invoice,
        rounding_tolerance=settings.rounding_tolerance,
    )
    po_comparison = match_invoice_against_po(
        target_invoice,
        po_invoice,
        rounding_tolerance=settings.rounding_tolerance,
    )
    duplicate_check = detect_duplicate_invoices(
        target_doc=target_doc,
        target_invoice=target_invoice,
        all_documents=all_documents,
        extracted_by_doc_id=extracted_by_doc_id,
    )

    warnings: list[str] = []
    supporting_evidence: list[str] = []
    source_references: list[str] = []

    has_fail = (
        any(c.status == "FAIL" for c in arithmetic_checks)
        or po_comparison.status == "FAIL"
        or duplicate_check.status == "FAIL"
    )
    has_warning = (
        any(c.status == "WARNING" for c in arithmetic_checks)
        or po_comparison.status == "WARNING"
        or duplicate_check.status == "WARNING"
        or bool(target_invoice.missing_fields)
        or bool(target_invoice.ambiguous_fields)
    )

    overall_status: CheckStatus = (
        "FAIL" if has_fail else ("WARNING" if has_warning else "PASS")
    )

    for check in arithmetic_checks:
        if check.status in {"WARNING", "FAIL"}:
            warnings.append(f"[{check.status}] {check.check_name}: {check.explanation}")

    if po_comparison.status in {"WARNING", "FAIL"}:
        warnings.append(f"[{po_comparison.status}] PO Comparison: {po_comparison.summary}")

    if duplicate_check.status in {"WARNING", "FAIL"}:
        warnings.append(f"[{duplicate_check.status}] Duplicate Check: {duplicate_check.summary}")

    for ev in target_invoice.evidence:
        page_label = f"Page {ev.page_number}" if ev.page_number is not None else "Page ?"
        snippet = f" — \"{ev.snippet}\"" if ev.snippet else ""
        supporting_evidence.append(f"{ev.field_name} ({target_doc.file_name}, {page_label}){snippet}")
        ref = f"{target_doc.file_name}, {page_label}"
        if ref not in source_references:
            source_references.append(ref)

    if not source_references:
        source_references.append(f"{target_doc.file_name} ({target_doc.page_count} page(s))")

    if po_invoice is not None:
        po_doc = next((d for d in all_documents if d.document_id == po_invoice.document_id), None)
        if po_doc:
            source_references.append(f"{po_doc.file_name} (PO {po_invoice.purchase_order_number or po_doc.document_id})")

    if overall_status == "PASS":
        recommended_action = (
            "Checks passed based on available evidence. Proceed to human approval and ERP payment verification."
        )
    elif overall_status == "WARNING":
        recommended_action = (
            "Human review recommended: verify missing fields, PO availability, or potential warnings before approval."
        )
    else:
        recommended_action = (
            "Hold for human investigation: resolve confirmed calculation, PO, or duplicate mismatches before processing."
        )

    invoice_total_str = (
        f"{target_invoice.grand_total} {target_invoice.currency or ''}".strip()
        if target_invoice.grand_total is not None
        else None
    )

    report = VerificationReport(
        report_id=f"REP-{target_doc.document_id}-{uuid.uuid4().hex[:6].upper()}",
        document_id=target_doc.document_id,
        file_name=target_doc.file_name,
        generated_at=datetime.now(timezone.utc).isoformat(),
        overall_status=overall_status,
        vendor_name=target_invoice.vendor_name,
        invoice_number=target_invoice.invoice_number,
        invoice_date=target_invoice.invoice_date,
        po_number=target_invoice.purchase_order_number,
        currency=target_invoice.currency,
        invoice_total=invoice_total_str,
        arithmetic_checks=arithmetic_checks,
        po_comparison=po_comparison,
        duplicate_check=duplicate_check,
        missing_information=list(target_invoice.missing_fields),
        warnings=warnings,
        supporting_evidence=supporting_evidence,
        source_references=source_references,
        recommended_next_action=recommended_action,
    )

    settings.report_dir_path.mkdir(parents=True, exist_ok=True)
    report_json_path = settings.report_dir_path / f"{target_doc.document_id}_report.json"
    report_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def load_saved_report(document_id: str, settings: Settings) -> VerificationReport | None:
    """Load the latest saved VerificationReport JSON for a document if present."""
    path = settings.report_dir_path / f"{document_id}_report.json"
    if not path.is_file():
        return None
    return VerificationReport.model_validate_json(path.read_text(encoding="utf-8"))


def list_saved_reports(settings: Settings) -> list[VerificationReport]:
    """List all saved verification reports."""
    report_dir = settings.report_dir_path
    if not report_dir.is_dir():
        return []
    reports: list[VerificationReport] = []
    for path in sorted(report_dir.glob("*_report.json")):
        try:
            reports.append(VerificationReport.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    reports.sort(key=lambda r: r.generated_at, reverse=True)
    return reports


def render_report_pdf_bytes(report: VerificationReport) -> bytes:
    """Render an explainable VerificationReport into a readable PDF document."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(
        0,
        10,
        _pdf_safe_text("InvoiceGuard Verification Report"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        6,
        _pdf_safe_text(
            f"Report ID: {report.report_id} | Generated: {report.generated_at}\n"
            f"Overall Result: {report.overall_status}\n"
            f"Advisory Notice: {report.advisory_notice}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        8,
        _pdf_safe_text("1. Invoice Metadata"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    meta_lines = [
        f"Document: {report.file_name} ({report.document_id})",
        f"Vendor: {report.vendor_name or 'N/A'}",
        f"Invoice Number: {report.invoice_number or 'N/A'}",
        f"Invoice Date: {report.invoice_date or 'N/A'}",
        f"PO Number: {report.po_number or 'N/A'}",
        f"Total: {report.invoice_total or 'N/A'}",
    ]
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        6,
        _pdf_safe_text("\n".join(meta_lines)),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        8,
        _pdf_safe_text("2. Arithmetic Verification"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    for chk in report.arithmetic_checks:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5.5,
            _pdf_safe_text(
                f"[{chk.status}] {chk.check_name} | Expected: {chk.expected or 'N/A'} | "
                f"Actual: {chk.actual or 'N/A'}\n  {chk.explanation}"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        8,
        _pdf_safe_text("3. Purchase Order Comparison"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        5.5,
        _pdf_safe_text(f"[{report.po_comparison.status}] {report.po_comparison.summary}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    for item in report.po_comparison.item_comparisons:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5.5,
            _pdf_safe_text(f"  - [{item.status}] {item.description}: {item.explanation}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        8,
        _pdf_safe_text("4. Duplicate Check"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        5.5,
        _pdf_safe_text(f"[{report.duplicate_check.status}] {report.duplicate_check.summary}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    for match in report.duplicate_check.matches:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5.5,
            _pdf_safe_text(
                f"  - {match.matched_document_id} ({match.matched_file_name}, {match.match_level}): {match.reason}"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        8,
        _pdf_safe_text("5. Recommended Next Action & References"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        5.5,
        _pdf_safe_text(report.recommended_next_action),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    if report.source_references:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5.5,
            _pdf_safe_text("Sources: " + "; ".join(report.source_references)),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    raw_output = pdf.output()
    return bytes(raw_output) if not isinstance(raw_output, bytes) else raw_output
