"""Two-level deterministic duplicate invoice detection."""

import re

from schemas.document import DocumentRecord
from schemas.invoice import ExtractedInvoiceData
from schemas.verification import DuplicateCheckResult, DuplicateMatch


def normalize_vendor_name(name: str | None) -> str:
    """Normalize vendor name by stripping punctuation, extra spaces, and legal suffixes."""
    if not name:
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    tokens = cleaned.split()
    suffixes = {"ltd", "limited", "inc", "llc", "corp", "corporation", "co", "pvt", "plc"}
    core = [tok for tok in tokens if tok not in suffixes]
    return " ".join(core or tokens)


def normalize_invoice_number(inv_number: str | None) -> str:
    """Normalize invoice number by removing spaces, hyphens, and punctuation."""
    if not inv_number:
        return ""
    return re.sub(r"[^a-z0-9]", "", inv_number.lower())


def detect_duplicate_invoices(
    *,
    target_doc: DocumentRecord,
    target_invoice: ExtractedInvoiceData,
    all_documents: list[DocumentRecord],
    extracted_by_doc_id: dict[str, ExtractedInvoiceData],
) -> DuplicateCheckResult:
    """Detect exact SHA-256 and business-level duplicate invoices within stored records."""
    matches: list[DuplicateMatch] = []
    seen_pairs: set[tuple[str, str]] = set()

    target_vendor_norm = normalize_vendor_name(target_invoice.vendor_name or target_doc.vendor_name)
    target_inv_norm = normalize_invoice_number(
        target_invoice.invoice_number or target_doc.invoice_number
    )

    for other in all_documents:
        if other.document_id == target_doc.document_id:
            continue
        if other.processing_status == "Failed":
            continue

        other_ext = extracted_by_doc_id.get(other.document_id)
        other_vendor = other_ext.vendor_name if other_ext else other.vendor_name
        other_inv_num = other_ext.invoice_number if other_ext else other.invoice_number
        other_date = other_ext.invoice_date if other_ext else None
        other_currency = other_ext.currency if other_ext else None
        other_total = (
            str(other_ext.grand_total)
            if other_ext and other_ext.grand_total is not None
            else None
        )

        # Level 1: Exact SHA-256 file hash
        if other.sha256_hash == target_doc.sha256_hash:
            key = (other.document_id, "exact_sha256")
            if key not in seen_pairs:
                seen_pairs.add(key)
                matches.append(
                    DuplicateMatch(
                        matched_document_id=other.document_id,
                        matched_file_name=other.file_name,
                        match_level="exact_sha256",
                        reason="Exact SHA-256 file hash match with an already uploaded document.",
                        vendor_name=other_vendor,
                        invoice_number=other_inv_num,
                        invoice_date=other_date,
                        currency=other_currency,
                        grand_total=other_total,
                    )
                )

        # Level 2: Business-level metadata (normalized vendor + invoice number, or date+currency+total)
        other_vendor_norm = normalize_vendor_name(other_vendor)
        other_inv_norm = normalize_invoice_number(other_inv_num)

        if target_vendor_norm and target_inv_norm:
            if target_vendor_norm == other_vendor_norm and target_inv_norm == other_inv_norm:
                key = (other.document_id, "business_metadata")
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    matches.append(
                        DuplicateMatch(
                            matched_document_id=other.document_id,
                            matched_file_name=other.file_name,
                            match_level="business_metadata",
                            reason=(
                                "Normalized vendor name and invoice number match "
                                f"({other_vendor} / {other_inv_num})."
                            ),
                            vendor_name=other_vendor,
                            invoice_number=other_inv_num,
                            invoice_date=other_date,
                            currency=other_currency,
                            grand_total=other_total,
                        )
                    )
                continue

        # Supporting signal: same normalized vendor + invoice date + currency + grand total
        if (
            target_vendor_norm
            and target_vendor_norm == other_vendor_norm
            and target_invoice.invoice_date
            and other_date == target_invoice.invoice_date
            and target_invoice.currency
            and other_currency == target_invoice.currency
            and target_invoice.grand_total is not None
            and other_ext is not None
            and other_ext.grand_total == target_invoice.grand_total
        ):
            key = (other.document_id, "business_metadata")
            if key not in seen_pairs:
                seen_pairs.add(key)
                matches.append(
                    DuplicateMatch(
                        matched_document_id=other.document_id,
                        matched_file_name=other.file_name,
                        match_level="business_metadata",
                        reason=(
                            "Same vendor, invoice date, currency, and total amount detected "
                            "requiring human verification."
                        ),
                        vendor_name=other_vendor,
                        invoice_number=other_inv_num,
                        invoice_date=other_date,
                        currency=other_currency,
                        grand_total=other_total,
                    )
                )

    if any(m.match_level == "exact_sha256" for m in matches):
        return DuplicateCheckResult(
            status="FAIL",
            matches=matches,
            summary=(
                f"Found {len(matches)} duplicate match(es), including an exact SHA-256 file match "
                "within records stored in InvoiceGuard."
            ),
        )
    if matches:
        return DuplicateCheckResult(
            status="WARNING",
            matches=matches,
            summary=(
                f"Found {len(matches)} possible business-level duplicate match(es) requiring human review. "
                "Similarity alone does not establish duplication or fraud."
            ),
        )
    return DuplicateCheckResult(
        status="PASS",
        matches=[],
        summary=(
            "No duplicates found within records currently stored in InvoiceGuard "
            "(external payment systems are not connected)."
        ),
    )
