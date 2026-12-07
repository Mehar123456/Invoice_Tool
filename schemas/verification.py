"""Pydantic schemas for deterministic verification, PO matching, duplicates, and reports."""

from typing import Literal

from pydantic import BaseModel, Field

CheckStatus = Literal["PASS", "WARNING", "FAIL"]


class ArithmeticCheckResult(BaseModel):
    """Outcome of a single deterministic Decimal arithmetic check."""

    check_name: str
    status: CheckStatus
    expected: str | None = None
    actual: str | None = None
    explanation: str


class POMatchItem(BaseModel):
    """Line-item comparison between an invoice line and a purchase-order line."""

    description: str
    item_code: str | None = None
    status: CheckStatus
    invoice_qty: str | None = None
    po_qty: str | None = None
    invoice_unit_price: str | None = None
    po_unit_price: str | None = None
    explanation: str


class POMatchResult(BaseModel):
    """Purchase order comparison outcome."""

    status: CheckStatus
    po_document_id: str | None = None
    po_number_expected: str | None = None
    po_number_actual: str | None = None
    vendor_match: bool | None = None
    currency_match: bool | None = None
    total_difference: str | None = None
    item_comparisons: list[POMatchItem] = Field(default_factory=list)
    missing_po_items: list[str] = Field(default_factory=list)
    extra_invoice_items: list[str] = Field(default_factory=list)
    summary: str


class DuplicateMatch(BaseModel):
    """Potential exact or business-level duplicate invoice match."""

    matched_document_id: str
    matched_file_name: str
    match_level: Literal["exact_sha256", "business_metadata"]
    reason: str
    vendor_name: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    currency: str | None = None
    grand_total: str | None = None


class DuplicateCheckResult(BaseModel):
    """Duplicate detection summary."""

    status: CheckStatus
    matches: list[DuplicateMatch] = Field(default_factory=list)
    summary: str


class VerificationReport(BaseModel):
    """Complete explainable verification report generated for human review."""

    report_id: str
    document_id: str
    file_name: str
    generated_at: str
    overall_status: CheckStatus
    vendor_name: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    po_number: str | None = None
    currency: str | None = None
    invoice_total: str | None = None
    arithmetic_checks: list[ArithmeticCheckResult] = Field(default_factory=list)
    po_comparison: POMatchResult
    duplicate_check: DuplicateCheckResult
    missing_information: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    recommended_next_action: str
    advisory_notice: str = (
        "Decision-support only: InvoiceGuard never automatically approves invoices, "
        "initiates payments, or establishes fraud. A human reviewer must make the final decision."
    )
