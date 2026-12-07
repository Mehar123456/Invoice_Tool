"""Pydantic v2 schemas for structured Gemini invoice and PO extraction."""

from decimal import Decimal, InvalidOperation
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

_CURRENCY_PREFIX_RE = re.compile(r"^[₹$€£¥\s]+|[,\s]+$")


def parse_optional_decimal(value: Any) -> Decimal | None:
    """Parse numeric or cleanly formatted currency string into Decimal without guessing."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"null", "none", "n/a", "na", "-"}:
            return None
        # Strip leading currency symbol and thousands commas only if rest is a valid decimal number.
        cleaned = text.replace(",", "")
        for symbol in ("₹", "$", "€", "£", "¥", "USD", "INR", "EUR", "GBP"):
            cleaned = cleaned.replace(symbol, "")
        cleaned = cleaned.strip()
        try:
            return Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal value: {value!r}") from exc
    raise ValueError(f"Unsupported type for Decimal field: {type(value).__name__}")


class EvidenceRef(BaseModel):
    """Page reference and verbatim snippet supporting an extracted field."""

    field_name: str
    page_number: int | None = None
    snippet: str | None = None
    note: str | None = None


class InvoiceLineItem(BaseModel):
    """Single extracted invoice or purchase-order line item."""

    description: str | None = None
    item_code: str | None = None
    quantity: Decimal | None = None
    unit: str | None = None
    unit_price: Decimal | None = None
    tax_rate: Decimal | None = None
    tax_amount: Decimal | None = None
    line_total: Decimal | None = None
    source_page: int | None = None
    evidence_snippet: str | None = None

    @field_validator(
        "quantity",
        "unit_price",
        "tax_rate",
        "tax_amount",
        "line_total",
        mode="before",
    )
    @classmethod
    def _coerce_decimal(cls, value: Any) -> Decimal | None:
        return parse_optional_decimal(value)


class ExtractedInvoiceData(BaseModel):
    """Structured invoice or purchase-order data extracted by Gemini."""

    document_id: str = ""
    invoice_number: str | None = None
    invoice_date: str | None = None
    due_date: str | None = None
    vendor_name: str | None = None
    vendor_address: str | None = None
    vendor_tax_id: str | None = None
    customer_name: str | None = None
    customer_address: str | None = None
    currency: str | None = None
    purchase_order_number: str | None = None
    payment_terms: str | None = None
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    discount: Decimal | None = None
    grand_total: Decimal | None = None
    line_items: list[InvoiceLineItem] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    extraction_model: str | None = None
    extracted_at: str | None = None

    @field_validator("subtotal", "tax_amount", "discount", "grand_total", mode="before")
    @classmethod
    def _coerce_decimal(cls, value: Any) -> Decimal | None:
        return parse_optional_decimal(value)


class GeminiInvoiceExtractionPayload(BaseModel):
    """Schema passed to Gemini for structured JSON extraction (without internal timestamps)."""

    invoice_number: str | None = None
    invoice_date: str | None = None
    due_date: str | None = None
    vendor_name: str | None = None
    vendor_address: str | None = None
    vendor_tax_id: str | None = None
    customer_name: str | None = None
    customer_address: str | None = None
    currency: str | None = None
    purchase_order_number: str | None = None
    payment_terms: str | None = None
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    discount: Decimal | None = None
    grand_total: Decimal | None = None
    line_items: list[InvoiceLineItem] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @field_validator("subtotal", "tax_amount", "discount", "grand_total", mode="before")
    @classmethod
    def _coerce_decimal(cls, value: Any) -> Decimal | None:
        return parse_optional_decimal(value)
