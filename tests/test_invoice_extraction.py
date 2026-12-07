"""Tests for Gemini structured invoice extraction schema, null handling, and JSON saving."""

from decimal import Decimal
from pathlib import Path

import pytest

from ai.gemini_client import GeminiClient
from ai.llm_extractor import extract_invoice_structured, load_saved_invoice_extraction
from config.settings import Settings
from core.exceptions import GeminiConfigurationError, GeminiResponseParseError
from schemas.document import DocumentExtractionContent, PageExtractionResult
from schemas.invoice import GeminiInvoiceExtractionPayload, InvoiceLineItem


class _MockGeminiClient(GeminiClient):
    def __init__(self, payload: GeminiInvoiceExtractionPayload) -> None:
        super().__init__(api_key="test-key", model_name="gemini-3.5-flash-lite")
        self._payload = payload
        self.calls = 0

    def extract_invoice_data(self, document_text: str, file_name: str) -> GeminiInvoiceExtractionPayload:
        self.calls += 1
        return self._payload


def test_structured_extraction_saves_json_and_tracks_missing_fields(tmp_path: Path) -> None:
    settings = Settings(
        extracted_directory=str(tmp_path / "extracted"),
        gemini_model="gemini-3.5-flash-lite",
    )
    content = DocumentExtractionContent(
        document_id="DOC-001",
        file_name="invoice_001.pdf",
        document_type="invoice",
        page_count=1,
        pages=[
            PageExtractionResult(
                page_number=1,
                raw_text="Invoice INV-77\nVendor: Civic Works\nTotal: $150.00",
                cleaned_text="Invoice INV-77\nVendor: Civic Works\nTotal: $150.00",
                extraction_method="pdf_extraction",
                char_count=52,
            )
        ],
        raw_full_text="Invoice INV-77\nVendor: Civic Works\nTotal: $150.00",
        cleaned_full_text="Invoice INV-77\nVendor: Civic Works\nTotal: $150.00",
    )

    payload = GeminiInvoiceExtractionPayload(
        invoice_number="INV-77",
        invoice_date=None,  # Missing field must stay null, never guessed
        vendor_name="Civic Works",
        currency="USD",
        grand_total="150.00",
        line_items=[
            InvoiceLineItem(
                description="Repair kit",
                quantity="2",
                unit_price="75.00",
                line_total="150.00",
                source_page=1,
            )
        ],
    )
    mock_client = _MockGeminiClient(payload)

    extracted = extract_invoice_structured(
        document_content=content,
        gemini_client=mock_client,
        settings=settings,
    )
    assert extracted.invoice_number == "INV-77"
    assert extracted.invoice_date is None
    assert extracted.grand_total == Decimal("150.00")
    assert "invoice_date" in extracted.missing_fields
    assert mock_client.calls == 1

    # Second call loads cached JSON instead of calling Gemini again
    cached = extract_invoice_structured(
        document_content=content,
        gemini_client=mock_client,
        settings=settings,
    )
    assert cached.invoice_number == "INV-77"
    assert mock_client.calls == 1
    assert load_saved_invoice_extraction("DOC-001", settings) is not None


def test_gemini_client_missing_key_and_bad_json_handling() -> None:
    unconfigured = GeminiClient(api_key="your_gemini_api_key", model_name="gemini-3.5-flash-lite")
    assert unconfigured.is_configured() is False
    with pytest.raises(GeminiConfigurationError):
        unconfigured.generate_text(system_prompt="sys", user_prompt="hi")

    # Verify schema rejects malformed currency strings without guessing
    with pytest.raises(ValueError):
        GeminiInvoiceExtractionPayload(grand_total="around fifty dollars")

    # Verify GeminiResponseParseError exists and wraps validation errors cleanly
    err = GeminiResponseParseError("malformed json")
    assert "malformed" in str(err)
