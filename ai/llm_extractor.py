"""Structured invoice/PO extraction using Gemini with JSON persistence."""

from datetime import datetime, timezone
import logging
from pathlib import Path

from ai.gemini_client import GeminiClient
from config.settings import Settings
from core.exceptions import ExtractionError
from schemas.document import DocumentExtractionContent
from schemas.invoice import ExtractedInvoiceData

logger = logging.getLogger(__name__)

_CRITICAL_FIELDS = (
    "invoice_number",
    "invoice_date",
    "vendor_name",
    "currency",
    "grand_total",
)


def _compute_deterministic_missing_fields(data: ExtractedInvoiceData) -> list[str]:
    """Ensure critical missing fields are consistently reported even if omitted by LLM."""
    missing = list(data.missing_fields)
    for field_name in _CRITICAL_FIELDS:
        if getattr(data, field_name) is None and field_name not in missing:
            missing.append(field_name)
    if not data.line_items and "line_items" not in missing:
        missing.append("line_items")
    return missing


def extracted_invoice_json_path(document_id: str, settings: Settings) -> Path:
    """Return canonical path under storage/extracted/ for structured invoice JSON."""
    return settings.extracted_dir_path / f"{document_id}_invoice.json"


def load_saved_invoice_extraction(
    document_id: str,
    settings: Settings,
) -> ExtractedInvoiceData | None:
    """Load previously extracted structured invoice JSON if present."""
    path = extracted_invoice_json_path(document_id, settings)
    if not path.is_file():
        return None
    try:
        return ExtractedInvoiceData.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not parse saved extraction JSON %s: %s", path, exc)
        return None


def save_invoice_extraction(
    extracted: ExtractedInvoiceData,
    settings: Settings,
) -> Path:
    """Save validated ExtractedInvoiceData JSON to storage/extracted/."""
    settings.extracted_dir_path.mkdir(parents=True, exist_ok=True)
    path = extracted_invoice_json_path(extracted.document_id, settings)
    path.write_text(extracted.model_dump_json(indent=2), encoding="utf-8")
    return path


def extract_invoice_structured(
    *,
    document_content: DocumentExtractionContent,
    gemini_client: GeminiClient,
    settings: Settings,
    force_reextract: bool = False,
) -> ExtractedInvoiceData:
    """Run or load cached Gemini structured extraction for an invoice or PO document."""
    if not force_reextract:
        cached = load_saved_invoice_extraction(document_content.document_id, settings)
        if cached is not None:
            return cached

    if not document_content.cleaned_full_text.strip():
        raise ExtractionError(
            f"Document '{document_content.file_name}' contains no extracted text for Gemini analysis."
        )

    payload = gemini_client.extract_invoice_data(
        document_text=document_content.cleaned_full_text,
        file_name=document_content.file_name,
    )

    extracted = ExtractedInvoiceData(
        document_id=document_content.document_id,
        **payload.model_dump(),
        extraction_model=gemini_client.model_name,
        extracted_at=datetime.now(timezone.utc).isoformat(),
    )
    extracted.missing_fields = _compute_deterministic_missing_fields(extracted)
    save_invoice_extraction(extracted, settings)
    return extracted
