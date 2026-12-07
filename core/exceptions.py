"""Domain-specific exceptions for InvoiceGuard."""


class InvoiceGuardError(Exception):
    """Base exception for all InvoiceGuard application errors."""


class DocumentValidationError(InvoiceGuardError):
    """Raised when an uploaded document fails validation."""


class DuplicateDocumentError(DocumentValidationError):
    """Raised when an uploaded file matches an already-ingested SHA-256 hash."""

    def __init__(self, message: str, existing_document_id: str, existing_file_name: str) -> None:
        super().__init__(message)
        self.existing_document_id = existing_document_id
        self.existing_file_name = existing_file_name


class PDFExtractionError(InvoiceGuardError):
    """Raised when PyMuPDF fails to open or extract pages from a PDF."""


class OCRUnavailableError(InvoiceGuardError):
    """Raised when OCR is needed for a scanned page but Tesseract is not installed."""


class OCRExecutionError(InvoiceGuardError):
    """Raised when Tesseract OCR fails during page text recognition."""


class EmbeddingError(InvoiceGuardError):
    """Raised when embedding model loading or encoding fails."""


class VectorStoreError(InvoiceGuardError):
    """Raised when ChromaDB operations fail."""


class GeminiClientError(InvoiceGuardError):
    """Base error for Gemini API interactions."""


class GeminiConfigurationError(GeminiClientError):
    """Raised when GEMINI_API_KEY or model configuration is missing/invalid."""


class GeminiRateLimitError(GeminiClientError):
    """Raised when Gemini API returns a rate limit or quota error."""


class GeminiResponseParseError(GeminiClientError):
    """Raised when Gemini returns invalid or unparseable structured output."""


class ExtractionError(InvoiceGuardError):
    """Raised when structured invoice extraction fails."""


class VerificationError(InvoiceGuardError):
    """Raised when verification execution fails."""
