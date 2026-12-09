"""Pydantic schemas for uploaded documents, extracted pages, chunks, and metadata."""

from typing import Any, Literal

from pydantic import BaseModel, Field

DocumentType = Literal[
    "invoice",
    "purchase_order",
    "grn",
    "policy",
    "agreement",
    "supporting",
]

ProcessingStatus = Literal[
    "Uploaded",
    "Extracting",
    "Cleaning",
    "Chunking",
    "Embedding",
    "Indexed",
    "Failed",
]


class PageExtractionResult(BaseModel):
    """Raw and cleaned text extracted from a single PDF page."""

    page_number: int
    raw_text: str = ""
    cleaned_text: str = ""
    extraction_method: Literal[
        "pdf_extraction",
        "ocr",
        "text_extraction",
        "office_extraction",
        "empty",
    ]
    char_count: int = 0
    ocr_used: bool = False


class DocumentChunk(BaseModel):
    """Chunk ready for embedding and ChromaDB persistence."""

    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Persistent document registry record stored as JSON."""

    document_id: str
    file_name: str
    stored_filename: str
    file_path: str
    file_size: int
    sha256_hash: str
    document_type: DocumentType = "supporting"
    processing_status: ProcessingStatus = "Uploaded"
    page_count: int = 0
    chunk_count: int = 0
    ocr_used: bool = False
    extraction_sources: list[str] = Field(default_factory=list)
    upload_timestamp: str
    updated_timestamp: str
    vendor_name: str | None = None
    invoice_number: str | None = None
    po_number: str | None = None
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)


class DocumentExtractionContent(BaseModel):
    """Persisted raw and cleaned text content for an ingested PDF document."""

    document_id: str
    file_name: str
    document_type: DocumentType
    page_count: int
    pages: list[PageExtractionResult]
    raw_full_text: str
    cleaned_full_text: str
    chunks: list[DocumentChunk] = Field(default_factory=list)
