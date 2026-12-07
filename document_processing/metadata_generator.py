"""Chunk metadata and ID generation for document indexing and retrieval."""

from typing import Any

from document_processing.text_splitter import TextChunkSlice
from schemas.document import DocumentChunk


def build_chunk_id(document_id: str, chunk_index: int) -> str:
    """Create a deterministic unique chunk identifier."""
    return f"{document_id}-CHUNK-{chunk_index:03d}"


def build_chunk_metadata(
    *,
    document_id: str,
    file_name: str,
    document_type: str,
    chunk_slice: TextChunkSlice,
    upload_timestamp: str,
    vendor_name: str | None = None,
    invoice_number: str | None = None,
    po_number: str | None = None,
) -> dict[str, Any]:
    """Build standardized metadata dictionary for a single chunk."""
    page_numbers_str = ",".join(str(p) for p in chunk_slice.page_numbers)
    return {
        "document_id": document_id,
        "file_name": file_name,
        "document_type": document_type,
        "page_number": chunk_slice.page_number,
        "page_numbers": page_numbers_str,
        "chunk_index": chunk_slice.chunk_index,
        "source": chunk_slice.source,
        "upload_timestamp": upload_timestamp,
        "vendor_name": vendor_name,
        "invoice_number": invoice_number,
        "po_number": po_number,
    }


def generate_document_chunks(
    *,
    document_id: str,
    file_name: str,
    document_type: str,
    slices: list[TextChunkSlice],
    upload_timestamp: str,
    vendor_name: str | None = None,
    invoice_number: str | None = None,
    po_number: str | None = None,
) -> list[DocumentChunk]:
    """Combine chunk slices and standardized metadata into DocumentChunk models."""
    chunks: list[DocumentChunk] = []
    for chunk_slice in slices:
        chunk_id = build_chunk_id(document_id, chunk_slice.chunk_index)
        metadata = build_chunk_metadata(
            document_id=document_id,
            file_name=file_name,
            document_type=document_type,
            chunk_slice=chunk_slice,
            upload_timestamp=upload_timestamp,
            vendor_name=vendor_name,
            invoice_number=invoice_number,
            po_number=po_number,
        )
        chunks.append(DocumentChunk(id=chunk_id, text=chunk_slice.text, metadata=metadata))
    return chunks


def sanitize_metadata_for_chroma(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Remove None values and normalize types for ChromaDB metadata compatibility."""
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized
