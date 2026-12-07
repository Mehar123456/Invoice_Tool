"""Tests for chunk metadata generation and ChromaDB metadata sanitization."""

from document_processing.metadata_generator import (
    build_chunk_id,
    generate_document_chunks,
    sanitize_metadata_for_chroma,
)
from document_processing.text_splitter import TextChunkSlice


def test_chunk_metadata_generation_and_ids() -> None:
    slices = [
        TextChunkSlice(
            chunk_index=0,
            text="Supplier: Civic Supplies\nInvoice: INV-01",
            page_number=1,
            page_numbers=[1],
            source="pdf_extraction",
        ),
        TextChunkSlice(
            chunk_index=1,
            text="Subtotal 100.00 Grand Total 110.00",
            page_number=1,
            page_numbers=[1, 2],
            source="pdf_extraction,ocr",
        ),
    ]
    chunks = generate_document_chunks(
        document_id="DOC-001",
        file_name="supplier_invoice.pdf",
        document_type="invoice",
        slices=slices,
        upload_timestamp="2026-12-07T10:00:00+00:00",
    )

    assert chunks[0].id == build_chunk_id("DOC-001", 0)
    assert chunks[0].id == "DOC-001-CHUNK-000"
    assert chunks[0].metadata["document_id"] == "DOC-001"
    assert chunks[0].metadata["file_name"] == "supplier_invoice.pdf"
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[0].metadata["vendor_name"] is None
    assert chunks[1].id == "DOC-001-CHUNK-001"
    assert chunks[1].metadata["page_numbers"] == "1,2"

    sanitized = sanitize_metadata_for_chroma(chunks[0].metadata)
    assert "vendor_name" not in sanitized
    assert sanitized["document_id"] == "DOC-001"
    assert sanitized["chunk_index"] == 0
