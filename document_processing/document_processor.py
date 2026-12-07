"""Document processing pipeline combining extraction, cleaning, chunking, and metadata."""

from pathlib import Path

from config.settings import Settings
from document_processing.metadata_generator import generate_document_chunks
from document_processing.pdf_extractor import extract_pdf_pages
from document_processing.text_splitter import split_pages_into_chunks
from schemas.document import DocumentChunk, DocumentType, PageExtractionResult


def process_pdf_content(
    *,
    document_id: str,
    file_name: str,
    file_path: Path,
    document_type: DocumentType,
    upload_timestamp: str,
    settings: Settings,
) -> tuple[list[PageExtractionResult], str, str, list[DocumentChunk], list[str]]:
    """Extract, clean, split, and attach metadata for a PDF file."""
    pages, warnings = extract_pdf_pages(
        file_path,
        max_pages=settings.max_pdf_pages,
        min_digital_chars=settings.min_digital_text_chars_per_page,
        ocr_dpi=settings.ocr_dpi,
        tesseract_cmd=settings.tesseract_cmd,
    )

    raw_sections: list[str] = []
    cleaned_sections: list[str] = []
    for page in pages:
        raw_sections.append(f"--- Page {page.page_number} ({page.extraction_method}) ---\n{page.raw_text}")
        body = page.cleaned_text if page.cleaned_text else "[No readable text extracted]"
        cleaned_sections.append(
            f"--- Page {page.page_number} ({page.extraction_method}) ---\n{body}"
        )

    raw_full_text = "\n\n".join(raw_sections)
    cleaned_full_text = "\n\n".join(cleaned_sections)

    slices = split_pages_into_chunks(
        pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = generate_document_chunks(
        document_id=document_id,
        file_name=file_name,
        document_type=document_type,
        slices=slices,
        upload_timestamp=upload_timestamp,
    )
    return pages, raw_full_text, cleaned_full_text, chunks, warnings
