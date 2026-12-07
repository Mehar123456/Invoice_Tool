"""Context construction and citation formatting for RAG answers."""

from typing import Any


def format_chunk_citation(chunk: dict[str, Any]) -> str:
    """Format a single chunk's file name and page number citation."""
    meta = chunk.get("metadata") or {}
    file_name = meta.get("file_name") or "unknown_document"
    page_numbers = meta.get("page_numbers") or meta.get("page_number")
    if page_numbers is not None and str(page_numbers).strip():
        return f"{file_name}, Page {page_numbers}"
    return str(file_name)


def build_rag_context(chunks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Build prompt context blocks and deduplicated source citations from retrieved chunks."""
    if not chunks:
        return "", []

    blocks: list[str] = []
    citations: list[str] = []
    seen_citations: set[str] = set()

    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata") or {}
        doc_id = meta.get("document_id", "unknown")
        file_name = meta.get("file_name", "unknown")
        doc_type = meta.get("document_type", "unknown")
        page_info = meta.get("page_numbers") or meta.get("page_number", "?")
        citation = format_chunk_citation(chunk)
        if citation not in seen_citations:
            seen_citations.add(citation)
            citations.append(citation)

        blocks.append(
            f"[Excerpt {idx} | File: {file_name} | Doc ID: {doc_id} | "
            f"Type: {doc_type} | Page: {page_info} | Chunk: {chunk.get('id', '')}]\n"
            f"{chunk.get('text', '')}"
        )

    return "\n\n---\n\n".join(blocks), citations
