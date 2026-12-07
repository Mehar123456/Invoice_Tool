"""LangChain-based text splitting that preserves page references and table cohesion."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from schemas.document import PageExtractionResult


@dataclass(frozen=True)
class TextChunkSlice:
    """Intermediate chunk produced by splitting extracted pages."""

    chunk_index: int
    text: str
    page_number: int
    page_numbers: list[int]
    source: str


def split_pages_into_chunks(
    pages: list[PageExtractionResult],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunkSlice]:
    """Split cleaned document pages into overlapping chunks while preserving page numbers."""
    non_empty_pages = [page for page in pages if page.cleaned_text.strip()]
    if not non_empty_pages:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    # Track character span for every page inside the concatenated cleaned text.
    segments: list[str] = []
    page_spans: list[tuple[int, int, int, str]] = []
    cursor = 0
    for idx, page in enumerate(non_empty_pages):
        if idx > 0:
            separator = "\n\n"
            segments.append(separator)
            cursor += len(separator)
        text = page.cleaned_text.strip()
        start = cursor
        end = start + len(text)
        segments.append(text)
        page_spans.append((page.page_number, start, end, page.extraction_method))
        cursor = end

    full_text = "".join(segments)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        add_start_index=True,
        strip_whitespace=True,
    )
    lc_docs = splitter.create_documents([full_text])

    slices: list[TextChunkSlice] = []
    fallback_search_pos = 0
    chunk_index = 0

    for lc_doc in lc_docs:
        chunk_text = lc_doc.page_content.strip()
        if not chunk_text:
            continue

        start_idx = lc_doc.metadata.get("start_index", -1)
        if not isinstance(start_idx, int) or start_idx < 0:
            probe = chunk_text[: min(60, len(chunk_text))]
            found = full_text.find(probe, fallback_search_pos)
            start_idx = found if found >= 0 else fallback_search_pos

        end_idx = start_idx + len(chunk_text)
        fallback_search_pos = max(fallback_search_pos, start_idx + 1)

        matched_pages: list[int] = []
        matched_sources: list[str] = []
        for page_num, p_start, p_end, method in page_spans:
            if start_idx < p_end and end_idx > p_start:
                if page_num not in matched_pages:
                    matched_pages.append(page_num)
                if method not in matched_sources and method != "empty":
                    matched_sources.append(method)

        if not matched_pages:
            matched_pages = [page_spans[0][0]]
        if not matched_sources:
            matched_sources = [page_spans[0][3]]

        slices.append(
            TextChunkSlice(
                chunk_index=chunk_index,
                text=chunk_text,
                page_number=matched_pages[0],
                page_numbers=matched_pages,
                source=",".join(matched_sources),
            )
        )
        chunk_index += 1

    return slices
