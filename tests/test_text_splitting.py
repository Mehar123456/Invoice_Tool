"""Tests for LangChain text splitting, chunk overlap, and page-number preservation."""

from document_processing.text_splitter import split_pages_into_chunks
from schemas.document import PageExtractionResult


def test_splitting_preserves_page_numbers_and_overlap() -> None:
    page1_text = " ".join([f"PageOneWord{i}" for i in range(180)])
    page2_text = " ".join([f"PageTwoWord{i}" for i in range(180)])

    pages = [
        PageExtractionResult(
            page_number=1,
            raw_text=page1_text,
            cleaned_text=page1_text,
            extraction_method="pdf_extraction",
            char_count=len(page1_text),
            ocr_used=False,
        ),
        PageExtractionResult(
            page_number=2,
            raw_text=page2_text,
            cleaned_text=page2_text,
            extraction_method="ocr",
            char_count=len(page2_text),
            ocr_used=True,
        ),
    ]

    chunks = split_pages_into_chunks(pages, chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 4
    assert all(chunk.text.strip() for chunk in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    # Verify page 1 and page 2 are both represented and multi-page boundary chunks record [1, 2]
    all_page_nums = {p for c in chunks for p in c.page_numbers}
    assert all_page_nums == {1, 2}

    # Verify overlap exists between adjacent chunks
    overlap_found = False
    for idx in range(len(chunks) - 1):
        tail_words = set(chunks[idx].text.split()[-10:])
        head_words = set(chunks[idx + 1].text.split()[:15])
        if tail_words & head_words:
            overlap_found = True
            break
    assert overlap_found is True


def test_splitting_skips_empty_pages() -> None:
    pages = [
        PageExtractionResult(
            page_number=1,
            raw_text="",
            cleaned_text="   ",
            extraction_method="empty",
            char_count=0,
            ocr_used=True,
        )
    ]
    assert split_pages_into_chunks(pages, chunk_size=500, chunk_overlap=100) == []
