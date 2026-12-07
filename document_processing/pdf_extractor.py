"""Digital and scanned PDF extraction using PyMuPDF with selective OCR fallback."""

import io
import logging
from pathlib import Path

import pymupdf
from PIL import Image

from core.exceptions import PDFExtractionError
from document_processing.ocr_processor import run_ocr_on_image
from document_processing.text_cleaner import clean_extracted_text, is_text_sufficient
from schemas.document import PageExtractionResult

logger = logging.getLogger(__name__)


def extract_pdf_pages(
    file_path: Path,
    *,
    max_pages: int = 25,
    min_digital_chars: int = 40,
    ocr_dpi: int = 200,
    tesseract_cmd: str = "",
) -> tuple[list[PageExtractionResult], list[str]]:
    """Extract raw and cleaned text per page from a PDF, using OCR only where needed."""
    warnings: list[str] = []
    pages: list[PageExtractionResult] = []

    try:
        doc = pymupdf.open(file_path)
    except Exception as exc:
        raise PDFExtractionError(f"Unable to open PDF file: {exc}") from exc

    try:
        if doc.needs_pass:
            raise PDFExtractionError("Password-protected or encrypted PDFs are not supported.")

        total_pages = len(doc)
        if total_pages == 0:
            raise PDFExtractionError("The uploaded PDF contains zero pages.")

        if total_pages > max_pages:
            raise PDFExtractionError(
                f"PDF has {total_pages} pages, exceeding the configured limit of {max_pages} pages."
            )

        for index in range(total_pages):
            page_number = index + 1
            page = doc[index]
            raw_digital = page.get_text("text") or ""
            cleaned_digital = clean_extracted_text(raw_digital)

            if is_text_sufficient(cleaned_digital, min_chars=min_digital_chars):
                pages.append(
                    PageExtractionResult(
                        page_number=page_number,
                        raw_text=raw_digital,
                        cleaned_text=cleaned_digital,
                        extraction_method="pdf_extraction",
                        char_count=len(cleaned_digital),
                        ocr_used=False,
                    )
                )
                continue

            logger.info(
                "Page %s has insufficient digital text (%s chars); falling back to OCR.",
                page_number,
                len(cleaned_digital),
            )
            pixmap = page.get_pixmap(dpi=ocr_dpi)
            img_bytes = pixmap.tobytes("png")
            with Image.open(io.BytesIO(img_bytes)) as rendered_img:
                raw_ocr = run_ocr_on_image(rendered_img, tesseract_cmd=tesseract_cmd)

            cleaned_ocr = clean_extracted_text(raw_ocr)
            if cleaned_ocr:
                pages.append(
                    PageExtractionResult(
                        page_number=page_number,
                        raw_text=raw_ocr,
                        cleaned_text=cleaned_ocr,
                        extraction_method="ocr",
                        char_count=len(cleaned_ocr),
                        ocr_used=True,
                    )
                )
            elif cleaned_digital:
                warnings.append(
                    f"Page {page_number}: OCR produced no additional text; retained minimal digital text."
                )
                pages.append(
                    PageExtractionResult(
                        page_number=page_number,
                        raw_text=raw_digital,
                        cleaned_text=cleaned_digital,
                        extraction_method="pdf_extraction",
                        char_count=len(cleaned_digital),
                        ocr_used=True,
                    )
                )
            else:
                warnings.append(f"Page {page_number}: No readable text could be extracted.")
                pages.append(
                    PageExtractionResult(
                        page_number=page_number,
                        raw_text=raw_ocr or raw_digital,
                        cleaned_text="",
                        extraction_method="empty",
                        char_count=0,
                        ocr_used=True,
                    )
                )
    finally:
        doc.close()

    return pages, warnings
