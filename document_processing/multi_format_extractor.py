"""Multi-format document text extraction for images, text/structured files, and Office docs."""

import logging
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

from core.exceptions import DocumentValidationError, PDFExtractionError
from document_processing.ocr_processor import run_ocr_on_image
from document_processing.pdf_extractor import extract_pdf_pages
from document_processing.text_cleaner import clean_extracted_text
from schemas.document import PageExtractionResult

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".json",
    ".xml",
    ".html",
    ".htm",
    ".yaml",
    ".yml",
    ".log",
}
OFFICE_EXTENSIONS = {".docx", ".xlsx"}


def _decode_text_bytes(raw_bytes: bytes) -> str:
    if b"\x00" in raw_bytes[:4096]:
        raise DocumentValidationError(
            "Binary file format is not supported for text extraction."
        )
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def _extract_docx_pages(file_path: Path) -> list[PageExtractionResult]:
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                raise DocumentValidationError("Invalid DOCX file: missing word/document.xml.")
            xml_bytes = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise DocumentValidationError(f"Corrupted DOCX file: {exc}") from exc

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p") or p.tag == "p":
            texts = [t.text for t in p.iter() if (t.tag.endswith("}t") or t.tag == "t") and t.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)

    raw_text = "\n".join(paragraphs)
    cleaned = clean_extracted_text(raw_text)
    return [
        PageExtractionResult(
            page_number=1,
            raw_text=raw_text,
            cleaned_text=cleaned,
            extraction_method="office_extraction" if cleaned else "empty",
            char_count=len(cleaned),
            ocr_used=False,
        )
    ]


def _extract_xlsx_pages(file_path: Path) -> list[PageExtractionResult]:
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            names = zf.namelist()
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root.iter():
                    if si.tag.endswith("}si") or si.tag == "si":
                        parts = [
                            t.text
                            for t in si.iter()
                            if (t.tag.endswith("}t") or t.tag == "t") and t.text
                        ]
                        shared_strings.append("".join(parts))

            sheet_names = sorted(
                n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
            )
            if not sheet_names:
                raise DocumentValidationError("Invalid XLSX file: no worksheets found.")

            pages: list[PageExtractionResult] = []
            for idx, sheet_name in enumerate(sheet_names, start=1):
                sheet_root = ET.fromstring(zf.read(sheet_name))
                rows_text: list[str] = []
                for row in sheet_root.iter():
                    if not (row.tag.endswith("}row") or row.tag == "row"):
                        continue
                    cell_vals: list[str] = []
                    for cell in row:
                        cell_type = cell.attrib.get("t", "")
                        val_text = ""
                        for child in cell:
                            if child.tag.endswith("}v") or child.tag == "v":
                                val_text = child.text or ""
                                break
                            if child.tag.endswith("}is") or child.tag == "is":
                                val_text = "".join(
                                    t.text
                                    for t in child.iter()
                                    if (t.tag.endswith("}t") or t.tag == "t") and t.text
                                )
                                break
                        if cell_type == "s" and val_text.isdigit():
                            s_idx = int(val_text)
                            val_text = shared_strings[s_idx] if s_idx < len(shared_strings) else val_text
                        if val_text:
                            cell_vals.append(val_text)
                    if cell_vals:
                        rows_text.append(" | ".join(cell_vals))

                raw_text = "\n".join(rows_text)
                cleaned = clean_extracted_text(raw_text)
                pages.append(
                    PageExtractionResult(
                        page_number=idx,
                        raw_text=raw_text,
                        cleaned_text=cleaned,
                        extraction_method="office_extraction" if cleaned else "empty",
                        char_count=len(cleaned),
                        ocr_used=False,
                    )
                )
            return pages
    except zipfile.BadZipFile as exc:
        raise DocumentValidationError(f"Corrupted XLSX file: {exc}") from exc


def extract_document_pages(
    file_path: Path,
    *,
    max_pages: int = 25,
    min_digital_chars: int = 40,
    ocr_dpi: int = 200,
    tesseract_cmd: str = "",
) -> tuple[list[PageExtractionResult], list[str]]:
    """Extract raw and cleaned text pages from PDF, image, Office, or text documents."""
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        return extract_pdf_pages(
            file_path,
            max_pages=max_pages,
            min_digital_chars=min_digital_chars,
            ocr_dpi=ocr_dpi,
            tesseract_cmd=tesseract_cmd,
        )

    if ext in IMAGE_EXTENSIONS:
        try:
            with Image.open(file_path) as img:
                raw_ocr = run_ocr_on_image(img, tesseract_cmd=tesseract_cmd)
        except PDFExtractionError:
            raise
        except Exception as exc:
            raise DocumentValidationError(f"Unable to open image file '{file_path.name}': {exc}") from exc

        cleaned_ocr = clean_extracted_text(raw_ocr)
        warnings: list[str] = []
        if not cleaned_ocr:
            warnings.append("Page 1: OCR produced no readable text from the uploaded image.")
        return (
            [
                PageExtractionResult(
                    page_number=1,
                    raw_text=raw_ocr,
                    cleaned_text=cleaned_ocr,
                    extraction_method="ocr" if cleaned_ocr else "empty",
                    char_count=len(cleaned_ocr),
                    ocr_used=True,
                )
            ],
            warnings,
        )

    if ext == ".docx":
        return _extract_docx_pages(file_path), []

    if ext == ".xlsx":
        return _extract_xlsx_pages(file_path), []

    # Plain-text or structured text files (including .txt, .csv, .json, .md, etc.)
    raw_bytes = file_path.read_bytes()
    raw_text = _decode_text_bytes(raw_bytes)
    cleaned = clean_extracted_text(raw_text)
    warnings = []
    if ext not in TEXT_EXTENSIONS:
        warnings.append(
            f"Processed '{file_path.name}' as a text document (extension '{ext or 'none'}')."
        )
    return (
        [
            PageExtractionResult(
                page_number=1,
                raw_text=raw_text,
                cleaned_text=cleaned,
                extraction_method="text_extraction" if cleaned else "empty",
                char_count=len(cleaned),
                ocr_used=False,
            )
        ],
        warnings,
    )
