"""Tesseract OCR wrapper and Pillow preprocessing migrated from Phase 2."""

import logging
import os
import shutil
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps

from core.exceptions import OCRExecutionError, OCRUnavailableError

logger = logging.getLogger(__name__)


def resolve_tesseract_executable(tesseract_cmd: str = "") -> str | None:
    """Locate Tesseract executable via settings, PATH, or common Windows paths."""
    candidates: list[str] = []
    if tesseract_cmd:
        candidates.append(tesseract_cmd.strip())

    which_path = shutil.which("tesseract")
    if which_path:
        candidates.append(which_path)

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    candidates.extend(
        [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            str(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
            if local_app_data
            else "",
        ]
    )

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate))
    return None


def is_ocr_available(tesseract_cmd: str = "") -> bool:
    """Return True if a usable Tesseract OCR binary exists."""
    return resolve_tesseract_executable(tesseract_cmd) is not None


def preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """Normalize orientation, grayscale, contrast, and resolution for OCR accuracy."""
    processed = ImageOps.exif_transpose(image)
    processed = processed.convert("L")
    processed = ImageOps.autocontrast(processed)

    min_width = 1200
    if 0 < processed.width < min_width:
        scale = min_width / processed.width
        new_size = (int(processed.width * scale), int(processed.height * scale))
        processed = processed.resize(new_size, Image.Resampling.LANCZOS)

    return processed


def run_ocr_on_image(image: Image.Image, tesseract_cmd: str = "") -> str:
    """Run Tesseract OCR on a Pillow image and return extracted text."""
    executable = resolve_tesseract_executable(tesseract_cmd)
    if not executable:
        raise OCRUnavailableError(
            "OCR is required for scanned PDF pages, but Tesseract OCR is not installed. "
            "Install Tesseract OCR and configure TESSERACT_CMD in .env."
        )

    pytesseract.pytesseract.tesseract_cmd = executable
    prepared = preprocess_image_for_ocr(image)

    try:
        text = pytesseract.image_to_string(prepared, config="--psm 6")
        return text or ""
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(
            "Tesseract OCR executable could not be executed. Check TESSERACT_CMD in .env."
        ) from exc
    except Exception as exc:
        logger.exception("Tesseract OCR execution failed")
        raise OCRExecutionError(f"Tesseract OCR failed: {exc}") from exc
