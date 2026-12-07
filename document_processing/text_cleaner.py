"""Text cleaning and normalization that preserves financial numbers, symbols, and IDs."""

import re

# Collapse runs of 4+ identical decorative symbols (e.g., ===== or ----- or .....) safely.
_DECORATIVE_RUN_RE = re.compile(r"([=\-_~*#])\1{5,}")


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace and extraction noise while preserving financial data."""
    if not raw_text:
        return ""

    # Remove null bytes and control characters except tab and newline.
    text = raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Shorten long decorative divider lines without touching invoice numbers or amounts.
    text = _DECORATIVE_RUN_RE.sub(lambda m: m.group(1) * 3, text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped_right = line.rstrip()
        # Keep line-item columns readable while collapsing excessive horizontal gaps.
        normalized_line = re.sub(r"[ \t]{4,}", "  ", stripped_right)
        cleaned_lines.append(normalized_line)

    normalized = "\n".join(cleaned_lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def is_text_sufficient(text: str, min_chars: int = 40) -> bool:
    """Return True if a page contains enough non-whitespace text to skip OCR."""
    if not text:
        return False
    non_whitespace = re.sub(r"\s+", "", text)
    return len(non_whitespace) >= min_chars
