"""Shared test helpers and deterministic fake embedder/Gemini doubles."""

import hashlib
import io

import pymupdf
from PIL import Image, ImageDraw


def make_digital_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a multi-page digital PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for page_text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 60), page_text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def make_scanned_pdf_bytes(text_lines: list[str]) -> bytes:
    """Build a PDF containing only a rasterized image (no extractable digital text)."""
    img = Image.new("RGB", (900, 350), color="white")
    draw = ImageDraw.Draw(img)
    y = 30
    for line in text_lines:
        draw.text((30, y), line, fill="black")
        y += 40
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(50, 50, 550, 300), stream=buf.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


class DeterministicFakeEmbedder:
    """Lightweight offline embedder for fast deterministic vector tests."""

    DIM = 32

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        tokens = [tok.strip(".,:;!?()[]{}\"'").lower() for tok in text.split() if tok.strip()]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % self.DIM
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)
