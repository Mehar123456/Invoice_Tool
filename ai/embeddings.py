"""Embedding providers: local SentenceTransformer or low-memory Gemini API embeddings."""

import hashlib
import logging
import math
import re
import threading
from typing import Protocol

from core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, object] = {}


def _hash_embed(text: str, dim: int = 384) -> list[float]:
    """Lightweight deterministic fallback embedding requiring zero external models."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+", text.lower()) or [text.lower()]
    for tok in tokens:
        idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers (supports real and test doubles)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class GeminiEmbeddings:
    """Low-memory Gemini API embedding provider with lightweight fallback."""

    def __init__(self, api_key: str, model_name: str = "gemini-embedding-001") -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
        self._client = None

    def _get_client(self):
        if not self.api_key or self.api_key in {"your_gemini_api_key", "your-gemini-api-key-here"}:
            return None
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        if client is None:
            return [_hash_embed(t) for t in texts]
        try:
            resp = client.models.embed_content(model=self.model_name, contents=texts)
            embeddings = getattr(resp, "embeddings", None) or []
            if len(embeddings) == len(texts):
                return [list(e.values) for e in embeddings]
        except Exception as exc:
            logger.warning("Gemini embed_documents failed (%s); using lightweight fallback.", exc)
        return [_hash_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("Cannot generate embedding for an empty query.")
        client = self._get_client()
        if client is None:
            return _hash_embed(text)
        try:
            resp = client.models.embed_content(model=self.model_name, contents=text)
            embeddings = getattr(resp, "embeddings", None) or []
            if embeddings:
                return list(embeddings[0].values)
        except Exception as exc:
            logger.warning("Gemini embed_query failed (%s); using lightweight fallback.", exc)
        return _hash_embed(text)


class SentenceTransformerEmbeddings:
    """Reusable SentenceTransformer embedding wrapper (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name

    def _get_model(self):
        with _MODEL_LOCK:
            if self.model_name not in _MODEL_CACHE:
                try:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model: %s", self.model_name)
                    _MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name)
                except Exception as exc:
                    raise EmbeddingError(
                        f"Failed to load embedding model '{self.model_name}': {exc}"
                    ) from exc
            return _MODEL_CACHE[self.model_name]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized float embeddings for a list of document chunks."""
        if not texts:
            return []
        try:
            model = self._get_model()
            vectors = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [vec.tolist() for vec in vectors]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode document chunks: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a user query."""
        if not text.strip():
            raise EmbeddingError("Cannot generate embedding for an empty query.")
        try:
            model = self._get_model()
            vector = model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vector.tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode query: {exc}") from exc
