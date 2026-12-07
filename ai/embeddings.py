"""Local SentenceTransformer embedding generator with model caching."""

import logging
import threading
from typing import Protocol

from core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, object] = {}


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers (supports real and test doubles)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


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
