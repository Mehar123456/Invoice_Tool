"""Hybrid retriever combining semantic similarity, metadata filtering, and exact ID lookup."""

import re
from typing import Any

from ai.embeddings import EmbeddingProvider
from vectorstore.chroma_store import ChromaVectorStore

# Match invoice numbers, PO numbers, and document codes such as INV-2026-001 or PO-4410.
_IDENTIFIER_RE = re.compile(r"\b[A-Z]{2,8}[-/]\d[\w\-/]*\b", re.IGNORECASE)


class HybridRetriever:
    """Retrieves relevant chunks using exact identifier matching + semantic vector search."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedder: EmbeddingProvider,
        default_top_k: int = 5,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.default_top_k = default_top_k

    @staticmethod
    def _extract_identifiers(question: str) -> list[str]:
        return list(dict.fromkeys(_IDENTIFIER_RE.findall(question)))

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant chunks while preserving document ID, file name, and page metadata."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return []

        k = top_k or self.default_top_k
        merged: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Exact identifier lookup via metadata and exact-text match across scoped chunks.
        identifiers = self._extract_identifiers(cleaned_question)
        if identifiers:
            # Check metadata fields (invoice_number / po_number) first.
            for ident in identifiers:
                for meta_field in ("invoice_number", "po_number"):
                    meta_filter = dict(filters or {})
                    meta_filter[meta_field] = ident
                    for item in self.vector_store.get_chunks(filters=meta_filter, limit=k):
                        if item["id"] not in seen_ids:
                            seen_ids.add(item["id"])
                            item["score"] = 1.0
                            item["match_type"] = "metadata_exact"
                            merged.append(item)

            # Also check exact substring inside scoped stored chunk texts.
            scoped_chunks = self.vector_store.get_chunks(filters=filters)
            lowered_idents = [ident.lower() for ident in identifiers]
            for item in scoped_chunks:
                if item["id"] in seen_ids:
                    continue
                lowered_text = item.get("text", "").lower()
                if any(ident in lowered_text for ident in lowered_idents):
                    seen_ids.add(item["id"])
                    item["score"] = 0.99
                    item["match_type"] = "text_exact"
                    merged.append(item)

        # 2. Semantic vector retrieval via ChromaDB.
        query_vector = self.embedder.embed_query(cleaned_question)
        semantic_hits = self.vector_store.query(
            query_vector,
            top_k=k,
            filters=filters,
        )
        for hit in semantic_hits:
            if hit["id"] not in seen_ids:
                seen_ids.add(hit["id"])
                merged.append(hit)

        return merged[:k]
