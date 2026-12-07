"""Persistent ChromaDB vector store for document chunks and metadata filtering."""

import logging
from pathlib import Path
from typing import Any

import chromadb

from core.exceptions import VectorStoreError
from document_processing.metadata_generator import sanitize_metadata_for_chroma
from schemas.document import DocumentChunk

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Manages persistent ChromaDB storage, filtered retrieval, updates, and deletions."""

    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str = "invoiceguard_documents",
    ) -> None:
        self.persist_directory = str(Path(persist_directory))
        self.collection_name = collection_name
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        try:
            self._client = chromadb.PersistentClient(path=self.persist_directory)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB: {exc}") from exc

    @staticmethod
    def _build_where_filter(filters: dict[str, Any] | None) -> dict[str, Any] | None:
        if not filters:
            return None
        active = [
            {key: value}
            for key, value in filters.items()
            if value is not None and value != ""
        ]
        if not active:
            return None
        if len(active) == 1:
            return active[0]
        return {"$and": active}

    def has_document(self, document_id: str) -> bool:
        """Return True if any chunk for document_id is already stored."""
        try:
            result = self._collection.get(
                where={"document_id": document_id},
                limit=1,
                include=[],
            )
            return bool(result.get("ids"))
        except Exception as exc:
            raise VectorStoreError(f"Failed to check document in ChromaDB: {exc}") from exc

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        *,
        skip_if_exists: bool = True,
    ) -> int:
        """Persist document chunks and embeddings, preventing duplicate vector insertion."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk count does not match embedding vector count.")

        document_id = chunks[0].metadata.get("document_id")
        if skip_if_exists and document_id and self.has_document(str(document_id)):
            logger.info("Document %s already indexed in ChromaDB; skipping duplicate insert.", document_id)
            return 0

        ids = [chunk.id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [sanitize_metadata_for_chroma(chunk.metadata) for chunk in chunks]

        try:
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Failed to store chunks in ChromaDB: {exc}") from exc

    def query(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k semantically similar chunks with optional metadata filters."""
        where = self._build_where_filter(filters)
        total = self.count_chunks(filters=filters)
        if total == 0:
            return []

        n_results = min(max(1, top_k), total)
        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        items: list[dict[str, Any]] = []
        for idx, chunk_id in enumerate(ids):
            distance = float(dists[idx]) if idx < len(dists) else 1.0
            items.append(
                {
                    "id": chunk_id,
                    "text": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                    "distance": distance,
                    "score": max(0.0, 1.0 - distance),
                    "match_type": "semantic",
                }
            )
        return items

    def get_chunks(
        self,
        *,
        filters: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch stored chunks matching metadata filters without requiring an embedding."""
        where = self._build_where_filter(filters)
        try:
            kwargs: dict[str, Any] = {
                "where": where,
                "include": ["documents", "metadatas"],
            }
            if limit is not None:
                kwargs["limit"] = limit
            result = self._collection.get(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB get failed: {exc}") from exc

        ids = result.get("ids") or []
        docs = result.get("documents") or []
        metas = result.get("metadatas") or []

        items: list[dict[str, Any]] = []
        for idx, chunk_id in enumerate(ids):
            items.append(
                {
                    "id": chunk_id,
                    "text": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                }
            )
        items.sort(key=lambda item: (item["metadata"].get("document_id", ""), item["metadata"].get("chunk_index", 0)))
        return items

    def update_document_metadata(
        self,
        document_id: str,
        metadata_updates: dict[str, Any],
    ) -> int:
        """Update metadata fields (e.g., vendor_name, invoice_number, po_number) on stored chunks."""
        clean_updates = sanitize_metadata_for_chroma(metadata_updates)
        if not clean_updates:
            return 0

        existing = self.get_chunks(filters={"document_id": document_id})
        if not existing:
            return 0

        ids = [item["id"] for item in existing]
        updated_metas = []
        for item in existing:
            merged = dict(item["metadata"])
            merged.update(clean_updates)
            updated_metas.append(sanitize_metadata_for_chroma(merged))

        try:
            self._collection.update(ids=ids, metadatas=updated_metas)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Failed to update metadata in ChromaDB: {exc}") from exc

    def delete_document(self, document_id: str) -> int:
        """Delete all stored chunks belonging to document_id."""
        existing = self.get_chunks(filters={"document_id": document_id})
        if not existing:
            return 0
        try:
            self._collection.delete(where={"document_id": document_id})
            return len(existing)
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete document chunks from ChromaDB: {exc}") from exc

    def count_chunks(self, filters: dict[str, Any] | None = None) -> int:
        """Return count of chunks matching optional filters."""
        where = self._build_where_filter(filters)
        try:
            if where is None:
                return int(self._collection.count())
            res = self._collection.get(where=where, include=[])
            return len(res.get("ids") or [])
        except Exception as exc:
            raise VectorStoreError(f"Failed to count chunks in ChromaDB: {exc}") from exc

    def reset_collection(self) -> None:
        """Drop and recreate the ChromaDB collection for full rebuilds."""
        try:
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to reset ChromaDB collection: {exc}") from exc
