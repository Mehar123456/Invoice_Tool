"""Tests for ChromaDB persistence, metadata filtering, hybrid retrieval, and RAG citations."""

from pathlib import Path

from document_processing.metadata_generator import generate_document_chunks
from document_processing.text_splitter import TextChunkSlice
from rag.rag_chain import INSUFFICIENT_CONTEXT_ANSWER, RagChain
from rag.retriever import HybridRetriever
from tests.conftest import DeterministicFakeEmbedder
from vectorstore.chroma_store import ChromaVectorStore


class _FakeGeminiForRag:
    def answer_rag_question(self, question: str, context_blocks: str) -> str:
        assert "supplier_invoice.pdf" in context_blocks
        return (
            "The invoice total is ₹25,000.\n\n"
            "Source: supplier_invoice.pdf, Page 1."
        )


def test_chromadb_insert_filter_prevent_duplicates_and_rag_citations(tmp_path: Path) -> None:
    embedder = DeterministicFakeEmbedder()
    store = ChromaVectorStore(tmp_path / "chroma")

    inv_chunks = generate_document_chunks(
        document_id="DOC-001",
        file_name="supplier_invoice.pdf",
        document_type="invoice",
        slices=[
            TextChunkSlice(
                chunk_index=0,
                text="Invoice INV-2026-001 from Alpha Tech. Grand total is ₹25,000.",
                page_number=1,
                page_numbers=[1],
                source="pdf_extraction",
            )
        ],
        upload_timestamp="2026-12-07T10:00:00+00:00",
        vendor_name="Alpha Tech",
        invoice_number="INV-2026-001",
    )
    po_chunks = generate_document_chunks(
        document_id="DOC-002",
        file_name="purchase_order.pdf",
        document_type="purchase_order",
        slices=[
            TextChunkSlice(
                chunk_index=0,
                text="Purchase Order PO-9901 for IT Support Services.",
                page_number=2,
                page_numbers=[2],
                source="pdf_extraction",
            )
        ],
        upload_timestamp="2026-12-07T10:05:00+00:00",
        vendor_name="Alpha Tech",
        po_number="PO-9901",
    )

    inserted_1 = store.add_chunks(inv_chunks, embedder.embed_documents([c.text for c in inv_chunks]))
    inserted_dup = store.add_chunks(inv_chunks, embedder.embed_documents([c.text for c in inv_chunks]))
    inserted_2 = store.add_chunks(po_chunks, embedder.embed_documents([c.text for c in po_chunks]))

    assert inserted_1 == 1
    assert inserted_dup == 0  # Prevented duplicate vector insertion
    assert inserted_2 == 1
    assert store.count_chunks() == 2

    # Metadata filter retrieval
    retriever = HybridRetriever(store, embedder, default_top_k=5)
    inv_hits = retriever.retrieve(
        "What is the total amount of invoice INV-2026-001?",
        filters={"document_type": "invoice"},
    )
    assert len(inv_hits) == 1
    assert inv_hits[0]["metadata"]["document_id"] == "DOC-001"
    assert inv_hits[0]["match_type"] in {"metadata_exact", "text_exact"}

    # RAG chain answer with citations
    rag_chain = RagChain(retriever, _FakeGeminiForRag())  # type: ignore[arg-type]
    answer_res = rag_chain.ask(
        "What is the total amount of invoice INV-2026-001?",
        filters={"document_id": "DOC-001"},
    )
    assert answer_res.has_context is True
    assert "₹25,000" in answer_res.answer
    assert "supplier_invoice.pdf, Page 1" in answer_res.citations

    # Empty retrieval / insufficient context returns honest message
    empty_res = rag_chain.ask(
        "What does the policy say?",
        filters={"document_type": "policy"},
    )
    assert empty_res.has_context is False
    assert empty_res.answer == INSUFFICIENT_CONTEXT_ANSWER
