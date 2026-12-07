"""Grounded RAG pipeline connecting retrieval, citation formatting, and Gemini."""

from dataclasses import dataclass, field
from typing import Any

from ai.gemini_client import GeminiClient
from rag.citation_formatter import build_rag_context
from rag.retriever import HybridRetriever

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find sufficient supporting information in the uploaded documents."
)


@dataclass
class RagAnswerResult:
    """Structured result returned by RAG document Q&A."""

    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    has_context: bool = False


class RagChain:
    """Coordinates retrieval, context construction, and grounded Gemini answering."""

    def __init__(self, retriever: HybridRetriever, gemini_client: GeminiClient) -> None:
        self.retriever = retriever
        self.gemini_client = gemini_client

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> RagAnswerResult:
        """Retrieve relevant chunks and generate a cited answer without hallucinating."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return RagAnswerResult(
                question=question,
                answer="Please enter a question about your uploaded documents.",
                citations=[],
                retrieved_chunks=[],
                has_context=False,
            )

        chunks = self.retriever.retrieve(
            cleaned_question,
            top_k=top_k,
            filters=filters,
        )
        if not chunks:
            return RagAnswerResult(
                question=cleaned_question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                retrieved_chunks=[],
                has_context=False,
            )

        context_text, citations = build_rag_context(chunks)
        answer = self.gemini_client.answer_rag_question(
            question=cleaned_question,
            context_blocks=context_text,
        )
        return RagAnswerResult(
            question=cleaned_question,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            has_context=True,
        )
