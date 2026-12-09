"""Grounded RAG pipeline connecting retrieval, citation formatting, and Gemini."""

from dataclasses import dataclass, field
import inspect
import re
from typing import Any

from ai.gemini_client import GeminiClient
from rag.citation_formatter import build_rag_context
from rag.memory_checkpointer import InMemoryConversationCheckpointer
from rag.retriever import HybridRetriever

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find sufficient supporting information in the uploaded documents."
)

_CONVERSATIONAL_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|"
    r"who\s+are\s+you|what\s+are\s+you|what\s+is\s+your\s+name|"
    r"what\s+can\s+you\s+do|how\s+can\s+you\s+help|how\s+do\s+you\s+work|"
    r"how\s+are\s+you|thanks|thank\s+you|bye|goodbye|help"
    r")\b",
    re.IGNORECASE,
)

_DOC_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"invoice|invoices|po|purchase\s+order|grn|policy|policies|agreement|contract|"
    r"document|documents|doc|pdf|file|uploaded|vendor|supplier|customer|"
    r"amount|total|subtotal|tax|discount|line\s+item|due\s+date|payment\s+terms|"
    r"duplicate|verify|verification|clause|page"
    r")\b|[A-Z]{2,8}[-/]\d[\w\-/]*",
    re.IGNORECASE,
)


def is_general_question(question: str, filters: dict[str, Any] | None = None) -> bool:
    """Return True when the user's message is conversational or general rather than document-scoped."""
    if _CONVERSATIONAL_RE.search(question):
        return True
    if not filters and not _DOC_KEYWORD_RE.search(question):
        return True
    return False


@dataclass
class RagAnswerResult:
    """Structured result returned by RAG document Q&A."""

    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    has_context: bool = False


class RagChain:
    """Coordinates retrieval, context construction, in-memory checkpoints, and Gemini answering."""

    def __init__(
        self,
        retriever: HybridRetriever,
        gemini_client: GeminiClient,
        checkpointer: InMemoryConversationCheckpointer | None = None,
    ) -> None:
        self.retriever = retriever
        self.gemini_client = gemini_client
        self.checkpointer = checkpointer or InMemoryConversationCheckpointer()

    @staticmethod
    def _accepts_chat_history(fn: Any) -> bool:
        try:
            return "chat_history" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False

    def clear_history(self, thread_id: str = "default") -> None:
        """Clear saved conversation checkpoints for a given thread_id."""
        self.checkpointer.clear_thread(thread_id)

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        thread_id: str = "default",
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

        chat_history = self.checkpointer.format_history(thread_id)

        if is_general_question(cleaned_question, filters=filters) and hasattr(
            self.gemini_client, "answer_general_question"
        ):
            if chat_history and self._accepts_chat_history(self.gemini_client.answer_general_question):
                answer = self.gemini_client.answer_general_question(
                    cleaned_question,
                    chat_history=chat_history,
                )
            else:
                answer = self.gemini_client.answer_general_question(cleaned_question)
            self.checkpointer.append_turn(thread_id, cleaned_question, answer)
            return RagAnswerResult(
                question=cleaned_question,
                answer=answer,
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
            self.checkpointer.append_turn(thread_id, cleaned_question, INSUFFICIENT_CONTEXT_ANSWER)
            return RagAnswerResult(
                question=cleaned_question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                retrieved_chunks=[],
                has_context=False,
            )

        context_text, citations = build_rag_context(chunks)
        if chat_history and self._accepts_chat_history(self.gemini_client.answer_rag_question):
            answer = self.gemini_client.answer_rag_question(
                question=cleaned_question,
                context_blocks=context_text,
                chat_history=chat_history,
            )
        else:
            answer = self.gemini_client.answer_rag_question(
                question=cleaned_question,
                context_blocks=context_text,
            )
        self.checkpointer.append_turn(thread_id, cleaned_question, answer)
        return RagAnswerResult(
            question=cleaned_question,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            has_context=True,
        )
