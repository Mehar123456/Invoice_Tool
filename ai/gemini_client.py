"""Reusable Gemini API client with structured Pydantic validation and error handling."""

import json
import logging
import re
import time
from functools import lru_cache
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from ai.prompts import (
    CLASSIFICATION_SYSTEM_PROMPT,
    GENERAL_CHAT_SYSTEM_PROMPT,
    INVOICE_EXTRACTION_SYSTEM_PROMPT,
    MISSING_INFO_SYSTEM_PROMPT,
    RAG_SYSTEM_PROMPT,
)
from config.settings import Settings
from core.exceptions import (
    GeminiClientError,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiResponseParseError,
)
from schemas.document import DocumentType
from schemas.invoice import GeminiInvoiceExtractionPayload

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

_VALID_DOC_TYPES: set[str] = {
    "invoice",
    "purchase_order",
    "grn",
    "policy",
    "agreement",
    "supporting",
}


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class GeminiClient:
    """Single reusable wrapper around the Google GenAI SDK."""

    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = (model_name or "").strip()
        self._client: genai.Client | None = None

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Gemini API key and model name are configured."""
        return bool(
            self.api_key
            and self.api_key not in {"your_gemini_api_key", "your-gemini-api-key-here"}
            and self.model_name
        )

    def _get_sdk_client(self) -> genai.Client:
        if not self.is_configured():
            raise GeminiConfigurationError(
                "Gemini API key is missing or still set to a placeholder in .env."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_with_retry(self, fn):
        max_attempts = 2
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except genai_errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                message = str(exc)
                if status_code == 429 or "RESOURCE_EXHAUSTED" in message or "quota" in message.lower():
                    if attempt < max_attempts:
                        time.sleep(1.5)
                        continue
                    raise GeminiRateLimitError(
                        "Gemini API rate limit or quota exceeded. Please wait briefly and try again."
                    ) from exc
                if status_code in {401, 403}:
                    raise GeminiConfigurationError(
                        "Gemini API authentication failed. Please verify GEMINI_API_KEY in .env."
                    ) from exc
                raise GeminiClientError(f"Gemini API error ({status_code}): {message}") from exc
            except TimeoutError as exc:
                last_exc = exc
                if attempt < max_attempts:
                    continue
                raise GeminiClientError("Gemini API request timed out.") from exc
            except GeminiClientError:
                raise
            except Exception as exc:
                raise GeminiClientError(f"Unexpected Gemini client error: {exc}") from exc
        raise GeminiClientError(f"Gemini request failed: {last_exc}")

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
    ) -> str:
        """Generate a plain-text response from Gemini."""
        client = self._get_sdk_client()

        def _invoke():
            return client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )

        response = self._call_with_retry(_invoke)
        text = getattr(response, "text", None)
        if not text:
            raise GeminiResponseParseError("Gemini returned an empty text response.")
        return text.strip()

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
    ) -> TModel:
        """Generate structured JSON from Gemini and validate with Pydantic."""
        client = self._get_sdk_client()

        def _invoke():
            return client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )

        response = self._call_with_retry(_invoke)
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise GeminiResponseParseError("Gemini returned an empty structured response.")

        cleaned = _strip_json_fences(raw_text)
        try:
            return response_schema.model_validate_json(cleaned)
        except ValidationError as exc:
            logger.warning("Gemini structured output failed Pydantic validation: %s", exc)
            raise GeminiResponseParseError(
                f"Gemini returned JSON that failed schema validation: {exc}"
            ) from exc

    def classify_document(self, text_sample: str, file_name: str) -> DocumentType:
        """Classify a document into one of the supported InvoiceGuard document types."""
        user_prompt = (
            f"File name: {file_name}\n\n"
            f"Document excerpt:\n{text_sample[:3000]}"
        )
        raw_label = self.generate_text(
            system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=32,
        )
        normalized = raw_label.strip().lower().replace(" ", "_")
        if normalized in _VALID_DOC_TYPES:
            return normalized  # type: ignore[return-value]
        return "supporting"

    def extract_invoice_data(
        self,
        document_text: str,
        file_name: str,
    ) -> GeminiInvoiceExtractionPayload:
        """Extract structured invoice or purchase-order fields and line items."""
        user_prompt = (
            f"Document file name: {file_name}\n\n"
            f"Page-annotated document text:\n{document_text}"
        )
        return self.generate_structured(
            system_prompt=INVOICE_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=GeminiInvoiceExtractionPayload,
            temperature=0.0,
            max_output_tokens=4096,
        )

    def answer_rag_question(
        self,
        question: str,
        context_blocks: str,
        chat_history: str = "",
    ) -> str:
        """Answer a user question grounded exclusively in retrieved context chunks."""
        history_section = (
            f"Previous conversation:\n{chat_history}\n\n" if chat_history.strip() else ""
        )
        user_prompt = (
            f"{history_section}"
            f"Retrieved document context:\n{context_blocks}\n\n"
            f"User question: {question}"
        )
        return self.generate_text(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
            max_output_tokens=1500,
        )

    def answer_general_question(self, question: str, chat_history: str = "") -> str:
        """Answer a general or conversational question without requiring document context."""
        history_section = (
            f"Previous conversation:\n{chat_history}\n\n" if chat_history.strip() else ""
        )
        user_prompt = f"{history_section}User question: {question}" if history_section else question
        return self.generate_text(
            system_prompt=GENERAL_CHAT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
            max_output_tokens=1024,
        )

    def identify_missing_info(self, extracted_json: str) -> list[str]:
        """Ask Gemini to highlight additional missing accounting context if needed."""
        raw = self.generate_text(
            system_prompt=MISSING_INFO_SYSTEM_PROMPT,
            user_prompt=extracted_json,
            temperature=0.0,
            max_output_tokens=512,
        )
        cleaned = _strip_json_fences(raw)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
        return []


@lru_cache
def get_gemini_client_cached(api_key: str, model_name: str) -> GeminiClient:
    """Return a cached reusable GeminiClient instance per key/model pair."""
    return GeminiClient(api_key=api_key, model_name=model_name)


def get_gemini_client(settings: Settings) -> GeminiClient:
    """Return the shared GeminiClient configured from Settings."""
    return get_gemini_client_cached(settings.gemini_api_key, settings.gemini_model)
