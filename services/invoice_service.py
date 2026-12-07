"""Structured invoice extraction service coordinating Gemini and metadata sync."""

import logging

from ai.gemini_client import GeminiClient
from ai.llm_extractor import (
    extract_invoice_structured,
    load_saved_invoice_extraction,
)
from config.settings import Settings
from core.exceptions import ExtractionError
from schemas.invoice import ExtractedInvoiceData
from services.document_service import DocumentService
from vectorstore.chroma_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class InvoiceService:
    """Handles structured extraction and metadata enrichment in registry and ChromaDB."""

    def __init__(
        self,
        settings: Settings,
        document_service: DocumentService,
        vector_store: ChromaVectorStore,
        gemini_client: GeminiClient,
    ) -> None:
        self.settings = settings
        self.document_service = document_service
        self.vector_store = vector_store
        self.gemini_client = gemini_client

    def get_saved_extraction(self, document_id: str) -> ExtractedInvoiceData | None:
        """Load cached structured extraction JSON if available."""
        return load_saved_invoice_extraction(document_id, self.settings)

    def extract_document(
        self,
        document_id: str,
        *,
        force_reextract: bool = False,
    ) -> ExtractedInvoiceData:
        """Extract structured invoice/PO JSON and sync discovered metadata to ChromaDB."""
        doc_record = self.document_service.get_document(document_id)
        if doc_record is None:
            raise ExtractionError(f"Document {document_id} was not found.")

        content = self.document_service.get_document_content(document_id)
        if content is None:
            raise ExtractionError(
                f"Document {document_id} has not been extracted/indexed yet."
            )

        extracted = extract_invoice_structured(
            document_content=content,
            gemini_client=self.gemini_client,
            settings=self.settings,
            force_reextract=force_reextract,
        )

        # Sync discovered vendor_name, invoice_number, and PO number to registry & Chroma metadata.
        self.document_service.update_document_record(
            document_id,
            vendor_name=extracted.vendor_name,
            invoice_number=extracted.invoice_number,
            po_number=extracted.purchase_order_number,
        )
        self.vector_store.update_document_metadata(
            document_id,
            {
                "vendor_name": extracted.vendor_name,
                "invoice_number": extracted.invoice_number,
                "po_number": extracted.purchase_order_number,
            },
        )
        return extracted

    def list_extracted_invoices(self) -> list[ExtractedInvoiceData]:
        """Return all saved structured invoice extractions."""
        results: list[ExtractedInvoiceData] = []
        for rec in self.document_service.list_documents():
            saved = self.get_saved_extraction(rec.document_id)
            if saved is not None:
                results.append(saved)
        return results
