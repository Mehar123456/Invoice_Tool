"""Document ingestion, JSON registry persistence, and processing orchestration."""

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import uuid

from ai.embeddings import EmbeddingProvider
from ai.gemini_client import GeminiClient
from config.settings import Settings, ensure_storage_directories
from core.exceptions import (
    DocumentValidationError,
    DuplicateDocumentError,
    InvoiceGuardError,
)
from schemas.document import (
    DocumentExtractionContent,
    DocumentRecord,
    DocumentType,
)
from vectorstore.chroma_store import ChromaVectorStore

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_document_filename(raw_filename: str | None) -> str:
    """Strip directory traversal components and control characters from any filename."""
    if not raw_filename:
        raise DocumentValidationError("No filename was provided.")
    name = PureWindowsPath(PurePosixPath(raw_filename).name).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name or name in {".", ".."}:
        raise DocumentValidationError("Invalid filename.")
    return name[:200]


def sanitize_pdf_filename(raw_filename: str | None) -> str:
    """Strip directory traversal components and control characters from a PDF filename."""
    name = sanitize_document_filename(raw_filename)
    if Path(name).suffix.lower() != ".pdf":
        raise DocumentValidationError(
            f"Unsupported file '{name}'. Only PDF files (.pdf) are accepted."
        )
    return name


def validate_pdf_bytes(file_bytes: bytes, max_size_bytes: int) -> None:
    """Validate non-empty, size-bounded PDF content."""
    if not file_bytes:
        raise DocumentValidationError("Uploaded PDF file is empty (0 bytes).")
    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise DocumentValidationError(
            f"File exceeds the maximum allowed size of {max_mb} MB."
        )
    if not file_bytes[:32].startswith(b"%PDF-"):
        raise DocumentValidationError(
            "Invalid PDF content: file does not begin with a %PDF- header."
        )


def validate_document_bytes(file_name: str, file_bytes: bytes, max_size_bytes: int) -> None:
    """Validate non-empty, size-bounded document content for any supported format."""
    if not file_bytes:
        raise DocumentValidationError("Uploaded file is empty (0 bytes).")
    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise DocumentValidationError(
            f"File exceeds the maximum allowed size of {max_mb} MB."
        )
    if Path(file_name).suffix.lower() == ".pdf" and not file_bytes[:32].startswith(b"%PDF-"):
        raise DocumentValidationError(
            "Invalid PDF content: file does not begin with a %PDF- header."
        )


def heuristic_classify_document(text: str, file_name: str) -> DocumentType:
    """Fallback deterministic document classifier when Gemini is unavailable."""
    combined = f"{file_name}\n{text[:2500]}".lower()
    if "purchase order" in combined or re.search(r"\bpo[-\s#:]+\d", combined):
        if "invoice" not in file_name.lower() and "tax invoice" not in combined:
            return "purchase_order"
    if "goods receipt" in combined or "grn" in combined:
        return "grn"
    if "procurement policy" in combined or "purchasing policy" in combined:
        return "policy"
    if "agreement" in combined or "contract" in combined:
        return "agreement"
    if "invoice" in combined or "amount due" in combined or "subtotal" in combined:
        return "invoice"
    return "supporting"


class DocumentService:
    """Coordinates PDF upload, extraction, cleaning, chunking, embedding, and ChromaDB indexing."""

    def __init__(
        self,
        settings: Settings,
        vector_store: ChromaVectorStore,
        embedder: EmbeddingProvider,
        gemini_client: GeminiClient | None = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.embedder = embedder
        self.gemini_client = gemini_client
        ensure_storage_directories(self.settings)

    def _load_registry(self) -> list[DocumentRecord]:
        path = self.settings.registry_file_path
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [DocumentRecord.model_validate(item) for item in raw]
        except Exception as exc:
            logger.error("Failed to read document registry %s: %s", path, exc)
        return []

    def _save_registry(self, records: list[DocumentRecord]) -> None:
        path = self.settings.registry_file_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [record.model_dump(mode="json") for record in records]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _generate_document_id(self, records: list[DocumentRecord]) -> str:
        existing_nums: list[int] = []
        for rec in records:
            match = re.match(r"^DOC-(\d+)$", rec.document_id)
            if match:
                existing_nums.append(int(match.group(1)))
        next_num = (max(existing_nums) + 1) if existing_nums else 1
        return f"DOC-{next_num:03d}"

    def _extracted_content_path(self, document_id: str) -> Path:
        return self.settings.extracted_dir_path / f"{document_id}_content.json"

    def list_documents(self, document_type: str | None = None) -> list[DocumentRecord]:
        """Return registered documents ordered newest first."""
        records = self._load_registry()
        if document_type:
            records = [r for r in records if r.document_type == document_type]
        records.sort(key=lambda r: r.upload_timestamp, reverse=True)
        return records

    def get_document(self, document_id: str) -> DocumentRecord | None:
        """Fetch a single DocumentRecord by ID."""
        for rec in self._load_registry():
            if rec.document_id == document_id:
                return rec
        return None

    def get_document_content(self, document_id: str) -> DocumentExtractionContent | None:
        """Load persisted extracted text, pages, and chunks for a document."""
        path = self._extracted_content_path(document_id)
        if not path.is_file():
            return None
        return DocumentExtractionContent.model_validate_json(path.read_text(encoding="utf-8"))

    def update_document_record(
        self,
        document_id: str,
        *,
        vendor_name: str | None = None,
        invoice_number: str | None = None,
        po_number: str | None = None,
    ) -> DocumentRecord | None:
        """Update extracted business metadata on a stored DocumentRecord."""
        records = self._load_registry()
        updated: DocumentRecord | None = None
        for idx, rec in enumerate(records):
            if rec.document_id == document_id:
                if vendor_name is not None:
                    rec.vendor_name = vendor_name
                if invoice_number is not None:
                    rec.invoice_number = invoice_number
                if po_number is not None:
                    rec.po_number = po_number
                rec.updated_timestamp = _utc_now_iso()
                records[idx] = rec
                updated = rec
                break
        if updated is not None:
            self._save_registry(records)
        return updated

    def _upsert_registry_record(self, record: DocumentRecord) -> None:
        records = self._load_registry()
        for idx, existing in enumerate(records):
            if existing.document_id == record.document_id:
                records[idx] = record
                self._save_registry(records)
                return
        records.append(record)
        self._save_registry(records)

    def ingest_pdf_bytes(
        self,
        *,
        file_name: str,
        file_bytes: bytes,
        document_type: DocumentType | str = "auto",
        allow_duplicate_upload: bool = False,
        progress_callback=None,
    ) -> DocumentRecord:
        """Run the complete upload -> extract -> clean -> chunk -> embed -> index pipeline for PDFs."""
        clean_name = sanitize_pdf_filename(file_name)
        validate_pdf_bytes(file_bytes, self.settings.max_file_size_bytes)
        return self._ingest_validated_bytes(
            clean_name=clean_name,
            file_bytes=file_bytes,
            document_type=document_type,
            allow_duplicate_upload=allow_duplicate_upload,
            progress_callback=progress_callback,
        )

    def ingest_document_bytes(
        self,
        *,
        file_name: str,
        file_bytes: bytes,
        document_type: DocumentType | str = "auto",
        allow_duplicate_upload: bool = False,
        progress_callback=None,
    ) -> DocumentRecord:
        """Run the complete ingestion pipeline for any supported document format."""
        clean_name = sanitize_document_filename(file_name)
        validate_document_bytes(clean_name, file_bytes, self.settings.max_file_size_bytes)
        return self._ingest_validated_bytes(
            clean_name=clean_name,
            file_bytes=file_bytes,
            document_type=document_type,
            allow_duplicate_upload=allow_duplicate_upload,
            progress_callback=progress_callback,
        )

    def _ingest_validated_bytes(
        self,
        *,
        clean_name: str,
        file_bytes: bytes,
        document_type: DocumentType | str = "auto",
        allow_duplicate_upload: bool = False,
        progress_callback=None,
    ) -> DocumentRecord:
        """Persist validated upload bytes and execute the extraction/indexing pipeline."""
        sha256_hash = hashlib.sha256(file_bytes).hexdigest()

        records = self._load_registry()
        if not allow_duplicate_upload:
            for existing in records:
                if (
                    existing.sha256_hash == sha256_hash
                    and existing.processing_status != "Failed"
                ):
                    raise DuplicateDocumentError(
                        f"Duplicate ingestion prevented: '{clean_name}' matches already-ingested "
                        f"document {existing.document_id} ({existing.file_name}).",
                        existing_document_id=existing.document_id,
                        existing_file_name=existing.file_name,
                    )

        document_id = self._generate_document_id(records)
        ext = Path(clean_name).suffix.lower()
        stored_filename = f"{document_id}_{uuid.uuid4().hex[:8]}{ext}"
        upload_root = self.settings.upload_dir_path.resolve()
        dest_path = (upload_root / stored_filename).resolve()
        if dest_path.parent != upload_root:
            raise DocumentValidationError("Unsafe upload path rejected.")

        dest_path.write_bytes(file_bytes)
        now = _utc_now_iso()
        initial_type: DocumentType = (
            "supporting" if document_type == "auto" else document_type  # type: ignore[assignment]
        )

        record = DocumentRecord(
            document_id=document_id,
            file_name=clean_name,
            stored_filename=stored_filename,
            file_path=str(dest_path),
            file_size=len(file_bytes),
            sha256_hash=sha256_hash,
            document_type=initial_type,
            processing_status="Uploaded",
            upload_timestamp=now,
            updated_timestamp=now,
        )
        self._upsert_registry_record(record)
        if progress_callback:
            progress_callback("Uploaded", f"Saved {clean_name} as {document_id}.")

        return self._run_processing_pipeline(
            record=record,
            auto_classify=(document_type == "auto"),
            progress_callback=progress_callback,
        )

    def _run_processing_pipeline(
        self,
        *,
        record: DocumentRecord,
        auto_classify: bool = False,
        progress_callback=None,
    ) -> DocumentRecord:
        """Execute Extracting -> Cleaning -> Chunking -> Embedding -> Indexed with rollback safety."""
        pdf_path = Path(record.file_path)

        def _set_status(status_name: str, msg: str) -> None:
            record.processing_status = status_name  # type: ignore[assignment]
            record.updated_timestamp = _utc_now_iso()
            self._upsert_registry_record(record)
            if progress_callback:
                progress_callback(status_name, msg)

        try:
            _set_status("Extracting", f"Extracting text from {record.file_name}...")
            # Process extraction & cleaning first so we can classify before building chunk metadata.
            from document_processing.multi_format_extractor import extract_document_pages
            from document_processing.text_splitter import split_pages_into_chunks
            from document_processing.metadata_generator import generate_document_chunks

            pages, warnings = extract_document_pages(
                pdf_path,
                max_pages=self.settings.max_pdf_pages,
                min_digital_chars=self.settings.min_digital_text_chars_per_page,
                ocr_dpi=self.settings.ocr_dpi,
                tesseract_cmd=self.settings.tesseract_cmd,
            )

            _set_status("Cleaning", f"Cleaning {len(pages)} extracted page(s)...")
            raw_sections = []
            cleaned_sections = []
            sources_used: list[str] = []
            for page in pages:
                raw_sections.append(
                    f"--- Page {page.page_number} ({page.extraction_method}) ---\n{page.raw_text}"
                )
                body = page.cleaned_text if page.cleaned_text else "[No readable text extracted]"
                cleaned_sections.append(
                    f"--- Page {page.page_number} ({page.extraction_method}) ---\n{body}"
                )
                if page.extraction_method not in sources_used and page.extraction_method != "empty":
                    sources_used.append(page.extraction_method)

            raw_full_text = "\n\n".join(raw_sections)
            cleaned_full_text = "\n\n".join(cleaned_sections)

            if not any(page.cleaned_text.strip() for page in pages):
                raise InvoiceGuardError(
                    "No readable text could be extracted from the uploaded PDF."
                )

            if auto_classify:
                if self.gemini_client and self.gemini_client.is_configured():
                    try:
                        record.document_type = self.gemini_client.classify_document(
                            cleaned_full_text,
                            record.file_name,
                        )
                    except Exception as exc:
                        logger.warning("Gemini classification failed, using heuristic: %s", exc)
                        record.document_type = heuristic_classify_document(
                            cleaned_full_text,
                            record.file_name,
                        )
                else:
                    record.document_type = heuristic_classify_document(
                        cleaned_full_text,
                        record.file_name,
                    )

            _set_status("Chunking", "Splitting text into page-aware chunks...")
            slices = split_pages_into_chunks(
                pages,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            chunks = generate_document_chunks(
                document_id=record.document_id,
                file_name=record.file_name,
                document_type=record.document_type,
                slices=slices,
                upload_timestamp=record.upload_timestamp,
                vendor_name=record.vendor_name,
                invoice_number=record.invoice_number,
                po_number=record.po_number,
            )
            if not chunks:
                raise InvoiceGuardError("Document produced zero non-empty text chunks.")

            _set_status("Embedding", f"Generating embeddings for {len(chunks)} chunk(s)...")
            embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])

            # Ensure clean idempotency before inserting into ChromaDB.
            self.vector_store.delete_document(record.document_id)
            stored_count = self.vector_store.add_chunks(
                chunks,
                embeddings,
                skip_if_exists=False,
            )

            content = DocumentExtractionContent(
                document_id=record.document_id,
                file_name=record.file_name,
                document_type=record.document_type,
                page_count=len(pages),
                pages=pages,
                raw_full_text=raw_full_text,
                cleaned_full_text=cleaned_full_text,
                chunks=chunks,
            )
            self._extracted_content_path(record.document_id).write_text(
                content.model_dump_json(indent=2),
                encoding="utf-8",
            )

            record.page_count = len(pages)
            record.chunk_count = stored_count
            record.ocr_used = any(page.ocr_used for page in pages)
            record.extraction_sources = sources_used
            record.warnings = warnings
            record.error_message = None
            _set_status("Indexed", f"Indexed {stored_count} chunk(s) into ChromaDB.")
            return record

        except Exception as exc:
            logger.warning("Ingestion failed for %s: %s", record.document_id, exc)
            # Clean up any partial vectors so no orphaned chunks remain.
            try:
                self.vector_store.delete_document(record.document_id)
            except Exception:
                pass
            record.error_message = str(exc)
            record.processing_status = "Failed"
            record.updated_timestamp = _utc_now_iso()
            self._upsert_registry_record(record)
            if progress_callback:
                progress_callback("Failed", str(exc))
            return record

    def reprocess_document(self, document_id: str, progress_callback=None) -> DocumentRecord:
        """Safely reprocess an existing uploaded document without creating duplicate vectors."""
        record = self.get_document(document_id)
        if record is None:
            raise DocumentValidationError(f"Document {document_id} was not found.")
        if not Path(record.file_path).is_file():
            raise DocumentValidationError(
                f"Original PDF file for {document_id} is missing from storage."
            )
        self.vector_store.delete_document(document_id)
        record.error_message = None
        record.warnings = []
        record.chunk_count = 0
        return self._run_processing_pipeline(
            record=record,
            auto_classify=False,
            progress_callback=progress_callback,
        )

    def delete_document(self, document_id: str) -> bool:
        """Delete document from ChromaDB, extracted JSONs, upload storage, and registry."""
        records = self._load_registry()
        target = next((r for r in records if r.document_id == document_id), None)
        if target is None:
            return False

        self.vector_store.delete_document(document_id)

        for path in (
            Path(target.file_path),
            self._extracted_content_path(document_id),
            self.settings.extracted_dir_path / f"{document_id}_invoice.json",
            self.settings.report_dir_path / f"{document_id}_report.json",
        ):
            if path.is_file():
                path.unlink(missing_ok=True)

        remaining = [r for r in records if r.document_id != document_id]
        self._save_registry(remaining)
        return True

    def clear_all_documents(self) -> int:
        """Delete all documents, extracted JSONs, verification reports, and ChromaDB chunks."""
        records = self._load_registry()
        count = len(records)
        for rec in records:
            for path in (
                Path(rec.file_path),
                self._extracted_content_path(rec.document_id),
                self.settings.extracted_dir_path / f"{rec.document_id}_invoice.json",
                self.settings.report_dir_path / f"{rec.document_id}_report.json",
            ):
                if path.is_file():
                    path.unlink(missing_ok=True)
        self.vector_store.reset_collection()
        self._save_registry([])
        return count

    def rebuild_vector_store(self) -> int:
        """Rebuild the entire ChromaDB collection from persisted extracted chunk JSONs."""
        self.vector_store.reset_collection()
        total_chunks = 0
        for rec in self._load_registry():
            if rec.processing_status != "Indexed":
                continue
            content = self.get_document_content(rec.document_id)
            if not content or not content.chunks:
                continue
            embeddings = self.embedder.embed_documents([c.text for c in content.chunks])
            total_chunks += self.vector_store.add_chunks(
                content.chunks,
                embeddings,
                skip_if_exists=False,
            )
        return total_chunks
