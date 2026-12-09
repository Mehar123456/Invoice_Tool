"""InvoiceGuard — FastAPI Backend & HTML/CSS/JS Frontend Entry Point."""

from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import mimetypes
from pathlib import Path
import sys
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.embeddings import GeminiEmbeddings, SentenceTransformerEmbeddings
from ai.gemini_client import GeminiClient, get_gemini_client
from ai.voice_transcriber import transcribe_audio_bytes
from config.settings import Settings, ensure_storage_directories, get_settings
from core.exceptions import (
    DocumentValidationError,
    DuplicateDocumentError,
    GeminiConfigurationError,
    GeminiRateLimitError,
    InvoiceGuardError,
    OCRUnavailableError,
)
from core.logging_config import configure_logging
from rag.memory_checkpointer import InMemoryConversationCheckpointer
from rag.rag_chain import RagChain
from rag.retriever import HybridRetriever
from schemas.document import DocumentRecord, PageExtractionResult
from schemas.invoice import ExtractedInvoiceData
from schemas.verification import VerificationReport
from services.document_service import DocumentService
from services.invoice_service import InvoiceService
from services.report_service import (
    generate_verification_report,
    list_saved_reports,
    load_saved_report,
    render_report_pdf_bytes,
)
from vectorstore.chroma_store import ChromaVectorStore

logger = logging.getLogger(__name__)
FRONTEND_DIR = PROJECT_ROOT / "frontend"


@dataclass
class RuntimeContainer:
    settings: Settings
    embedder: SentenceTransformerEmbeddings
    vector_store: ChromaVectorStore
    gemini_client: GeminiClient
    doc_service: DocumentService
    invoice_service: InvoiceService
    retriever: HybridRetriever
    checkpointer: InMemoryConversationCheckpointer
    rag_chain: RagChain


@lru_cache
def get_runtime() -> RuntimeContainer:
    settings: Settings = get_settings()
    ensure_storage_directories(settings)
    configure_logging(settings.log_level, api_key=settings.gemini_api_key)

    embedder = (
        GeminiEmbeddings(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_embedding_model,
        )
        if settings.embedding_provider.lower() == "gemini"
        else SentenceTransformerEmbeddings(settings.embedding_model)
    )
    vector_store = ChromaVectorStore(persist_directory=settings.chroma_dir_path)
    gemini_client = get_gemini_client(settings)
    doc_service = DocumentService(
        settings=settings,
        vector_store=vector_store,
        embedder=embedder,
        gemini_client=gemini_client,
    )
    invoice_service = InvoiceService(
        settings=settings,
        document_service=doc_service,
        vector_store=vector_store,
        gemini_client=gemini_client,
    )
    retriever = HybridRetriever(
        vector_store=vector_store,
        embedder=embedder,
        default_top_k=settings.retrieval_top_k,
    )
    checkpointer = InMemoryConversationCheckpointer()
    rag_chain = RagChain(
        retriever=retriever,
        gemini_client=gemini_client,
        checkpointer=checkpointer,
    )
    return RuntimeContainer(
        settings=settings,
        embedder=embedder,
        vector_store=vector_store,
        gemini_client=gemini_client,
        doc_service=doc_service,
        invoice_service=invoice_service,
        retriever=retriever,
        checkpointer=checkpointer,
        rag_chain=rag_chain,
    )


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_id: str | None = None
    document_type: str | None = None
    thread_id: str = "invoiceguard_default"
    top_k: int | None = Field(default=None, ge=1, le=20)


class ExtractRequest(BaseModel):
    document_id: str = Field(..., min_length=1)
    force_reextract: bool = False


class VerifyRequest(BaseModel):
    invoice_document_id: str = Field(..., min_length=1)
    po_document_id: str | None = None


class ApiKeyUpdateRequest(BaseModel):
    api_key: str = Field(..., min_length=1)
    model_name: str | None = None


app = FastAPI(title="InvoiceGuard", version="2.0.0")


def resolve_runtime(request: Request) -> RuntimeContainer:
    custom = getattr(request.app.state, "runtime", None)
    return custom if custom is not None else get_runtime()


def _friendly_api_error(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, DuplicateDocumentError):
        return (
            409,
            f"This file was already uploaded as '{exc.existing_file_name}'. "
            "Check My Documents, or enable duplicate uploads to test duplicate detection.",
        )
    if isinstance(exc, DocumentValidationError):
        return 400, str(exc)
    if isinstance(exc, GeminiConfigurationError):
        return (
            503,
            "Automatic document reading is not configured yet. Please add a valid GEMINI_API_KEY in .env.",
        )
    if isinstance(exc, GeminiRateLimitError):
        return 429, "The document reading service is temporarily busy. Please wait a moment and try again."
    if isinstance(exc, OCRUnavailableError):
        return (
            422,
            "This looks like a scanned document or image, but Tesseract OCR is not installed on this system.",
        )
    if isinstance(exc, InvoiceGuardError):
        return 400, str(exc)
    return 500, "Something went wrong while processing your request. Please try again."


@app.exception_handler(InvoiceGuardError)
async def _handle_domain_error(_request: Request, exc: InvoiceGuardError) -> JSONResponse:
    status_code, message = _friendly_api_error(exc)
    return JSONResponse(status_code=status_code, content={"detail": message})


@app.get("/api/health")
async def api_health(rt: RuntimeContainer = Depends(resolve_runtime)) -> dict[str, Any]:
    return {
        "status": "ok",
        "app_name": rt.settings.app_name,
        "api_configured": rt.gemini_client.is_configured(),
        "model_name": rt.gemini_client.model_name,
        "max_file_size_mb": rt.settings.max_file_size_mb,
        "max_pdf_pages": rt.settings.max_pdf_pages,
    }


@app.post("/api/settings/api-key")
async def api_update_api_key(
    payload: ApiKeyUpdateRequest,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    new_key = payload.api_key.strip()
    if not new_key or new_key in {"your_gemini_api_key", "your-gemini-api-key-here"}:
        raise HTTPException(status_code=400, detail="Please enter a valid Gemini API key.")

    rt.settings.gemini_api_key = new_key
    rt.gemini_client.api_key = new_key
    rt.gemini_client._client = None
    if isinstance(rt.embedder, GeminiEmbeddings):
        rt.embedder.api_key = new_key
        rt.embedder._client = None

    if payload.model_name and payload.model_name.strip():
        clean_model = payload.model_name.strip()
        rt.settings.gemini_model = clean_model
        rt.gemini_client.model_name = clean_model

    return {
        "updated": True,
        "api_configured": rt.gemini_client.is_configured(),
        "model_name": rt.gemini_client.model_name,
    }


@app.get("/api/dashboard")
async def api_dashboard(rt: RuntimeContainer = Depends(resolve_runtime)) -> dict[str, Any]:
    docs = rt.doc_service.list_documents()
    reports = list_saved_reports(rt.settings)
    return {
        "total_documents": len(docs),
        "indexed_documents": sum(1 for d in docs if d.processing_status == "Indexed"),
        "failed_documents": sum(1 for d in docs if d.processing_status == "Failed"),
        "processing_documents": sum(
            1 for d in docs if d.processing_status not in {"Indexed", "Failed"}
        ),
        "invoice_count": sum(1 for d in docs if d.document_type == "invoice"),
        "purchase_order_count": sum(1 for d in docs if d.document_type == "purchase_order"),
        "completed_verifications": len(reports),
        "warning_count": sum(1 for r in reports if r.overall_status == "WARNING"),
        "fail_count": sum(1 for r in reports if r.overall_status == "FAIL"),
        "pass_count": sum(1 for r in reports if r.overall_status == "PASS"),
        "recent_documents": [d.model_dump(mode="json") for d in docs[:10]],
        "recent_reports": [r.model_dump(mode="json") for r in reports[:10]],
        "all_documents": [d.model_dump(mode="json") for d in docs],
        "all_reports": [r.model_dump(mode="json") for r in reports],
    }


@app.get("/api/documents")
async def api_list_documents(
    search: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    type_filter = None if not document_type or document_type == "all" else document_type
    docs = rt.doc_service.list_documents(document_type=type_filter)
    if search and search.strip():
        q = search.strip().lower()
        docs = [
            d
            for d in docs
            if q in d.document_id.lower()
            or q in d.file_name.lower()
            or q in (d.vendor_name or "").lower()
            or q in (d.invoice_number or "").lower()
            or q in (d.po_number or "").lower()
        ]
    return {"documents": [d.model_dump(mode="json") for d in docs], "total": len(docs)}


@app.get("/api/documents/{document_id}")
async def api_get_document(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    doc = rt.doc_service.get_document(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    content = rt.doc_service.get_document_content(document_id)
    extracted = rt.invoice_service.get_saved_extraction(document_id)
    return {
        "document": doc.model_dump(mode="json"),
        "pages": [p.model_dump(mode="json") for p in content.pages] if content else [],
        "chunk_count": len(content.chunks) if content else doc.chunk_count,
        "has_extracted_invoice": extracted is not None,
        "extracted_invoice": extracted.model_dump(mode="json") if extracted else None,
    }


@app.get("/api/documents/{document_id}/file")
async def api_get_document_file(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> Response:
    doc = rt.doc_service.get_document(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    file_path = Path(doc.file_path).resolve()
    upload_root = rt.settings.upload_dir_path.resolve()
    if not str(file_path).startswith(str(upload_root)) or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Stored file not found.")
    media_type, _ = mimetypes.guess_type(doc.file_name)
    return FileResponse(
        path=file_path,
        media_type=media_type or "application/octet-stream",
        headers={"Content-Disposition": f'inline; filename="{doc.file_name}"'},
    )


@app.post("/api/documents/upload")
async def api_upload_documents(
    files: list[UploadFile] = File(...),
    document_type: str = Form("auto"),
    allow_duplicate_upload: bool = Form(False),
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Please select at least one file to upload.")

    results: list[dict[str, Any]] = []
    for upload in files:
        filename = upload.filename or "uploaded_file"
        try:
            file_bytes = await upload.read()
            record = rt.doc_service.ingest_document_bytes(
                file_name=filename,
                file_bytes=file_bytes,
                document_type=document_type,
                allow_duplicate_upload=allow_duplicate_upload,
            )
            if record.processing_status == "Indexed":
                results.append(
                    {
                        "file_name": filename,
                        "success": True,
                        "message": f"Uploaded and ready to search ({record.page_count} page(s)).",
                        "document": record.model_dump(mode="json"),
                    }
                )
            else:
                results.append(
                    {
                        "file_name": filename,
                        "success": False,
                        "message": record.error_message or "We could not read text from this document.",
                        "document": record.model_dump(mode="json"),
                    }
                )
        except Exception as exc:
            logger.warning("Upload failed for %s: %s", filename, exc)
            _, friendly_msg = _friendly_api_error(exc)
            results.append(
                {
                    "file_name": filename,
                    "success": False,
                    "message": friendly_msg,
                    "document": None,
                }
            )
    return {"results": results}


@app.post("/api/documents/{document_id}/reprocess")
async def api_reprocess_document(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    if rt.doc_service.get_document(document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    updated = rt.doc_service.reprocess_document(document_id)
    content = rt.doc_service.get_document_content(document_id)
    extracted = rt.invoice_service.get_saved_extraction(document_id)
    return {
        "document": updated.model_dump(mode="json"),
        "pages": [p.model_dump(mode="json") for p in content.pages] if content else [],
        "chunk_count": len(content.chunks) if content else updated.chunk_count,
        "has_extracted_invoice": extracted is not None,
        "extracted_invoice": extracted.model_dump(mode="json") if extracted else None,
    }


@app.delete("/api/documents")
async def api_clear_all_documents(rt: RuntimeContainer = Depends(resolve_runtime)) -> dict[str, Any]:
    deleted_count = rt.doc_service.clear_all_documents()
    return {"cleared": True, "deleted_count": deleted_count}


@app.delete("/api/documents/{document_id}")
async def api_delete_document(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    if not rt.doc_service.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}


@app.post("/api/documents/rebuild-index")
async def api_rebuild_index(rt: RuntimeContainer = Depends(resolve_runtime)) -> dict[str, Any]:
    count = rt.doc_service.rebuild_vector_store()
    return {"rebuilt": True, "chunk_count": count}


@app.get("/api/chat/threads")
async def api_chat_threads(rt: RuntimeContainer = Depends(resolve_runtime)) -> dict[str, Any]:
    return {"threads": rt.checkpointer.list_threads()}


@app.get("/api/chat/history")
async def api_chat_history(
    thread_id: str = Query(default="invoiceguard_default"),
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    return {"thread_id": thread_id, "messages": rt.checkpointer.get_history(thread_id)}


@app.post("/api/chat")
async def api_chat(
    payload: ChatRequest,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    if payload.document_id and payload.document_id != "ALL":
        filters["document_id"] = payload.document_id
    if payload.document_type and payload.document_type != "ALL":
        filters["document_type"] = payload.document_type

    result = rt.rag_chain.ask(
        payload.question,
        top_k=payload.top_k or rt.settings.retrieval_top_k,
        filters=filters or None,
        thread_id=payload.thread_id,
    )
    chunks = []
    for ch in result.retrieved_chunks:
        meta = ch.get("metadata") or {}
        chunks.append(
            {
                "id": str(ch.get("id", "")),
                "file_name": str(meta.get("file_name") or "Document"),
                "page_ref": str(meta.get("page_numbers") or meta.get("page_number") or "?"),
                "match_type": str(ch.get("match_type") or "semantic"),
                "score": float(ch.get("score") or 0.0),
                "text": str(ch.get("text") or ""),
            }
        )
    return {
        "question": result.question,
        "answer": result.answer,
        "citations": result.citations,
        "chunks": chunks,
        "has_context": result.has_context,
    }


@app.post("/api/chat/clear")
async def api_chat_clear(
    thread_id: str = Query(default="invoiceguard_default"),
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    rt.rag_chain.clear_history(thread_id)
    return {"cleared": True, "thread_id": thread_id}


@app.post("/api/voice/transcribe")
async def api_voice_transcribe(
    audio: UploadFile = File(...),
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    audio_bytes = await audio.read()
    text = transcribe_audio_bytes(
        audio_bytes,
        file_name=audio.filename or "voice.webm",
        model_name=rt.settings.whisper_model,
        voice_provider=rt.settings.voice_provider,
        gemini_client=rt.gemini_client,
    )
    return {"text": text}


@app.post("/api/invoices/extract", response_model=ExtractedInvoiceData)
async def api_extract_invoice(
    payload: ExtractRequest,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> ExtractedInvoiceData:
    if rt.doc_service.get_document(payload.document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return rt.invoice_service.extract_document(
        payload.document_id,
        force_reextract=payload.force_reextract,
    )


@app.get("/api/invoices/{document_id}", response_model=ExtractedInvoiceData)
async def api_get_extracted_invoice(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> ExtractedInvoiceData:
    extracted = rt.invoice_service.get_saved_extraction(document_id)
    if extracted is None:
        raise HTTPException(status_code=404, detail="No extracted invoice details found yet.")
    return extracted


@app.post("/api/invoices/verify", response_model=VerificationReport)
async def api_verify_invoice(
    payload: VerifyRequest,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> VerificationReport:
    target_doc = rt.doc_service.get_document(payload.invoice_document_id)
    if target_doc is None:
        raise HTTPException(status_code=404, detail="Selected invoice document was not found.")

    target_invoice = rt.invoice_service.get_saved_extraction(payload.invoice_document_id)
    if target_invoice is None:
        target_invoice = rt.invoice_service.extract_document(payload.invoice_document_id)

    docs = [d for d in rt.doc_service.list_documents() if d.processing_status == "Indexed"]

    po_invoice: ExtractedInvoiceData | None = None
    if payload.po_document_id and payload.po_document_id != "AUTO":
        if rt.doc_service.get_document(payload.po_document_id) is None:
            raise HTTPException(status_code=404, detail="Selected purchase order document was not found.")
        po_invoice = rt.invoice_service.get_saved_extraction(payload.po_document_id)
        if po_invoice is None:
            po_invoice = rt.invoice_service.extract_document(payload.po_document_id)
    elif target_invoice.purchase_order_number:
        target_po_norm = target_invoice.purchase_order_number.strip().lower()
        for cand in docs:
            if cand.document_id == payload.invoice_document_id or cand.document_type != "purchase_order":
                continue
            cand_ext = rt.invoice_service.get_saved_extraction(cand.document_id)
            if cand_ext:
                cand_po = (
                    cand_ext.purchase_order_number or cand_ext.invoice_number or ""
                ).strip().lower()
                if cand_po and cand_po == target_po_norm:
                    po_invoice = cand_ext
                    break

    extracted_map = {
        doc.document_id: ext
        for doc in docs
        if (ext := rt.invoice_service.get_saved_extraction(doc.document_id)) is not None
    }
    return generate_verification_report(
        target_doc=target_doc,
        target_invoice=target_invoice,
        po_invoice=po_invoice,
        all_documents=docs,
        extracted_by_doc_id=extracted_map,
        settings=rt.settings,
    )


@app.get("/api/reports/{document_id}", response_model=VerificationReport)
async def api_get_report(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> VerificationReport:
    report = load_saved_report(document_id, rt.settings)
    if report is None:
        raise HTTPException(status_code=404, detail="Verification report not found.")
    return report


@app.get("/api/reports/{document_id}/download/json")
async def api_download_report_json(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> Response:
    report = load_saved_report(document_id, rt.settings)
    if report is None:
        raise HTTPException(status_code=404, detail="Verification report not found.")
    return Response(
        content=report.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{document_id}_verification_report.json"'},
    )


@app.get("/api/reports/{document_id}/download/pdf")
async def api_download_report_pdf(
    document_id: str,
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> Response:
    report = load_saved_report(document_id, rt.settings)
    if report is None:
        raise HTTPException(status_code=404, detail="Verification report not found.")
    return Response(
        content=render_report_pdf_bytes(report),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{document_id}_verification_report.pdf"'},
    )


@app.get("/api/evaluation")
async def api_evaluation(rt: RuntimeContainer = Depends(resolve_runtime)) -> dict[str, Any]:
    docs = rt.doc_service.list_documents()
    indexed_docs = [d for d in docs if d.processing_status == "Indexed"]
    failed_docs = [d for d in docs if d.processing_status == "Failed"]
    extracted_list = rt.invoice_service.list_extracted_invoices()
    reports = list_saved_reports(rt.settings)

    key_fields = (
        ("invoice_number", "Invoice Number"),
        ("invoice_date", "Invoice Date"),
        ("vendor_name", "Vendor Name"),
        ("currency", "Currency"),
        ("grand_total", "Grand Total"),
    )
    total_ext = len(extracted_list)
    field_coverage = []
    for field_name, label in key_fields:
        present = sum(1 for item in extracted_list if getattr(item, field_name) is not None)
        field_coverage.append(
            {
                "field_name": field_name,
                "label": label,
                "present_count": present,
                "total_count": total_ext,
                "coverage_pct": round((present / total_ext) * 100.0, 1) if total_ext > 0 else 0.0,
            }
        )

    return {
        "total_documents": len(docs),
        "indexed_documents": len(indexed_docs),
        "failed_documents": len(failed_docs),
        "extracted_invoices_count": total_ext,
        "verification_reports_count": len(reports),
        "indexed_chunks_count": rt.vector_store.count_chunks(),
        "field_coverage": field_coverage,
        "verification_outcomes": [
            {"status": s, "count": sum(1 for r in reports if r.overall_status == s)}
            for s in ("PASS", "WARNING", "FAIL")
        ],
    }


@app.post("/api/evaluation/ground-truth")
async def api_ground_truth_eval(
    file: UploadFile = File(...),
    rt: RuntimeContainer = Depends(resolve_runtime),
) -> dict[str, Any]:
    try:
        gt_records = json.loads((await file.read()).decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read JSON file. Please upload valid UTF-8 JSON.") from exc

    if not isinstance(gt_records, list) or not gt_records:
        raise HTTPException(
            status_code=400,
            detail="Ground-truth JSON must be a non-empty list of objects keyed by document_id.",
        )

    rows = []
    matched_total = 0
    compared_total = 0
    for gt in gt_records:
        if not isinstance(gt, dict):
            continue
        doc_id = str(gt.get("document_id") or "")
        extracted = rt.invoice_service.get_saved_extraction(doc_id) if doc_id else None
        if extracted is None:
            rows.append({"document_id": doc_id or "?", "status": "Not extracted yet", "matched_fields": 0, "compared_fields": 0})
            continue
        fields = [k for k in ("invoice_number", "invoice_date", "vendor_name", "currency", "grand_total") if k in gt]
        hits = 0
        for k in fields:
            compared_total += 1
            if str(getattr(extracted, k)) == str(gt[k]):
                hits += 1
                matched_total += 1
        rows.append({"document_id": doc_id, "status": "Compared", "matched_fields": hits, "compared_fields": len(fields)})

    return {
        "accuracy_pct": round((matched_total / compared_total) * 100.0, 1) if compared_total > 0 else None,
        "matched_fields": matched_total,
        "compared_fields": compared_total,
        "rows": rows,
    }


if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend_static")


@app.get("/")
async def serve_index() -> Response:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        return JSONResponse(status_code=404, content={"detail": "Frontend not found."})
    return FileResponse(index_path)


if __name__ == "__main__":
    import os

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("app:app", host=host, port=port, reload=False)
