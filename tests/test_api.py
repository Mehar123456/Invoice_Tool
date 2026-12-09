"""End-to-end integration tests for the FastAPI REST API and static HTML/CSS/JS frontend."""

from decimal import Decimal
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import RuntimeContainer, app
from config.settings import Settings
from rag.memory_checkpointer import InMemoryConversationCheckpointer
from rag.rag_chain import RagChain
from rag.retriever import HybridRetriever
from schemas.invoice import EvidenceRef, GeminiInvoiceExtractionPayload, InvoiceLineItem
from services.document_service import DocumentService
from services.invoice_service import InvoiceService
from tests.conftest import DeterministicFakeEmbedder, make_digital_pdf_bytes
from vectorstore.chroma_store import ChromaVectorStore


class _FakeGeminiApi:
    def __init__(self) -> None:
        self.api_key = "test-key"
        self.model_name = "gemini-mock"
        self._client = None

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key != "your_gemini_api_key")

    def classify_document(self, text_sample: str, file_name: str) -> str:
        return "purchase_order" if "PO-" in text_sample and "INV-" not in text_sample else "invoice"

    def extract_invoice_data(self, document_text: str, file_name: str) -> GeminiInvoiceExtractionPayload:
        return GeminiInvoiceExtractionPayload(
            invoice_number="INV-2026-100",
            invoice_date="2026-12-01",
            vendor_name="Acme Supplies Ltd.",
            purchase_order_number="PO-500",
            currency="USD",
            subtotal=Decimal("200.00"),
            tax_amount=Decimal("20.00"),
            grand_total=Decimal("220.00"),
            line_items=[
                InvoiceLineItem(
                    description="Office Paper Box",
                    item_code="PPR-01",
                    quantity=Decimal("4"),
                    unit_price=Decimal("50.00"),
                    line_total=Decimal("200.00"),
                    source_page=1,
                )
            ],
            evidence=[
                EvidenceRef(field_name="grand_total", page_number=1, snippet="Grand Total: 220.00")
            ],
        )

    def answer_rag_question(self, question: str, context_blocks: str, chat_history: str = "") -> str:
        return "The invoice total is USD 220.00.\n\nSource: inv_100.pdf, Page 1."

    def answer_general_question(self, question: str, chat_history: str = "") -> str:
        return "I am InvoiceGuard's assistant."


def _build_test_runtime(tmp_path: Path) -> RuntimeContainer:
    settings = Settings(
        gemini_api_key="test-key",
        upload_directory=str(tmp_path / "uploads"),
        extracted_directory=str(tmp_path / "extracted"),
        report_directory=str(tmp_path / "reports"),
        chroma_persist_directory=str(tmp_path / "chroma"),
        registry_file=str(tmp_path / "documents_registry.json"),
    )
    embedder = DeterministicFakeEmbedder()
    vector_store = ChromaVectorStore(settings.chroma_dir_path)
    gemini = _FakeGeminiApi()
    doc_service = DocumentService(settings, vector_store, embedder, gemini)  # type: ignore[arg-type]
    invoice_service = InvoiceService(settings, doc_service, vector_store, gemini)  # type: ignore[arg-type]
    retriever = HybridRetriever(vector_store, embedder, default_top_k=5)
    checkpointer = InMemoryConversationCheckpointer()
    rag_chain = RagChain(retriever, gemini, checkpointer=checkpointer)  # type: ignore[arg-type]
    return RuntimeContainer(
        settings=settings,
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=vector_store,
        gemini_client=gemini,  # type: ignore[arg-type]
        doc_service=doc_service,
        invoice_service=invoice_service,
        retriever=retriever,
        checkpointer=checkpointer,
        rag_chain=rag_chain,
    )


def test_fastapi_full_workflow_and_frontend_assets(tmp_path: Path) -> None:
    app.state.runtime = _build_test_runtime(tmp_path)
    client = TestClient(app)

    try:
        # 1. Static frontend assets
        assert client.get("/").status_code == 200
        assert client.get("/static/css/styles.css").status_code == 200
        assert client.get("/static/js/app.js").status_code == 200

        # 2. Health & empty dashboard
        health = client.get("/api/health").json()
        assert health["api_configured"] is True

        dash0 = client.get("/api/dashboard").json()
        assert dash0["total_documents"] == 0

        # 3. Upload PDF
        pdf_bytes = make_digital_pdf_bytes(
            ["TAX INVOICE INV-2026-100\nVendor: Acme Supplies Ltd.\nPO-500\nGrand Total: 220.00"]
        )
        up_res = client.post(
            "/api/documents/upload",
            files={"files": ("inv_100.pdf", pdf_bytes, "application/pdf")},
            data={"document_type": "invoice", "allow_duplicate_upload": "false"},
        )
        assert up_res.status_code == 200
        up_json = up_res.json()
        assert up_json["results"][0]["success"] is True
        doc_id = up_json["results"][0]["document"]["document_id"]

        # 4. List, search, get detail, reprocess
        docs_res = client.get("/api/documents", params={"search": "inv_100"}).json()
        assert docs_res["total"] == 1
        assert client.get(f"/api/documents/{doc_id}").status_code == 200
        assert client.post(f"/api/documents/{doc_id}/reprocess").status_code == 200

        # 5. Chat (RAG + general + memory checkpointer)
        chat_res = client.post(
            "/api/chat",
            json={"question": "What is the total of INV-2026-100?", "thread_id": "t1"},
        )
        assert chat_res.status_code == 200
        assert "220.00" in chat_res.json()["answer"]
        assert client.get("/api/chat/history", params={"thread_id": "t1"}).json()["messages"]
        threads = client.get("/api/chat/threads").json()["threads"]
        assert any(t["thread_id"] == "t1" for t in threads)
        assert client.post("/api/chat/clear", params={"thread_id": "t1"}).status_code == 200

        # 6. Extract invoice details
        ext_res = client.post("/api/invoices/extract", json={"document_id": doc_id})
        assert ext_res.status_code == 200
        assert ext_res.json()["invoice_number"] == "INV-2026-100"

        # 7. Verify invoice & download JSON/PDF reports
        ver_res = client.post(
            "/api/invoices/verify",
            json={"invoice_document_id": doc_id, "po_document_id": "AUTO"},
        )
        assert ver_res.status_code == 200
        assert ver_res.json()["overall_status"] in {"PASS", "WARNING"}
        assert client.get(f"/api/reports/{doc_id}/download/json").status_code == 200
        pdf_dl = client.get(f"/api/reports/{doc_id}/download/pdf")
        assert pdf_dl.status_code == 200
        assert pdf_dl.content.startswith(b"%PDF-")

        # 8. Evaluation & ground-truth check
        eval_res = client.get("/api/evaluation").json()
        assert eval_res["total_documents"] == 1
        assert eval_res["verification_reports_count"] == 1

        gt_payload = json.dumps([{"document_id": doc_id, "invoice_number": "INV-2026-100"}]).encode("utf-8")
        gt_res = client.post(
            "/api/evaluation/ground-truth",
            files={"file": ("gt.json", gt_payload, "application/json")},
        )
        assert gt_res.status_code == 200
        assert gt_res.json()["accuracy_pct"] == 100.0

        # 9. Delete document & clear all documents
        del_res = client.delete(f"/api/documents/{doc_id}")
        assert del_res.status_code == 200
        assert client.get(f"/api/documents/{doc_id}").status_code == 404

        up_res2 = client.post(
            "/api/documents/upload",
            files={"files": ("inv_101.pdf", pdf_bytes, "application/pdf")},
            data={"document_type": "invoice", "allow_duplicate_upload": "true"},
        )
        assert up_res2.status_code == 200
        clear_res = client.delete("/api/documents")
        assert clear_res.status_code == 200
        assert clear_res.json()["deleted_count"] == 1
        assert client.get("/api/documents").json()["total"] == 0
    finally:
        app.state.runtime = None


def test_voice_transcription_endpoint(tmp_path: Path, monkeypatch) -> None:
    class _FakeSegment:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeWhisperModel:
        def transcribe(self, _path: str, vad_filter: bool = True):
            return [_FakeSegment("What is the total amount on this invoice?")], {}

    monkeypatch.setattr("ai.voice_transcriber._get_whisper_model", lambda _name: _FakeWhisperModel())
    app.state.runtime = _build_test_runtime(tmp_path)
    client = TestClient(app)

    try:
        ok_res = client.post(
            "/api/voice/transcribe",
            files={"audio": ("voice.webm", b"fake-webm-bytes", "audio/webm")},
        )
        assert ok_res.status_code == 200
        assert ok_res.json()["text"] == "What is the total amount on this invoice?"

        empty_res = client.post(
            "/api/voice/transcribe",
            files={"audio": ("empty.webm", b"", "audio/webm")},
        )
        assert empty_res.status_code == 400
    finally:
        app.state.runtime = None


def test_update_api_key_endpoint(tmp_path: Path) -> None:
    app.state.runtime = _build_test_runtime(tmp_path)
    client = TestClient(app)
    try:
        res = client.post(
            "/api/settings/api-key",
            json={"api_key": "AIzaSyTestKey1234567890", "model_name": "gemini-2.5-flash"},
        )
        assert res.status_code == 200
        assert res.json()["updated"] is True
        assert res.json()["api_configured"] is True
        assert res.json()["model_name"] == "gemini-2.5-flash"

        bad = client.post(
            "/api/settings/api-key",
            json={"api_key": "your_gemini_api_key"},
        )
        assert bad.status_code == 400
    finally:
        app.state.runtime = None
