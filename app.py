"""InvoiceGuard — Streamlit AI-Powered Invoice Intelligence & Verification Application."""

from pathlib import Path
import sys

import streamlit as st

# Ensure project root is importable regardless of launch working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.embeddings import SentenceTransformerEmbeddings
from ai.gemini_client import get_gemini_client
from config.settings import Settings, ensure_storage_directories, get_settings
from core.exceptions import DuplicateDocumentError, InvoiceGuardError
from core.logging_config import configure_logging
from rag.rag_chain import RagChain
from rag.retriever import HybridRetriever
from schemas.document import DocumentRecord
from schemas.invoice import ExtractedInvoiceData
from services.document_service import DocumentService
from services.invoice_service import InvoiceService
from services.report_service import (
    generate_verification_report,
    list_saved_reports,
    load_saved_report,
    render_report_pdf_bytes,
)
from vectorstore.chroma_store import ChromaVectorStore


@st.cache_resource
def _get_runtime_components():
    """Initialize and cache settings, embedder, ChromaDB store, Gemini client, and services."""
    settings: Settings = get_settings()
    ensure_storage_directories(settings)
    configure_logging(settings.log_level, api_key=settings.gemini_api_key)

    embedder = SentenceTransformerEmbeddings(settings.embedding_model)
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
    rag_chain = RagChain(retriever=retriever, gemini_client=gemini_client)
    return {
        "settings": settings,
        "embedder": embedder,
        "vector_store": vector_store,
        "gemini_client": gemini_client,
        "doc_service": doc_service,
        "invoice_service": invoice_service,
        "rag_chain": rag_chain,
    }


def _status_badge(status: str) -> str:
    if status == "PASS" or status == "Indexed":
        return f":green[**{status}**]"
    if status == "WARNING":
        return f":orange[**{status}**]"
    if status == "FAIL" or status == "Failed":
        return f":red[**{status}**]"
    return f"**{status}**"


def _doc_label(doc: DocumentRecord) -> str:
    return f"{doc.document_id} — {doc.file_name} ({doc.document_type})"


def render_dashboard(runtime: dict) -> None:
    st.header("Dashboard")
    st.caption(
        "Live overview of uploaded documents, indexing status, and deterministic verification results."
    )

    doc_service: DocumentService = runtime["doc_service"]
    settings: Settings = runtime["settings"]
    vector_store: ChromaVectorStore = runtime["vector_store"]

    docs = doc_service.list_documents()
    reports = list_saved_reports(settings)

    total_docs = len(docs)
    num_invoices = sum(1 for d in docs if d.document_type == "invoice")
    num_pos = sum(1 for d in docs if d.document_type == "purchase_order")
    num_indexed = sum(1 for d in docs if d.processing_status == "Indexed")
    num_failed = sum(1 for d in docs if d.processing_status == "Failed")

    num_verifications = len(reports)
    num_warnings = sum(1 for r in reports if r.overall_status == "WARNING")
    num_fails = sum(1 for r in reports if r.overall_status == "FAIL")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Documents", total_docs)
    col2.metric("Invoices", num_invoices)
    col3.metric("Purchase Orders", num_pos)
    col4.metric("Indexed Chunks (ChromaDB)", vector_store.count_chunks())

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Processed Successfully", num_indexed)
    col6.metric("Processing Errors", num_failed)
    col7.metric("Completed Verifications", num_verifications)
    col8.metric("Warnings / Failures", f"{num_warnings} / {num_fails}")

    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Recent Documents")
        if not docs:
            st.info("No documents uploaded yet. Go to **Upload Documents** to ingest PDFs.")
        else:
            rows = [
                {
                    "ID": d.document_id,
                    "File": d.file_name,
                    "Type": d.document_type,
                    "Pages": d.page_count,
                    "Chunks": d.chunk_count,
                    "Status": d.processing_status,
                }
                for d in docs[:10]
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Recent Verification Reports")
        if not reports:
            st.info("No verification reports generated yet. Run a check in **Invoice Verification**.")
        else:
            rows = [
                {
                    "Report": r.report_id,
                    "Document": r.document_id,
                    "Invoice #": r.invoice_number or "—",
                    "Vendor": r.vendor_name or "—",
                    "Total": r.invoice_total or "—",
                    "Result": r.overall_status,
                }
                for r in reports[:10]
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)


def render_upload_page(runtime: dict) -> None:
    st.header("Upload Documents")
    settings: Settings = runtime["settings"]
    doc_service: DocumentService = runtime["doc_service"]

    st.write(
        f"Upload one or more PDF files (invoices, purchase orders, GRNs, policies, agreements). "
        f"Maximum file size: **{settings.max_file_size_mb} MB**, maximum pages: **{settings.max_pdf_pages}**."
    )

    doc_type_options = [
        "auto",
        "invoice",
        "purchase_order",
        "grn",
        "policy",
        "agreement",
        "supporting",
    ]
    selected_type = st.selectbox(
        "Document Type",
        options=doc_type_options,
        format_func=lambda val: "Auto-classify" if val == "auto" else val.replace("_", " ").title(),
    )
    allow_dup = st.checkbox(
        "Allow duplicate file upload (for duplicate-verification testing)",
        value=False,
    )

    uploaded_files = st.file_uploader(
        "Choose PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Index Uploaded PDFs", type="primary"):
        total = len(uploaded_files)
        overall_progress = st.progress(0, text="Starting document ingestion...")

        for idx, uploaded_file in enumerate(uploaded_files, start=1):
            with st.status(f"Processing {uploaded_file.name} ({idx}/{total})...", expanded=True) as status_box:
                def _on_progress(stage: str, message: str) -> None:
                    status_box.write(f"**{stage}:** {message}")

                try:
                    file_bytes = uploaded_file.getvalue()
                    record = doc_service.ingest_pdf_bytes(
                        file_name=uploaded_file.name,
                        file_bytes=file_bytes,
                        document_type=selected_type,
                        allow_duplicate_upload=allow_dup,
                        progress_callback=_on_progress,
                    )
                    if record.processing_status == "Indexed":
                        status_box.update(
                            label=f"Indexed {record.file_name} ({record.document_id})",
                            state="complete",
                        )
                        st.success(
                            f"{record.document_id} ({record.file_name}) — Type: `{record.document_type}`, "
                            f"Pages: {record.page_count}, Chunks: {record.chunk_count}, OCR used: {record.ocr_used}"
                        )
                        if record.warnings:
                            for warn in record.warnings:
                                st.warning(warn)
                    else:
                        status_box.update(
                            label=f"Failed: {record.file_name}",
                            state="error",
                        )
                        st.error(
                            f"{record.document_id} ({record.file_name}) failed: "
                            f"{record.error_message or 'Unknown processing error.'}"
                        )
                except DuplicateDocumentError as exc:
                    status_box.update(label=f"Skipped duplicate: {uploaded_file.name}", state="error")
                    st.warning(str(exc))
                except InvoiceGuardError as exc:
                    status_box.update(label=f"Validation error: {uploaded_file.name}", state="error")
                    st.error(str(exc))
                except Exception as exc:
                    status_box.update(label=f"Unexpected error: {uploaded_file.name}", state="error")
                    st.error(f"Could not process '{uploaded_file.name}': {exc}")

            overall_progress.progress(idx / total, text=f"Completed {idx} of {total} file(s)")


def render_library_page(runtime: dict) -> None:
    st.header("Document Library")
    doc_service: DocumentService = runtime["doc_service"]

    col_top_a, col_top_b = st.columns([3, 1])
    with col_top_a:
        type_filter = st.selectbox(
            "Filter by document type",
            options=["all", "invoice", "purchase_order", "grn", "policy", "agreement", "supporting"],
        )
    with col_top_b:
        st.write("")
        if st.button("Rebuild Vector DB"):
            try:
                count = doc_service.rebuild_vector_store()
                st.success(f"Rebuilt ChromaDB vector index with {count} chunk(s).")
            except Exception as exc:
                st.error(f"Vector DB rebuild failed: {exc}")

    docs = doc_service.list_documents(
        document_type=None if type_filter == "all" else type_filter
    )
    if not docs:
        st.info("No documents match the selected filter.")
        return

    table_rows = [
        {
            "Document ID": d.document_id,
            "File Name": d.file_name,
            "Type": d.document_type,
            "Upload Date": d.upload_timestamp[:19].replace("T", " "),
            "Pages": d.page_count,
            "Status": d.processing_status,
            "Chunks": d.chunk_count,
            "Extraction": ", ".join(d.extraction_sources) if d.extraction_sources else "—",
        }
        for d in docs
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.divider()
    selected_id = st.selectbox(
        "Inspect or manage a document",
        options=[d.document_id for d in docs],
        format_func=lambda doc_id: _doc_label(next(d for d in docs if d.document_id == doc_id)),
    )
    selected_doc = next(d for d in docs if d.document_id == selected_id)

    action_col1, action_col2, _ = st.columns([1, 1, 3])
    with action_col1:
        if st.button("Reprocess Document"):
            reprocessed = doc_service.reprocess_document(selected_doc.document_id)
            if reprocessed.processing_status == "Indexed":
                st.success(f"Reprocessed {reprocessed.document_id} ({reprocessed.chunk_count} chunks).")
            else:
                st.error(f"Reprocessing failed: {reprocessed.error_message}")
            st.rerun()

    with action_col2:
        if st.button("Delete Document", type="secondary"):
            if doc_service.delete_document(selected_doc.document_id):
                st.success(f"Deleted {selected_doc.document_id} and its vector chunks.")
                st.rerun()

    meta_col1, meta_col2, meta_col3 = st.columns(3)
    meta_col1.write(f"**Status:** {selected_doc.processing_status}")
    meta_col1.write(f"**File Size:** {selected_doc.file_size:,} bytes")
    meta_col2.write(f"**SHA-256:** `{selected_doc.sha256_hash[:16]}...`")
    meta_col2.write(f"**OCR Used:** {'Yes' if selected_doc.ocr_used else 'No'}")
    meta_col3.write(f"**Vendor:** {selected_doc.vendor_name or 'Not extracted'}")
    meta_col3.write(
        f"**Invoice / PO:** {selected_doc.invoice_number or '—'} / {selected_doc.po_number or '—'}"
    )

    if selected_doc.error_message:
        st.error(f"Processing error: {selected_doc.error_message}")
    for warn in selected_doc.warnings:
        st.warning(warn)

    content = doc_service.get_document_content(selected_doc.document_id)
    if content is None:
        st.info("No extracted text or chunks stored for this document.")
        return

    tab_text, tab_chunks = st.tabs(["Extracted Text", f"Chunks & Metadata ({len(content.chunks)})"])
    with tab_text:
        show_raw = st.checkbox("Show original raw text (before cleaning)", value=False)
        for page in content.pages:
            with st.expander(
                f"Page {page.page_number} — {page.extraction_method} ({page.char_count} chars)",
                expanded=(page.page_number == 1),
            ):
                text_to_show = page.raw_text if show_raw else page.cleaned_text
                st.text(text_to_show or "[No readable text]")

    with tab_chunks:
        for chunk in content.chunks:
            page_ref = chunk.metadata.get("page_numbers") or chunk.metadata.get("page_number")
            with st.expander(f"{chunk.id} (Page {page_ref})"):
                st.json(chunk.metadata)
                st.text(chunk.text)


def render_chat_page(runtime: dict) -> None:
    st.header("Chat with Documents")
    doc_service: DocumentService = runtime["doc_service"]
    rag_chain: RagChain = runtime["rag_chain"]
    gemini_client = runtime["gemini_client"]
    settings: Settings = runtime["settings"]

    if not gemini_client.is_configured():
        st.warning(
            "GEMINI_API_KEY is not configured in `.env`. Add a valid key to generate RAG answers."
        )

    docs = [d for d in doc_service.list_documents() if d.processing_status == "Indexed"]

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    col_scope, col_type, col_clear = st.columns([2, 1, 1])
    with col_scope:
        scope_options = ["ALL"] + [d.document_id for d in docs]
        selected_scope = st.selectbox(
            "Document Scope",
            options=scope_options,
            format_func=lambda val: "All Uploaded Documents"
            if val == "ALL"
            else _doc_label(next(d for d in docs if d.document_id == val)),
        )
    with col_type:
        doc_type_filter = st.selectbox(
            "Document Type Filter",
            options=["ALL", "invoice", "purchase_order", "grn", "policy", "agreement", "supporting"],
        )
    with col_clear:
        st.write("")
        if st.button("Clear Chat"):
            st.session_state["chat_history"] = []
            st.rerun()

    for entry in st.session_state["chat_history"]:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry.get("citations"):
                st.caption("Sources: " + " | ".join(entry["citations"]))
            if entry.get("chunks"):
                with st.expander(f"Retrieved Source Chunks ({len(entry['chunks'])})"):
                    for chunk in entry["chunks"]:
                        meta = chunk.get("metadata") or {}
                        st.markdown(
                            f"**{chunk.get('id')}** — `{meta.get('file_name')}` "
                            f"(Page {meta.get('page_numbers') or meta.get('page_number')}, "
                            f"match: `{chunk.get('match_type', 'semantic')}`, "
                            f"score: `{chunk.get('score', 0.0):.3f}`)"
                        )
                        st.text(chunk.get("text", ""))

    prompt = st.chat_input("Ask a question about your uploaded invoices, POs, or policies...")
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        filters = {}
        if selected_scope != "ALL":
            filters["document_id"] = selected_scope
        if doc_type_filter != "ALL":
            filters["document_type"] = doc_type_filter

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating cited answer..."):
                try:
                    result = rag_chain.ask(
                        prompt,
                        top_k=settings.retrieval_top_k,
                        filters=filters or None,
                    )
                    st.markdown(result.answer)
                    if result.citations:
                        st.caption("Sources: " + " | ".join(result.citations))
                    if result.retrieved_chunks:
                        with st.expander(
                            f"Retrieved Source Chunks ({len(result.retrieved_chunks)})"
                        ):
                            for chunk in result.retrieved_chunks:
                                meta = chunk.get("metadata") or {}
                                st.markdown(
                                    f"**{chunk.get('id')}** — `{meta.get('file_name')}` "
                                    f"(Page {meta.get('page_numbers') or meta.get('page_number')}, "
                                    f"match: `{chunk.get('match_type', 'semantic')}`, "
                                    f"score: `{chunk.get('score', 0.0):.3f}`)"
                                )
                                st.text(chunk.get("text", ""))

                    st.session_state["chat_history"].append(
                        {
                            "role": "assistant",
                            "content": result.answer,
                            "citations": result.citations,
                            "chunks": result.retrieved_chunks,
                        }
                    )
                except InvoiceGuardError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Could not answer question: {exc}")


def render_extraction_page(runtime: dict) -> None:
    st.header("Invoice Extraction")
    doc_service: DocumentService = runtime["doc_service"]
    invoice_service: InvoiceService = runtime["invoice_service"]

    docs = [d for d in doc_service.list_documents() if d.processing_status == "Indexed"]
    if not docs:
        st.info("No indexed documents available yet. Upload a PDF first.")
        return

    selected_id = st.selectbox(
        "Select Invoice or Purchase Order Document",
        options=[d.document_id for d in docs],
        format_func=lambda doc_id: _doc_label(next(d for d in docs if d.document_id == doc_id)),
    )

    col_btn, col_force = st.columns([1, 2])
    with col_force:
        force_reextract = st.checkbox(
            "Force re-run Gemini extraction (ignore cached JSON)",
            value=False,
        )
    with col_btn:
        run_clicked = st.button("Run Extraction", type="primary")

    extracted: ExtractedInvoiceData | None = invoice_service.get_saved_extraction(selected_id)

    if run_clicked:
        with st.spinner("Extracting structured invoice data with Gemini..."):
            try:
                extracted = invoice_service.extract_document(
                    selected_id,
                    force_reextract=force_reextract,
                )
                st.success(f"Structured JSON extracted and saved for {selected_id}.")
            except InvoiceGuardError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Extraction failed: {exc}")

    if extracted is None:
        st.info("Click **Run Extraction** to extract structured JSON fields for this document.")
        return

    st.subheader("Invoice Header Details")
    col1, col2, col3 = st.columns(3)
    col1.write(f"**Invoice Number:** {extracted.invoice_number or 'null'}")
    col1.write(f"**Invoice Date:** {extracted.invoice_date or 'null'}")
    col1.write(f"**Due Date:** {extracted.due_date or 'null'}")
    col1.write(f"**PO Number:** {extracted.purchase_order_number or 'null'}")

    col2.write(f"**Vendor Name:** {extracted.vendor_name or 'null'}")
    col2.write(f"**Vendor Tax ID:** {extracted.vendor_tax_id or 'null'}")
    col2.write(f"**Vendor Address:** {extracted.vendor_address or 'null'}")
    col2.write(f"**Payment Terms:** {extracted.payment_terms or 'null'}")

    col3.write(f"**Customer Name:** {extracted.customer_name or 'null'}")
    col3.write(f"**Currency:** {extracted.currency or 'null'}")
    col3.write(f"**Subtotal:** {extracted.subtotal if extracted.subtotal is not None else 'null'}")
    col3.write(f"**Tax Amount:** {extracted.tax_amount if extracted.tax_amount is not None else 'null'}")
    col3.write(f"**Discount:** {extracted.discount if extracted.discount is not None else 'null'}")
    col3.write(f"**Grand Total:** {extracted.grand_total if extracted.grand_total is not None else 'null'}")

    st.subheader(f"Line Items ({len(extracted.line_items)})")
    if not extracted.line_items:
        st.warning("No line items were extracted.")
    else:
        item_rows = [
            {
                "Description": item.description or "null",
                "Code": item.item_code or "—",
                "Qty": str(item.quantity) if item.quantity is not None else "null",
                "Unit": item.unit or "—",
                "Unit Price": str(item.unit_price) if item.unit_price is not None else "null",
                "Tax Rate": str(item.tax_rate) if item.tax_rate is not None else "—",
                "Tax Amt": str(item.tax_amount) if item.tax_amount is not None else "—",
                "Line Total": str(item.line_total) if item.line_total is not None else "null",
                "Page": item.source_page if item.source_page is not None else "?",
            }
            for item in extracted.line_items
        ]
        st.dataframe(item_rows, use_container_width=True, hide_index=True)

    col_miss, col_amb = st.columns(2)
    with col_miss:
        st.subheader("Missing Fields")
        if extracted.missing_fields:
            st.warning(", ".join(extracted.missing_fields))
        else:
            st.success("All critical fields present.")
    with col_amb:
        st.subheader("Ambiguous Fields")
        if extracted.ambiguous_fields:
            st.warning(", ".join(extracted.ambiguous_fields))
        else:
            st.write("None flagged.")

    with st.expander(f"Evidence & Page References ({len(extracted.evidence)})"):
        if not extracted.evidence:
            st.write("No field-level evidence snippets recorded.")
        else:
            for ev in extracted.evidence:
                st.markdown(
                    f"- **{ev.field_name}** (Page {ev.page_number if ev.page_number is not None else '?'}): "
                    f"`{ev.snippet or ''}` {ev.note or ''}"
                )

    st.download_button(
        label="Download Extracted JSON",
        data=extracted.model_dump_json(indent=2),
        file_name=f"{extracted.document_id}_invoice.json",
        mime="application/json",
    )


def render_verification_page(runtime: dict) -> None:
    st.header("Invoice Verification")
    st.caption(
        "Deterministic Python Decimal verification, PO comparison, and duplicate detection. "
        "Advisory only — humans make all approval and payment decisions."
    )

    doc_service: DocumentService = runtime["doc_service"]
    invoice_service: InvoiceService = runtime["invoice_service"]
    settings: Settings = runtime["settings"]

    docs = [d for d in doc_service.list_documents() if d.processing_status == "Indexed"]
    if not docs:
        st.info("No indexed documents available yet.")
        return

    invoice_candidates = [d for d in docs if d.document_type == "invoice"] or docs
    selected_inv_id = st.selectbox(
        "Select Invoice to Verify",
        options=[d.document_id for d in invoice_candidates],
        format_func=lambda doc_id: _doc_label(next(d for d in invoice_candidates if d.document_id == doc_id)),
    )

    po_candidates = [d for d in docs if d.document_id != selected_inv_id]
    po_options = ["AUTO"] + [d.document_id for d in po_candidates]
    selected_po_option = st.selectbox(
        "Associated Purchase Order (optional)",
        options=po_options,
        format_func=lambda val: "Auto-match by PO number (or None)"
        if val == "AUTO"
        else _doc_label(next(d for d in po_candidates if d.document_id == val)),
    )

    report = load_saved_report(selected_inv_id, settings)

    if st.button("Run Verification", type="primary"):
        with st.spinner("Running deterministic financial, PO, and duplicate checks..."):
            try:
                target_doc = doc_service.get_document(selected_inv_id)
                if target_doc is None:
                    raise InvoiceGuardError(f"Document {selected_inv_id} not found.")

                target_invoice = invoice_service.get_saved_extraction(selected_inv_id)
                if target_invoice is None:
                    target_invoice = invoice_service.extract_document(selected_inv_id)

                po_invoice: ExtractedInvoiceData | None = None
                if selected_po_option != "AUTO":
                    po_invoice = invoice_service.get_saved_extraction(selected_po_option)
                    if po_invoice is None:
                        po_invoice = invoice_service.extract_document(selected_po_option)
                elif target_invoice.purchase_order_number:
                    target_po_norm = target_invoice.purchase_order_number.strip().lower()
                    for cand in docs:
                        if cand.document_id == selected_inv_id or cand.document_type != "purchase_order":
                            continue
                        cand_ext = invoice_service.get_saved_extraction(cand.document_id)
                        if cand_ext:
                            cand_po = (cand_ext.purchase_order_number or cand_ext.invoice_number or "").strip().lower()
                            if cand_po and cand_po == target_po_norm:
                                po_invoice = cand_ext
                                break

                extracted_map: dict[str, ExtractedInvoiceData] = {}
                for doc in docs:
                    ext = invoice_service.get_saved_extraction(doc.document_id)
                    if ext is not None:
                        extracted_map[doc.document_id] = ext

                report = generate_verification_report(
                    target_doc=target_doc,
                    target_invoice=target_invoice,
                    po_invoice=po_invoice,
                    all_documents=docs,
                    extracted_by_doc_id=extracted_map,
                    settings=settings,
                )
                st.success(f"Verification complete: {report.overall_status}")
            except InvoiceGuardError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Verification failed: {exc}")

    if report is None:
        st.info("Click **Run Verification** to verify arithmetic, PO match, and duplicates.")
        return

    st.subheader("Verification Outcome")
    st.markdown(f"**Overall Status:** {_status_badge(report.overall_status)}")
    st.info(report.advisory_notice)
    st.write(f"**Recommended Next Action:** {report.recommended_next_action}")

    st.subheader("1. Financial Arithmetic Checks")
    arith_rows = [
        {
            "Check": c.check_name,
            "Status": c.status,
            "Expected": c.expected or "—",
            "Actual": c.actual or "—",
            "Explanation": c.explanation,
        }
        for c in report.arithmetic_checks
    ]
    st.dataframe(arith_rows, use_container_width=True, hide_index=True)

    st.subheader("2. Purchase Order Comparison")
    st.markdown(f"**PO Check Status:** {_status_badge(report.po_comparison.status)} — {report.po_comparison.summary}")
    if report.po_comparison.item_comparisons:
        po_rows = [
            {
                "Item": item.description,
                "Status": item.status,
                "Invoice Qty": item.invoice_qty or "—",
                "PO Qty": item.po_qty or "—",
                "Invoice Price": item.invoice_unit_price or "—",
                "PO Price": item.po_unit_price or "—",
                "Explanation": item.explanation,
            }
            for item in report.po_comparison.item_comparisons
        ]
        st.dataframe(po_rows, use_container_width=True, hide_index=True)
    if report.po_comparison.missing_po_items:
        st.warning("Unbilled PO items: " + ", ".join(report.po_comparison.missing_po_items))

    st.subheader("3. Duplicate Detection")
    st.markdown(f"**Duplicate Status:** {_status_badge(report.duplicate_check.status)} — {report.duplicate_check.summary}")
    if report.duplicate_check.matches:
        dup_rows = [
            {
                "Matched Doc": m.matched_document_id,
                "File": m.matched_file_name,
                "Level": m.match_level,
                "Vendor": m.vendor_name or "—",
                "Invoice #": m.invoice_number or "—",
                "Total": f"{m.grand_total or '—'} {m.currency or ''}".strip(),
                "Reason": m.reason,
            }
            for m in report.duplicate_check.matches
        ]
        st.dataframe(dup_rows, use_container_width=True, hide_index=True)

    with st.expander("Explainable Report Details (Warnings, Evidence & Sources)"):
        st.write("**Missing Information:**", ", ".join(report.missing_information) or "None")
        if report.warnings:
            st.write("**Warnings:**")
            for w in report.warnings:
                st.write(f"- {w}")
        if report.supporting_evidence:
            st.write("**Supporting Evidence:**")
            for ev in report.supporting_evidence:
                st.write(f"- {ev}")
        if report.source_references:
            st.write("**Source References:**", "; ".join(report.source_references))

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Report (JSON)",
            data=report.model_dump_json(indent=2),
            file_name=f"{report.document_id}_verification_report.json",
            mime="application/json",
        )
    with dl2:
        pdf_bytes = render_report_pdf_bytes(report)
        st.download_button(
            label="Download Report (PDF)",
            data=pdf_bytes,
            file_name=f"{report.document_id}_verification_report.pdf",
            mime="application/pdf",
        )


def render_evaluation_page(runtime: dict) -> None:
    st.header("Evaluation")
    st.caption(
        "Observed system metrics from actual processed documents and optional ground-truth comparison."
    )

    doc_service: DocumentService = runtime["doc_service"]
    invoice_service: InvoiceService = runtime["invoice_service"]
    settings: Settings = runtime["settings"]

    docs = doc_service.list_documents()
    extracted_list = invoice_service.list_extracted_invoices()
    reports = list_saved_reports(settings)

    st.subheader("Observed Operational Metrics (Current Workspace)")
    if not docs:
        st.info(
            "No documents have been ingested yet, so live workspace metrics and evaluation checks have not run."
        )
    else:
        indexed_docs = [d for d in docs if d.processing_status == "Indexed"]
        docs_with_pages = [d for d in indexed_docs if d.page_count > 0]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Ingestion Success Rate", f"{len(indexed_docs)}/{len(docs)}")
        col2.metric("Documents Extracted (JSON)", len(extracted_list))
        col3.metric("Verification Reports", len(reports))
        col4.metric("Page-Indexed Documents", len(docs_with_pages))

        if extracted_list:
            key_fields = ("invoice_number", "invoice_date", "vendor_name", "currency", "grand_total")
            present_counts = {
                field: sum(1 for item in extracted_list if getattr(item, field) is not None)
                for field in key_fields
            }
            st.write("**Extracted Field Coverage (across extracted documents):**")
            st.dataframe(
                [
                    {
                        "Field": field,
                        "Present Count": f"{count}/{len(extracted_list)}",
                        "Coverage %": f"{(count / len(extracted_list)) * 100:.1f}%",
                    }
                    for field, count in present_counts.items()
                ],
                use_container_width=True,
                hide_index=True,
            )

        if reports:
            st.write("**Verification Outcome Breakdown:**")
            st.dataframe(
                [
                    {"Outcome": status_val, "Count": sum(1 for r in reports if r.overall_status == status_val)}
                    for status_val in ("PASS", "WARNING", "FAIL")
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()
    st.subheader("Ground-Truth Accuracy Evaluation")
    st.info(
        "Ground-truth accuracy (extraction field accuracy, line-item accuracy, retrieval relevance, "
        "and citation correctness) is only computed when you supply an actual ground-truth JSON file. "
        "InvoiceGuard never displays fabricated evaluation scores."
    )

    gt_file = st.file_uploader("Upload Ground-Truth Evaluation JSON (optional)", type=["json"])
    if gt_file is not None:
        import json

        try:
            gt_records = json.loads(gt_file.getvalue().decode("utf-8"))
            if not isinstance(gt_records, list) or not gt_records:
                st.warning("Ground-truth JSON must be a non-empty list of objects keyed by `document_id`.")
            else:
                eval_rows = []
                matched_fields_total = 0
                compared_fields_total = 0
                for gt in gt_records:
                    doc_id = gt.get("document_id")
                    extracted = invoice_service.get_saved_extraction(doc_id) if doc_id else None
                    if extracted is None:
                        eval_rows.append(
                            {"Document ID": doc_id or "?", "Status": "No extraction JSON found", "Field Match": "—"}
                        )
                        continue
                    fields_to_check = [k for k in ("invoice_number", "invoice_date", "vendor_name", "currency", "grand_total") if k in gt]
                    hits = 0
                    for k in fields_to_check:
                        compared_fields_total += 1
                        actual_val = getattr(extracted, k)
                        if str(actual_val) == str(gt[k]):
                            hits += 1
                            matched_fields_total += 1
                    eval_rows.append(
                        {
                            "Document ID": doc_id,
                            "Status": "Compared",
                            "Field Match": f"{hits}/{len(fields_to_check)}",
                        }
                    )
                if compared_fields_total > 0:
                    st.metric(
                        "Measured Field Accuracy",
                        f"{(matched_fields_total / compared_fields_total) * 100:.1f}% "
                        f"({matched_fields_total}/{compared_fields_total})",
                    )
                st.dataframe(eval_rows, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Could not evaluate ground-truth JSON: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="InvoiceGuard — Invoice Intelligence & Verification",
        page_icon="🛡️",
        layout="wide",
    )

    runtime = _get_runtime_components()
    settings: Settings = runtime["settings"]
    gemini_client = runtime["gemini_client"]

    with st.sidebar:
        st.title("InvoiceGuard")
        st.caption("AI-Powered Invoice Intelligence & Verification")

        page = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "Upload Documents",
                "Document Library",
                "Chat with Documents",
                "Invoice Extraction",
                "Invoice Verification",
                "Evaluation",
            ],
        )

        st.divider()
        st.write(f"**Model:** `{settings.gemini_model}`")
        st.write(f"**Embeddings:** `{settings.embedding_model}`")
        st.write(
            "**Gemini API:** "
            + ("Configured" if gemini_client.is_configured() else "Missing / Placeholder")
        )
        st.caption(
            "Decision-support only: InvoiceGuard never automatically approves invoices or authorizes payments."
        )

    if page == "Dashboard":
        render_dashboard(runtime)
    elif page == "Upload Documents":
        render_upload_page(runtime)
    elif page == "Document Library":
        render_library_page(runtime)
    elif page == "Chat with Documents":
        render_chat_page(runtime)
    elif page == "Invoice Extraction":
        render_extraction_page(runtime)
    elif page == "Invoice Verification":
        render_verification_page(runtime)
    elif page == "Evaluation":
        render_evaluation_page(runtime)


if __name__ == "__main__":
    main()
