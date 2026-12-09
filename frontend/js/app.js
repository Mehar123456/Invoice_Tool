/* InvoiceGuard Vanilla JavaScript Frontend */
(() => {
  const DOC_TYPE_LABELS = {
    invoice: "Invoice",
    purchase_order: "Purchase Order",
    grn: "Goods Receipt Note (GRN)",
    policy: "Company Policy",
    agreement: "Supplier Agreement",
    supporting: "Supporting Document",
  };

  const STATUS_META = {
    Indexed: { label: "Ready to Search", cls: "pill-pass", desc: "Document is ready to search." },
    Uploaded: { label: "Processing", cls: "pill-info", desc: "We are reading your document." },
    Extracting: { label: "Processing", cls: "pill-info", desc: "We are reading your document." },
    Cleaning: { label: "Processing", cls: "pill-info", desc: "Preparing your document." },
    Chunking: { label: "Processing", cls: "pill-info", desc: "Splitting document for search." },
    Embedding: { label: "Processing", cls: "pill-info", desc: "Adding to search index." },
    Failed: { label: "Needs Attention", cls: "pill-fail", desc: "We could not read this document." },
    PASS: { label: "PASS", cls: "pill-pass", desc: "Check successful." },
    WARNING: { label: "WARNING", cls: "pill-warn", desc: "Needs your attention." },
    FAIL: { label: "FAIL", cls: "pill-fail", desc: "A problem was detected." },
  };

  const state = {
    currentPage: "dashboard",
    documents: [],
    selectedUploadFiles: [],
    chatThreadId: "invoiceguard_web_thread",
  };

  function esc(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function friendlyDocType(type) {
    return DOC_TYPE_LABELS[type] || (type || "Document").replace(/_/g, " ");
  }

  function statusPill(status) {
    const info = STATUS_META[status] || { label: status || "Unknown", cls: "pill-info", desc: "" };
    return `<span class="status-pill ${info.cls}" title="${esc(info.desc)}">${esc(info.label)}</span>`;
  }

  function statusWithMeaning(status) {
    const info = STATUS_META[status] || { label: status || "Unknown", cls: "pill-info", desc: "" };
    return `${statusPill(status)} <span class="muted-text">— ${esc(info.desc)}</span>`;
  }

  function loaderHtml(title, subtext = "Please wait a moment...") {
    return `
      <div class="ig-loader" role="status" aria-live="polite">
        <span class="ig-spinner" aria-hidden="true"></span>
        <div>
          <div class="ig-loader-title">${esc(title)}</div>
          <div class="ig-loader-sub">${esc(subtext)}</div>
        </div>
      </div>`;
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    const contentType = res.headers.get("content-type") || "";
    const data = contentType.includes("application/json") ? await res.json() : await res.text();
    if (!res.ok) {
      const msg = (data && data.detail) ? data.detail : "Could not complete that request. Please try again.";
      throw new Error(msg);
    }
    return data;
  }

  /* ---------------- Navigation & Mobile Sidebar ---------------- */
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const mobileMenuBtn = document.getElementById("mobileMenuBtn");

  function closeMobileSidebar() {
    sidebar.classList.remove("open");
    backdrop.hidden = true;
  }

  mobileMenuBtn.addEventListener("click", () => {
    sidebar.classList.add("open");
    backdrop.hidden = false;
  });
  backdrop.addEventListener("click", closeMobileSidebar);

  function navigateTo(page) {
    const valid = ["dashboard", "upload", "documents", "chat", "extract", "verify", "evaluation"];
    const target = valid.includes(page) ? page : "dashboard";
    state.currentPage = target;

    document.querySelectorAll(".page").forEach((el) => {
      const isMatch = el.id === `page-${target}`;
      el.hidden = !isMatch;
      el.classList.toggle("active", isMatch);
    });
    document.querySelectorAll(".nav-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.page === target);
    });

    closeMobileSidebar();
    window.location.hash = target;
    onPageEnter(target);
  }

  document.querySelectorAll("[data-page], [data-nav]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      navigateTo(el.dataset.page || el.dataset.nav);
    });
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace("#", "");
    if (h && h !== state.currentPage) navigateTo(h);
  });

  async function loadHealth() {
    try {
      const h = await apiFetch("/api/health");
      const box = document.getElementById("sidebarReadiness");
      const mobilePill = document.getElementById("mobileApiPill");
      if (h.model_name) {
        const modelInput = document.getElementById("apiModelInput");
        if (modelInput && !modelInput.value) modelInput.value = h.model_name;
      }
      if (h.api_configured) {
        box.innerHTML = `${statusPill("PASS")} Automatic invoice reading is ready.`;
        mobilePill.className = "status-pill pill-pass";
        mobilePill.textContent = "Ready";
      } else {
        box.innerHTML = `${statusPill("WARNING")} Add your Gemini API key in <code>.env</code> to enable automatic reading.`;
        mobilePill.className = "status-pill pill-warn";
        mobilePill.textContent = "Setup Needed";
      }
    } catch {
      document.getElementById("sidebarReadiness").textContent = "Backend connection unavailable.";
    }
  }

  /* ---------------- 1. Dashboard ---------------- */
  let dashboardCache = null;

  function renderDashboardDrilldown(key) {
    if (!dashboardCache) return;
    const panel = document.getElementById("dashboardDrilldown");
    const titleEl = document.getElementById("drilldownTitle");
    const bodyEl = document.getElementById("drilldownBody");
    const docs = dashboardCache.all_documents || dashboardCache.recent_documents || [];
    const reports = dashboardCache.all_reports || dashboardCache.recent_reports || [];

    document.querySelectorAll("#dashboardKpis .kpi-card").forEach((c) => {
      c.classList.toggle("selected", c.dataset.kpi === key);
    });

    const docFilterMap = {
      all_docs: { title: "All Uploaded Documents", items: docs },
      indexed_docs: {
        title: "Documents Ready to Search",
        items: docs.filter((d) => d.processing_status === "Indexed"),
      },
      failed_docs: {
        title: "Documents Needing Attention",
        items: docs.filter((d) => d.processing_status === "Failed"),
      },
    };

    const reportFilterMap = {
      all_reports: { title: "All Completed Verification Checks", items: reports },
      pass_reports: {
        title: "Passed Checks (Safe to Proceed)",
        items: reports.filter((r) => r.overall_status === "PASS"),
      },
      warn_reports: {
        title: "Items to Review (WARNING)",
        items: reports.filter((r) => r.overall_status === "WARNING"),
      },
      fail_reports: {
        title: "Problems Found (FAIL)",
        items: reports.filter((r) => r.overall_status === "FAIL"),
      },
    };

    if (docFilterMap[key]) {
      const { title, items } = docFilterMap[key];
      titleEl.textContent = `${title} (${items.length})`;
      bodyEl.innerHTML = items.length
        ? `<table>
            <thead><tr><th>Document ID</th><th>File Name</th><th>Type</th><th>Vendor</th><th>Status</th><th>Details</th></tr></thead>
            <tbody>
              ${items
                .map(
                  (doc) => `
                <tr>
                  <td><strong>${esc(doc.document_id)}</strong></td>
                  <td>${esc(doc.file_name)}</td>
                  <td>${esc(friendlyDocType(doc.document_type))}</td>
                  <td>${esc(doc.vendor_name || "—")}</td>
                  <td>${statusPill(doc.processing_status)}</td>
                  <td>${esc(doc.error_message || (doc.ocr_used ? "Scanned document read" : "Ready"))}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>`
        : `<div class="alert alert-info">No documents in this category right now.</div>`;
    } else if (reportFilterMap[key]) {
      const { title, items } = reportFilterMap[key];
      titleEl.textContent = `${title} (${items.length})`;
      bodyEl.innerHTML = items.length
        ? `<table>
            <thead><tr><th>File Name</th><th>Invoice #</th><th>Vendor</th><th>Total</th><th>Result</th><th>Next Step</th><th>Report</th></tr></thead>
            <tbody>
              ${items
                .map(
                  (r) => `
                <tr>
                  <td>${esc(r.file_name)}</td>
                  <td>${esc(r.invoice_number || "—")}</td>
                  <td>${esc(r.vendor_name || "—")}</td>
                  <td>${esc(r.invoice_total || "—")}</td>
                  <td>${statusPill(r.overall_status)}</td>
                  <td>${esc(r.recommended_next_action)}</td>
                  <td><a href="/api/reports/${encodeURIComponent(r.document_id)}/download/pdf" class="btn btn-sm">PDF</a></td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>`
        : `<div class="alert alert-info">No verification reports in this category right now.</div>`;
    }

    panel.hidden = false;
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  document.getElementById("closeDrilldownBtn").addEventListener("click", () => {
    document.getElementById("dashboardDrilldown").hidden = true;
    document.querySelectorAll("#dashboardKpis .kpi-card").forEach((c) => c.classList.remove("selected"));
  });

  async function loadDashboard() {
    try {
      const d = await apiFetch("/api/dashboard");
      dashboardCache = d;
      const cards = [
        ["all_docs", "Uploaded Documents", d.total_documents, "Click to view all files"],
        ["indexed_docs", "Ready to Search", d.indexed_documents, "Click to view ready files"],
        ["failed_docs", "Needs Attention", d.failed_documents, "Click to view issues"],
        ["all_reports", "Completed Checks", d.completed_verifications, "Click to view all reports"],
        ["pass_reports", "Passed Checks", d.pass_count, "Click to view PASS invoices"],
        ["warn_reports", "Items to Review", d.warning_count, "Click to view WARNING invoices"],
        ["fail_reports", "Problems Found", d.fail_count, "Click to view FAIL invoices"],
      ];
      const kpiGrid = document.getElementById("dashboardKpis");
      kpiGrid.innerHTML = cards
        .map(
          ([key, label, val, hint]) => `
          <div class="kpi-card clickable" data-kpi="${esc(key)}" tabindex="0" role="button">
            <div class="kpi-label">${esc(label)}</div>
            <div class="kpi-value">${esc(val)}</div>
            <div class="kpi-hint">${esc(hint)}</div>
          </div>`
        )
        .join("");

      kpiGrid.querySelectorAll(".kpi-card").forEach((card) => {
        card.addEventListener("click", () => renderDashboardDrilldown(card.dataset.kpi));
        card.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            renderDashboardDrilldown(card.dataset.kpi);
          }
        });
      });

      const docsWrap = document.getElementById("dashboardRecentDocs");
      if (!d.recent_documents.length) {
        docsWrap.innerHTML = `<div class="alert alert-info">No documents yet. Upload an invoice or purchase order to get started.</div>`;
      } else {
        docsWrap.innerHTML = `
          <table>
            <thead><tr><th>File Name</th><th>Type</th><th>Pages</th><th>Status</th></tr></thead>
            <tbody>
              ${d.recent_documents
                .map(
                  (doc) => `
                  <tr>
                    <td>${esc(doc.file_name)}</td>
                    <td>${esc(friendlyDocType(doc.document_type))}</td>
                    <td>${esc(doc.page_count)}</td>
                    <td>${statusPill(doc.processing_status)}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>`;
      }

      const repWrap = document.getElementById("dashboardRecentReports");
      if (!d.recent_reports.length) {
        repWrap.innerHTML = `<div class="alert alert-info">No verification reports yet. Open Verify Invoice to check an invoice.</div>`;
      } else {
        repWrap.innerHTML = `
          <table>
            <thead><tr><th>Invoice #</th><th>Vendor</th><th>Total</th><th>Result</th></tr></thead>
            <tbody>
              ${d.recent_reports
                .map(
                  (r) => `
                  <tr>
                    <td>${esc(r.invoice_number || "—")}</td>
                    <td>${esc(r.vendor_name || "—")}</td>
                    <td>${esc(r.invoice_total || "—")}</td>
                    <td>${statusPill(r.overall_status)}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>`;
      }
    } catch (err) {
      document.getElementById("dashboardKpis").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  /* ---------------- 2. Upload Documents ---------------- */
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("uploadFileInput");
  const uploadSubmitBtn = document.getElementById("uploadSubmitBtn");
  const uploadClearBtn = document.getElementById("uploadClearBtn");
  const selectedPreview = document.getElementById("selectedFilesPreview");

  function renderSelectedFiles() {
    if (!state.selectedUploadFiles.length) {
      selectedPreview.hidden = true;
      selectedPreview.innerHTML = "";
      uploadSubmitBtn.disabled = true;
      uploadClearBtn.hidden = true;
      return;
    }
    selectedPreview.hidden = false;
    uploadSubmitBtn.disabled = false;
    uploadClearBtn.hidden = false;
    selectedPreview.innerHTML = state.selectedUploadFiles
      .map((f) => `<span class="file-chip">📄 ${esc(f.name)} (${Math.max(1, Math.round(f.size / 1024))} KB)</span>`)
      .join("");
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    state.selectedUploadFiles = Array.from(e.dataTransfer.files || []);
    renderSelectedFiles();
  });
  fileInput.addEventListener("change", () => {
    state.selectedUploadFiles = Array.from(fileInput.files || []);
    renderSelectedFiles();
  });
  uploadClearBtn.addEventListener("click", () => {
    state.selectedUploadFiles = [];
    fileInput.value = "";
    renderSelectedFiles();
  });

  uploadSubmitBtn.addEventListener("click", () => {
    if (!state.selectedUploadFiles.length) return;
    const formData = new FormData();
    state.selectedUploadFiles.forEach((f) => formData.append("files", f));
    formData.append("document_type", document.getElementById("uploadDocType").value);
    formData.append("allow_duplicate_upload", document.getElementById("uploadAllowDup").checked ? "true" : "false");

    const wrap = document.getElementById("uploadProgressWrap");
    const bar = document.getElementById("uploadProgressBar");
    const pct = document.getElementById("uploadProgressPct");
    const txt = document.getElementById("uploadProgressText");
    const resultsBox = document.getElementById("uploadResults");

    wrap.hidden = false;
    bar.classList.remove("indeterminate");
    bar.style.width = "0%";
    pct.textContent = "0%";
    txt.textContent = "Uploading files...";
    uploadSubmitBtn.disabled = true;
    resultsBox.innerHTML = loaderHtml("Uploading your files...", "Preparing to read and index each document.");

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/documents/upload");
    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable) {
        const val = Math.round((e.loaded / e.total) * 100);
        bar.style.width = `${val}%`;
        pct.textContent = `${val}%`;
        if (val >= 100) {
          txt.textContent = "Parsing & reading documents...";
          bar.classList.add("indeterminate");
          resultsBox.innerHTML = loaderHtml(
            "Parsing & reading your documents...",
            "Extracting text, running scanned-document reading if needed, and building search index."
          );
        }
      }
    });
    xhr.onload = () => {
      uploadSubmitBtn.disabled = false;
      bar.classList.remove("indeterminate");
      bar.style.width = "100%";
      try {
        const data = JSON.parse(xhr.responseText);
        if (xhr.status >= 400) {
          resultsBox.innerHTML = `<div class="alert alert-error">${esc(data.detail || "Upload failed.")}</div>`;
          return;
        }
        txt.textContent = "Complete";
        resultsBox.innerHTML = (data.results || [])
          .map((item) =>
            item.success
              ? `<div class="alert alert-success"><strong>${esc(item.file_name)}</strong> (${esc(item.document?.document_id || "")}) — ${esc(item.message)}</div>`
              : `<div class="alert alert-error"><strong>${esc(item.file_name)}</strong> — ${esc(item.message)}</div>`
          )
          .join("");
        state.selectedUploadFiles = [];
        fileInput.value = "";
        renderSelectedFiles();
      } catch {
        resultsBox.innerHTML = `<div class="alert alert-error">Unexpected response from server.</div>`;
      }
    };
    xhr.onerror = () => {
      uploadSubmitBtn.disabled = false;
      bar.classList.remove("indeterminate");
      resultsBox.innerHTML = `<div class="alert alert-error">Network error while uploading files.</div>`;
    };
    xhr.send(formData);
  });

  /* ---------------- 3. My Documents ---------------- */
  async function loadDocumentsTable() {
    const search = document.getElementById("docSearchInput").value.trim();
    const docType = document.getElementById("docTypeFilter").value;
    const params = new URLSearchParams();
    if (search) params.set("search", search);
    if (docType && docType !== "all") params.set("document_type", docType);

    const wrap = document.getElementById("documentsTableWrap");
    try {
      const data = await apiFetch(`/api/documents?${params.toString()}`);
      state.documents = data.documents || [];
      if (!state.documents.length) {
        wrap.innerHTML = `<div class="alert alert-info">No documents yet. Upload an invoice or purchase order to get started.</div>`;
        return;
      }
      wrap.innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Document ID</th>
              <th>Filename</th>
              <th>Type</th>
              <th>Vendor</th>
              <th>Invoice #</th>
              <th>Upload Date</th>
              <th>Status</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            ${state.documents
              .map(
                (d) => `
              <tr>
                <td><strong>${esc(d.document_id)}</strong></td>
                <td>${esc(d.file_name)}</td>
                <td>${esc(friendlyDocType(d.document_type))}</td>
                <td>${esc(d.vendor_name || "—")}</td>
                <td>${esc(d.invoice_number || "—")}</td>
                <td>${esc((d.upload_timestamp || "").slice(0, 16).replace("T", " "))}</td>
                <td>${statusPill(d.processing_status)}</td>
                <td>
                  <button type="button" class="btn btn-sm" data-view-doc="${esc(d.document_id)}">View</button>
                  <button type="button" class="btn btn-sm" data-reprocess-doc="${esc(d.document_id)}">Reprocess</button>
                  <button type="button" class="btn btn-sm btn-danger" data-delete-doc="${esc(d.document_id)}">Delete</button>
                </td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>`;

      wrap.querySelectorAll("[data-view-doc]").forEach((b) =>
        b.addEventListener("click", () => viewDocumentDetail(b.dataset.viewDoc))
      );
      wrap.querySelectorAll("[data-reprocess-doc]").forEach((b) =>
        b.addEventListener("click", () => reprocessDocument(b.dataset.reprocessDoc))
      );
      wrap.querySelectorAll("[data-delete-doc]").forEach((b) =>
        b.addEventListener("click", () => deleteDocument(b.dataset.deleteDoc))
      );
    } catch (err) {
      wrap.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  async function viewDocumentDetail(docId) {
    const panel = document.getElementById("documentDetailPanel");
    const title = document.getElementById("detailTitle");
    const meta = document.getElementById("detailMeta");
    const pagesBox = document.getElementById("detailPages");
    try {
      const detail = await apiFetch(`/api/documents/${encodeURIComponent(docId)}`);
      const d = detail.document;
      title.textContent = `${d.file_name} (${d.document_id})`;
      meta.innerHTML = `
        <p>${statusWithMeaning(d.processing_status)}</p>
        <p class="muted-text">
          Type: <strong>${esc(friendlyDocType(d.document_type))}</strong> |
          Vendor: <strong>${esc(d.vendor_name || "Not extracted")}</strong> |
          Invoice #: <strong>${esc(d.invoice_number || "—")}</strong> |
          PO #: <strong>${esc(d.po_number || "—")}</strong>
        </p>
        ${d.ocr_used ? `<div class="alert alert-info">Text was extracted from a scanned document or image.</div>` : ""}
        ${d.error_message ? `<div class="alert alert-error">${esc(d.error_message)}</div>` : ""}`;
      pagesBox.innerHTML = detail.pages.length
        ? detail.pages
            .map(
              (p) => `
            <details ${p.page_number === 1 ? "open" : ""}>
              <summary>Page ${esc(p.page_number)}</summary>
              <pre>${esc(p.cleaned_text || "[No readable text extracted]")}</pre>
            </details>`
            )
            .join("")
        : `<div class="alert alert-info">No readable text stored for this document.</div>`;
      panel.hidden = false;
      panel.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      document.getElementById("documentsFeedback").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  async function reprocessDocument(docId) {
    const fb = document.getElementById("documentsFeedback");
    fb.innerHTML = loaderHtml(`Re-reading ${docId}...`, "Extracting text and refreshing the search index.");
    try {
      await apiFetch(`/api/documents/${encodeURIComponent(docId)}/reprocess`, { method: "POST" });
      fb.innerHTML = `<div class="alert alert-success">Document ${esc(docId)} was reprocessed and is ready to search.</div>`;
      await loadDocumentsTable();
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  async function deleteDocument(docId) {
    if (!window.confirm(`Delete ${docId}? This removes the file and its search data.`)) return;
    const fb = document.getElementById("documentsFeedback");
    try {
      await apiFetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      fb.innerHTML = `<div class="alert alert-success">Deleted ${esc(docId)}.</div>`;
      document.getElementById("documentDetailPanel").hidden = true;
      await loadDocumentsTable();
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  document.getElementById("docSearchInput").addEventListener("input", loadDocumentsTable);
  document.getElementById("docTypeFilter").addEventListener("change", loadDocumentsTable);
  document.getElementById("closeDetailBtn").addEventListener("click", () => {
    document.getElementById("documentDetailPanel").hidden = true;
  });
  document.getElementById("rebuildIndexBtn").addEventListener("click", async () => {
    const fb = document.getElementById("documentsFeedback");
    try {
      const res = await apiFetch("/api/documents/rebuild-index", { method: "POST" });
      fb.innerHTML = `<div class="alert alert-success">Search index refreshed (${esc(res.chunk_count)} sections indexed).</div>`;
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });

  document.getElementById("clearAllDocsBtn").addEventListener("click", async () => {
    if (!window.confirm("Clear ALL uploaded documents, extracted details, and verification reports? This cannot be undone.")) {
      return;
    }
    const fb = document.getElementById("documentsFeedback");
    fb.innerHTML = loaderHtml("Clearing all documents...", "Removing files, extracted data, and search index entries.");
    try {
      const res = await apiFetch("/api/documents", { method: "DELETE" });
      document.getElementById("documentDetailPanel").hidden = true;
      fb.innerHTML = `<div class="alert alert-success">Cleared ${esc(res.deleted_count)} document(s) from InvoiceGuard.</div>`;
      await loadDocumentsTable();
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });

  /* ---------------- 4. Ask Questions (RAG Chat) ---------------- */
  async function populateDocumentSelects() {
    const data = await apiFetch("/api/documents");
    const indexed = (data.documents || []).filter((d) => d.processing_status === "Indexed");

    const chatScope = document.getElementById("chatDocScope");
    chatScope.innerHTML =
      `<option value="ALL">All Uploaded Documents</option>` +
      indexed
        .map((d) => `<option value="${esc(d.document_id)}">${esc(d.file_name)} (${esc(friendlyDocType(d.document_type))})</option>`)
        .join("");

    const extractSelect = document.getElementById("extractDocSelect");
    extractSelect.innerHTML = indexed.length
      ? indexed.map((d) => `<option value="${esc(d.document_id)}">${esc(d.file_name)} (${esc(d.document_id)})</option>`).join("")
      : `<option value="">No indexed documents yet</option>`;

    const verifyInv = document.getElementById("verifyInvoiceSelect");
    const invCandidates = indexed.filter((d) => d.document_type === "invoice");
    const invList = invCandidates.length ? invCandidates : indexed;
    verifyInv.innerHTML = invList.length
      ? invList.map((d) => `<option value="${esc(d.document_id)}">${esc(d.file_name)} (${esc(d.document_id)})</option>`).join("")
      : `<option value="">No indexed documents yet</option>`;

    const verifyPo = document.getElementById("verifyPoSelect");
    verifyPo.innerHTML =
      `<option value="AUTO">Match automatically by PO number (if available)</option>` +
      indexed
        .map((d) => `<option value="${esc(d.document_id)}">${esc(d.file_name)} — ${esc(friendlyDocType(d.document_type))}</option>`)
        .join("");
  }

  function appendChatBubble(role, text, citations = [], chunks = []) {
    const box = document.getElementById("chatMessages");
    const citeHtml = citations.length
      ? `<div class="citations">${citations.map((c) => `<span class="citation-pill">📄 ${esc(c)}</span>`).join("")}</div>`
      : "";
    const chunksHtml = chunks.length
      ? `<details>
          <summary>View Matching Document Excerpts (${chunks.length})</summary>
          ${chunks
            .map(
              (ch) => `
            <p class="muted-text" style="margin:8px 0 4px;">
              <strong>${esc(ch.file_name)}</strong> — Page ${esc(ch.page_ref)}
            </p>
            <pre>${esc(ch.text)}</pre>`
            )
            .join("")}
        </details>`
      : "";
    box.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-bubble ${esc(role)}">
        <div class="chat-role">${role === "user" ? "You" : "InvoiceGuard Assistant"}</div>
        <div class="chat-text">${esc(text)}</div>
        ${citeHtml}
        ${chunksHtml}
      </div>`
    );
    box.lastElementChild.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function refreshChatThreads() {
    const select = document.getElementById("chatThreadSelect");
    const data = await apiFetch("/api/chat/threads");
    const threads = data.threads || [];
    const hasCurrent = threads.some((t) => t.thread_id === state.chatThreadId);
    let optionsHtml = hasCurrent
      ? ""
      : `<option value="${esc(state.chatThreadId)}">Current New Conversation</option>`;
    optionsHtml += threads
      .map(
        (t) =>
          `<option value="${esc(t.thread_id)}">${esc(t.title)} (${esc(Math.ceil((t.message_count || 0) / 2))} Q&amp;A)</option>`
      )
      .join("");
    select.innerHTML = optionsHtml;
    select.value = state.chatThreadId;
  }

  async function loadThreadMessages(threadId) {
    state.chatThreadId = threadId;
    const box = document.getElementById("chatMessages");
    box.innerHTML = "";
    const hist = await apiFetch(`/api/chat/history?thread_id=${encodeURIComponent(threadId)}`);
    if (!hist.messages.length) {
      box.innerHTML = `<div class="alert alert-info">Ask a question about your uploaded documents, or try a suggested question above.</div>`;
    } else {
      hist.messages.forEach((m) => appendChatBubble(m.role, m.content));
    }
    await refreshChatThreads();
  }

  async function loadChatPage() {
    await populateDocumentSelects();
    await loadThreadMessages(state.chatThreadId);
  }

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("chatInput").value = btn.dataset.question;
      document.getElementById("chatInput").focus();
    });
  });

  document.getElementById("chatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("chatInput");
    const question = input.value.trim();
    if (!question) return;

    const box = document.getElementById("chatMessages");
    if (box.querySelector(".alert-info")) box.innerHTML = "";

    appendChatBubble("user", question);
    input.value = "";

    const sendBtn = document.getElementById("chatSendBtn");
    sendBtn.disabled = true;
    sendBtn.textContent = "Searching...";

    const loadingBubble = document.createElement("div");
    loadingBubble.className = "chat-bubble assistant";
    loadingBubble.innerHTML = loaderHtml("Searching your documents...", "Finding matching pages and preparing your answer.");
    box.appendChild(loadingBubble);
    loadingBubble.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
      const res = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          document_id: document.getElementById("chatDocScope").value,
          document_type: document.getElementById("chatDocType").value,
          thread_id: state.chatThreadId,
        }),
      });
      loadingBubble.remove();
      appendChatBubble("assistant", res.answer, res.citations, res.chunks);
      await refreshChatThreads();
    } catch (err) {
      loadingBubble.remove();
      appendChatBubble("assistant", err.message);
    } finally {
      sendBtn.disabled = false;
      sendBtn.textContent = "Ask Question";
    }
  });

  document.getElementById("clearChatBtn").addEventListener("click", async () => {
    // Keep the previous thread saved in memory and start a brand-new thread
    const newThreadId = `invoiceguard_chat_${Date.now()}`;
    await loadThreadMessages(newThreadId);
  });

  document.getElementById("chatThreadSelect").addEventListener("change", async (e) => {
    if (e.target.value) {
      await loadThreadMessages(e.target.value);
    }
  });

  document.getElementById("deleteChatThreadBtn").addEventListener("click", async () => {
    const targetId = state.chatThreadId;
    await apiFetch(`/api/chat/clear?thread_id=${encodeURIComponent(targetId)}`, { method: "POST" });
    const threadsData = await apiFetch("/api/chat/threads");
    const remaining = threadsData.threads || [];
    const nextId = remaining.length ? remaining[0].thread_id : `invoiceguard_chat_${Date.now()}`;
    await loadThreadMessages(nextId);
  });

  document.getElementById("exportChatBtn").addEventListener("click", async () => {
    const hist = await apiFetch(`/api/chat/history?thread_id=${encodeURIComponent(state.chatThreadId)}`);
    if (!hist.messages.length) {
      window.alert("No messages in this conversation yet to export.");
      return;
    }
    const text = hist.messages
      .map((m) => `${m.role === "user" ? "User" : "InvoiceGuard"}:\n${m.content}\n`)
      .join("\n---\n\n");
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.chatThreadId}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  });

  /* ---------------- Voice Input (Whisper) ---------------- */
  let mediaRecorder = null;
  let audioChunks = [];
  const voiceBtn = document.getElementById("voiceRecordBtn");
  const voiceStatus = document.getElementById("voiceStatus");

  voiceBtn.addEventListener("click", async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      voiceStatus.hidden = false;
      voiceStatus.className = "alert alert-warning";
      voiceStatus.textContent = "Voice recording is not supported in this browser. Please type your question.";
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) audioChunks.push(event.data);
      };

      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        voiceBtn.classList.remove("btn-recording");
        voiceBtn.textContent = "🎤 Speak";
        voiceBtn.disabled = true;
        voiceStatus.hidden = false;
        voiceStatus.className = "";
        voiceStatus.innerHTML = loaderHtml("Reading your voice with Whisper...", "Converting speech into text.");

        try {
          const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
          const fd = new FormData();
          fd.append("audio", blob, "voice.webm");
          const res = await apiFetch("/api/voice/transcribe", { method: "POST", body: fd });
          if (res.text) {
            const input = document.getElementById("chatInput");
            input.value = res.text;
            input.focus();
            voiceStatus.hidden = true;
          } else {
            voiceStatus.className = "alert alert-warning";
            voiceStatus.textContent = "No speech was detected. Please try speaking again.";
          }
        } catch (err) {
          voiceStatus.className = "alert alert-error";
          voiceStatus.textContent = err.message;
        } finally {
          voiceBtn.disabled = false;
        }
      };

      mediaRecorder.start();
      voiceBtn.classList.add("btn-recording");
      voiceBtn.textContent = "⏹ Stop";
      voiceStatus.hidden = false;
      voiceStatus.className = "alert alert-info";
      voiceStatus.textContent = "Listening... Click Stop when you finish speaking.";
    } catch {
      voiceStatus.hidden = false;
      voiceStatus.className = "alert alert-warning";
      voiceStatus.textContent = "Microphone access was blocked. Please allow microphone permission or type your question.";
    }
  });

  /* ---------------- 5. Extract Invoice Details ---------------- */
  async function loadExtractPage() {
    await populateDocumentSelects();
    const docId = document.getElementById("extractDocSelect").value;
    if (docId) {
      await loadDocumentPreviewAndExtraction(docId);
    }
  }

  function setPreviewMode(mode) {
    const visualEl = document.getElementById("extractPreviewVisual");
    const textEl = document.getElementById("extractPreviewText");
    const visBtn = document.getElementById("previewVisualBtn");
    const txtBtn = document.getElementById("previewTextBtn");
    const isVisual = mode === "visual";
    visualEl.hidden = !isVisual;
    textEl.hidden = isVisual;
    visBtn.classList.toggle("btn-primary", isVisual);
    txtBtn.classList.toggle("btn-primary", !isVisual);
  }

  document.getElementById("previewVisualBtn").addEventListener("click", () => setPreviewMode("visual"));
  document.getElementById("previewTextBtn").addEventListener("click", () => setPreviewMode("text"));

  async function loadDocumentPreviewAndExtraction(docId) {
    const layout = document.getElementById("extractLayout");
    const visualBox = document.getElementById("extractPreviewVisual");
    const previewBox = document.getElementById("extractPreviewText");
    const openLink = document.getElementById("previewOpenLink");
    const summaryBox = document.getElementById("extractSummaryContent");
    try {
      const detail = await apiFetch(`/api/documents/${encodeURIComponent(docId)}`);
      const doc = detail.document;
      const fileUrl = `/api/documents/${encodeURIComponent(docId)}/file`;
      const ext = (doc.file_name || "").split(".").pop().toLowerCase();

      layout.hidden = false;
      openLink.href = fileUrl;
      previewBox.textContent =
        detail.pages.map((p) => `--- Page ${p.page_number} ---\n${p.cleaned_text}`).join("\n\n") ||
        "No readable text extracted.";

      if (ext === "pdf") {
        visualBox.innerHTML = `<iframe src="${fileUrl}" class="pdf-preview-frame" title="PDF Preview"></iframe>`;
        setPreviewMode("visual");
      } else if (["png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"].includes(ext)) {
        visualBox.innerHTML = `<img src="${fileUrl}" class="img-preview" alt="${esc(doc.file_name)}" />`;
        setPreviewMode("visual");
      } else {
        visualBox.innerHTML = `<div class="alert alert-info" style="margin:16px;">Visual preview is available for PDFs and images. Showing extracted text for <strong>${esc(doc.file_name)}</strong>.</div>`;
        setPreviewMode("text");
      }

      if (detail.extracted_invoice) {
        renderExtractedInvoice(detail.extracted_invoice);
      } else {
        summaryBox.innerHTML = `<div class="alert alert-info">Click <strong>Extract Invoice Details</strong> to read the fields and line items from this document.</div>`;
      }
    } catch (err) {
      document.getElementById("extractFeedback").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  function renderExtractedInvoice(inv) {
    const box = document.getElementById("extractSummaryContent");
    const missingHtml = inv.missing_fields && inv.missing_fields.length
      ? `<div class="alert alert-warning"><strong>Missing Information:</strong> ${esc(inv.missing_fields.map((f) => f.replace(/_/g, " ")).join(", "))}</div>`
      : `<div class="alert alert-success">All essential invoice fields were found.</div>`;

    const linesHtml = inv.line_items && inv.line_items.length
      ? `<div class="table-wrap">
          <table>
            <thead><tr><th>Description</th><th>Qty</th><th>Unit Price</th><th>Tax</th><th>Total</th></tr></thead>
            <tbody>
              ${inv.line_items
                .map(
                  (li) => `
                <tr>
                  <td>${esc(li.description || "—")}</td>
                  <td>${esc(li.quantity ?? "—")}</td>
                  <td>${esc(li.unit_price ?? "—")}</td>
                  <td>${esc(li.tax_amount ?? "—")}</td>
                  <td>${esc(li.line_total ?? "—")}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>`
      : `<div class="alert alert-warning">No individual line items were found on this document.</div>`;

    box.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Vendor</div><div class="kpi-value" style="font-size:1.05rem;">${esc(inv.vendor_name || "Not found")}</div></div>
        <div class="kpi-card"><div class="kpi-label">Invoice #</div><div class="kpi-value" style="font-size:1.05rem;">${esc(inv.invoice_number || "Not found")}</div></div>
        <div class="kpi-card"><div class="kpi-label">PO #</div><div class="kpi-value" style="font-size:1.05rem;">${esc(inv.purchase_order_number || "Not listed")}</div></div>
        <div class="kpi-card"><div class="kpi-label">Total Amount</div><div class="kpi-value" style="font-size:1.05rem;">${esc(inv.currency || "")} ${esc(inv.grand_total ?? "Not found")}</div></div>
      </div>
      <p class="muted-text">
        <strong>Invoice Date:</strong> ${esc(inv.invoice_date || "—")} |
        <strong>Due Date:</strong> ${esc(inv.due_date || "—")} |
        <strong>Subtotal:</strong> ${esc(inv.subtotal ?? "—")} |
        <strong>Tax:</strong> ${esc(inv.tax_amount ?? "—")}
      </p>
      ${missingHtml}
      <h4>Line Items (${(inv.line_items || []).length})</h4>
      ${linesHtml}`;
  }

  document.getElementById("extractDocSelect").addEventListener("change", (e) => {
    if (e.target.value) loadDocumentPreviewAndExtraction(e.target.value);
  });

  document.getElementById("extractBtn").addEventListener("click", async () => {
    const docId = document.getElementById("extractDocSelect").value;
    const fb = document.getElementById("extractFeedback");
    if (!docId) return;
    const btn = document.getElementById("extractBtn");
    btn.disabled = true;
    btn.textContent = "Reading Invoice Details...";
    fb.innerHTML = loaderHtml("Parsing invoice details...", "Reading vendor, invoice number, dates, totals, and line items.");
    try {
      const inv = await apiFetch("/api/invoices/extract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: docId,
          force_reextract: document.getElementById("extractForceCheck").checked,
        }),
      });
      fb.innerHTML = `<div class="alert alert-success">Invoice details extracted and saved.</div>`;
      renderExtractedInvoice(inv);
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Extract Invoice Details";
    }
  });

  /* ---------------- 6. Verify Invoice ---------------- */
  function renderVerifySteps(activeStep) {
    const steps = [
      "1. Upload Invoice",
      "2. Extract Details",
      "3. Match PO",
      "4. Run Checks",
      "5. Review Results",
      "6. Download Report",
    ];
    document.getElementById("verifyStepsBar").innerHTML = steps
      .map((label, i) => {
        const num = i + 1;
        const cls = num < activeStep ? "done" : num === activeStep ? "active" : "";
        return `<div class="step-box ${cls}">${esc(label)}</div>`;
      })
      .join("");
  }

  function renderVerificationReport(rep) {
    renderVerifySteps(5);
    const box = document.getElementById("verifyResultsContainer");
    box.hidden = false;

    const arithHtml = (rep.arithmetic_checks || [])
      .map(
        (c) => `
        <div class="check-card">
          <div class="check-top">
            <strong>${esc(c.check_name)}</strong>
            ${statusWithMeaning(c.status)}
          </div>
          <div class="muted-text">Expected: <strong>${esc(c.expected || "—")}</strong> | Found: <strong>${esc(c.actual || "—")}</strong></div>
          <div>${esc(c.explanation)}</div>
        </div>`
      )
      .join("");

    const poItemsHtml = (rep.po_comparison?.item_comparisons || [])
      .map(
        (item) => `
        <div class="check-card">
          <div class="check-top">
            <strong>${esc(item.description)}</strong>
            ${statusWithMeaning(item.status)}
          </div>
          <div class="muted-text">
            PO Qty: ${esc(item.po_qty || "—")} | Invoice Qty: ${esc(item.invoice_qty || "—")} |
            PO Price: ${esc(item.po_unit_price || "—")} | Invoice Price: ${esc(item.invoice_unit_price || "—")}
          </div>
          <div>${esc(item.explanation)}</div>
        </div>`
      )
      .join("");

    box.innerHTML = `
      <div class="card">
        <div class="card-head">
          <h3>Verification Result — ${esc(rep.file_name)}</h3>
          <div>${statusWithMeaning(rep.overall_status)}</div>
        </div>
        <div class="alert alert-info"><strong>Recommended Next Action:</strong> ${esc(rep.recommended_next_action)}</div>
        <p class="muted-text">${esc(rep.advisory_notice)}</p>

        <div class="action-row" style="margin-bottom: 16px;">
          <a href="/api/reports/${encodeURIComponent(rep.document_id)}/download/pdf" class="btn btn-primary">Download Report (PDF)</a>
          <a href="/api/reports/${encodeURIComponent(rep.document_id)}/download/json" class="btn btn-secondary">Download Report (JSON)</a>
        </div>

        <h4>1. Invoice Math &amp; Totals</h4>
        ${arithHtml}

        <h4>2. Purchase Order Match</h4>
        <div class="check-card">
          <div class="check-top">
            <strong>Purchase Order Comparison</strong>
            ${statusWithMeaning(rep.po_comparison.status)}
          </div>
          <div>${esc(rep.po_comparison.summary)}</div>
        </div>
        ${poItemsHtml}

        <h4>3. Duplicate Check</h4>
        <div class="check-card">
          <div class="check-top">
            <strong>Duplicate Detection</strong>
            ${statusWithMeaning(rep.duplicate_check.status)}
          </div>
          <div>${esc(rep.duplicate_check.summary)}</div>
        </div>
      </div>`;
  }

  async function loadVerifyPage() {
    await populateDocumentSelects();
    renderVerifySteps(3);
    const invId = document.getElementById("verifyInvoiceSelect").value;
    const box = document.getElementById("verifyResultsContainer");
    box.hidden = true;
    if (invId) {
      try {
        const rep = await apiFetch(`/api/reports/${encodeURIComponent(invId)}`);
        renderVerificationReport(rep);
      } catch {
        // No saved report yet
      }
    }
  }

  document.getElementById("verifyBtn").addEventListener("click", async () => {
    const invId = document.getElementById("verifyInvoiceSelect").value;
    const poId = document.getElementById("verifyPoSelect").value;
    const fb = document.getElementById("verifyFeedback");
    if (!invId) return;

    const btn = document.getElementById("verifyBtn");
    btn.disabled = true;
    btn.textContent = "Verifying Invoice...";
    fb.innerHTML = loaderHtml("Verifying invoice...", "Checking calculations, purchase order match, and duplicate records.");
    renderVerifySteps(4);

    try {
      const rep = await apiFetch("/api/invoices/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ invoice_document_id: invId, po_document_id: poId }),
      });
      renderVerificationReport(rep);
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Compare with Purchase Order & Verify Invoice";
    }
  });

  /* ---------------- 7. Evaluation ---------------- */
  async function loadEvaluationPage() {
    try {
      const ev = await apiFetch("/api/evaluation");
      document.getElementById("evalKpis").innerHTML = [
        ["Documents Ready", `${ev.indexed_documents} / ${ev.total_documents}`, "Successfully processed"],
        ["Invoices Extracted", ev.extracted_invoices_count, "Structured JSON saved"],
        ["Verification Reports", ev.verification_reports_count, "Completed checks"],
        ["Search Index Sections", ev.indexed_chunks_count, "Stored in ChromaDB"],
      ]
        .map(
          ([label, val, hint]) => `
          <div class="kpi-card">
            <div class="kpi-label">${esc(label)}</div>
            <div class="kpi-value">${esc(val)}</div>
            <div class="kpi-hint">${esc(hint)}</div>
          </div>`
        )
        .join("");

      document.getElementById("evalFieldCoverage").innerHTML = ev.extracted_invoices_count
        ? `<table>
            <thead><tr><th>Field</th><th>Present</th><th>Coverage</th></tr></thead>
            <tbody>
              ${ev.field_coverage
                .map(
                  (f) => `<tr><td>${esc(f.label)}</td><td>${esc(f.present_count)} / ${esc(f.total_count)}</td><td>${esc(f.coverage_pct)}%</td></tr>`
                )
                .join("")}
            </tbody>
          </table>`
        : `<div class="alert alert-info">No extracted invoices yet.</div>`;

      document.getElementById("evalOutcomes").innerHTML = ev.verification_reports_count
        ? `<table>
            <thead><tr><th>Outcome</th><th>Count</th></tr></thead>
            <tbody>
              ${ev.verification_outcomes
                .map((o) => `<tr><td>${statusPill(o.status)}</td><td>${esc(o.count)}</td></tr>`)
                .join("")}
            </tbody>
          </table>`
        : `<div class="alert alert-info">No verification reports generated yet.</div>`;
    } catch (err) {
      document.getElementById("evalKpis").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  document.getElementById("refreshEvalBtn").addEventListener("click", loadEvaluationPage);

  document.getElementById("evalGtBtn").addEventListener("click", async () => {
    const fileEl = document.getElementById("evalGtFile");
    const out = document.getElementById("evalGtResults");
    if (!fileEl.files || !fileEl.files.length) {
      out.innerHTML = `<div class="alert alert-warning">Please select a ground-truth JSON file first.</div>`;
      return;
    }
    const fd = new FormData();
    fd.append("file", fileEl.files[0]);
    try {
      const res = await apiFetch("/api/evaluation/ground-truth", { method: "POST", body: fd });
      out.innerHTML = `
        <div class="alert alert-info">
          <strong>Measured Field Accuracy:</strong>
          ${res.accuracy_pct !== null ? `${esc(res.accuracy_pct)}% (${esc(res.matched_fields)}/${esc(res.compared_fields)})` : "No comparable extracted documents found."}
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Document ID</th><th>Status</th><th>Matched Fields</th></tr></thead>
            <tbody>
              ${res.rows
                .map((r) => `<tr><td>${esc(r.document_id)}</td><td>${esc(r.status)}</td><td>${esc(r.matched_fields)} / ${esc(r.compared_fields)}</td></tr>`)
                .join("")}
            </tbody>
          </table>
        </div>`;
    } catch (err) {
      out.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });

  /* ---------------- API Key Modal ---------------- */
  const apiKeyModal = document.getElementById("apiKeyModal");
  document.getElementById("openApiKeyModalBtn").addEventListener("click", () => {
    document.getElementById("apiKeyFeedback").innerHTML = "";
    apiKeyModal.hidden = false;
    document.getElementById("apiKeyInput").focus();
  });
  document.getElementById("closeApiKeyModalBtn").addEventListener("click", () => {
    apiKeyModal.hidden = true;
  });
  apiKeyModal.addEventListener("click", (e) => {
    if (e.target === apiKeyModal) apiKeyModal.hidden = true;
  });
  document.getElementById("apiKeyForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("apiKeyFeedback");
    const btn = document.getElementById("saveApiKeyBtn");
    const apiKey = document.getElementById("apiKeyInput").value.trim();
    const modelName = document.getElementById("apiModelInput").value.trim();
    btn.disabled = true;
    try {
      await apiFetch("/api/settings/api-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: apiKey, model_name: modelName || null }),
      });
      document.getElementById("apiKeyInput").value = "";
      fb.innerHTML = `<div class="alert alert-success">Gemini API key updated and active.</div>`;
      await loadHealth();
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  });

  /* ---------------- Page Lifecycle ---------------- */
  function onPageEnter(page) {
    if (page === "dashboard") loadDashboard();
    else if (page === "documents") loadDocumentsTable();
    else if (page === "chat") loadChatPage();
    else if (page === "extract") loadExtractPage();
    else if (page === "verify") loadVerifyPage();
    else if (page === "evaluation") loadEvaluationPage();
  }

  loadHealth();
  const initialHash = window.location.hash.replace("#", "");
  navigateTo(initialHash || "dashboard");
})();
