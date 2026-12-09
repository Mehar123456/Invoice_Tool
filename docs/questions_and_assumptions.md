# Questions & Assumptions — City Council Accounts Team

## 1. Questions I Would Ask the City Council Before Production Rollout

1. **Duplicate Payment Definition & ERP History**
   - *Question:* Should duplicate detection check only newly uploaded batches, or must it query your existing ERP / payment ledger for invoices already paid in previous months? Also, how should credit notes or partial/staged invoices with similar totals be treated?
   - *Why it matters:* Last month's duplicate payment happened across the payment workflow; a local tool without ERP history can only catch duplicates within its own workspace.
2. **Purchase Order (PO) & Approval Thresholds**
   - *Question:* Are all supplier invoices required to have a matching Purchase Order, or is there a threshold (e.g., under £250) where non-PO invoices are allowed? What rounding tolerance (e.g., £0.01 vs £0.05) is acceptable on VAT/tax calculations?
3. **Document Formats & Scan Quality**
   - *Question:* What proportion of weekly invoices arrive as low-DPI/skewed scans or handwritten receipts versus digital PDFs, and do multi-page invoices ever combine multiple supplier invoices in one PDF?
4. **Data Privacy, Retention & Audit Trail**
   - *Question:* Can invoice text be sent to a cloud LLM API (Google Gemini) under your council's data-protection policy, or is an on-premises model required? How long must extracted JSON and verification reports be retained for audit?
5. **Day-to-Day Clerk Workflow**
   - *Question:* When an invoice is flagged as `WARNING` or `FAIL`, what downstream action should the clerk take (e.g., export PDF report to attach to the payment system, or email the supplier)?

---

## 2. Assumptions I Made (Where Answers Were Not Provided)

1. **Human-in-the-Loop Decision Support Only:** Assumed the tool should **never** auto-approve invoices or trigger payments. Every check ends in a clear `PASS` / `WARNING` / `FAIL` recommendation for a human clerk.
2. **Deterministic Math Over AI Math:** Assumed LLMs should never be trusted for financial arithmetic. Gemini extracts unstructured fields into JSON, while Python `Decimal` handles all line-item, subtotal, tax, grand-total, and PO comparisons.
3. **Rounding Tolerance:** Assumed a default `ROUNDING_TOLERANCE=0.02` (configurable in `.env`) to allow minor penny rounding differences without false alarms.
4. **Duplicate Detection Scope:** Assumed duplicate checks operate across all documents currently stored in the InvoiceGuard workspace using two levels:
   - Exact file match (`SHA-256` hash) → `FAIL`
   - Business-level match (normalized vendor name + normalized invoice number, or same vendor + date + currency + grand total) → `WARNING` for human review
5. **Missing Fields Stay Null:** Assumed it is safer to leave unreadable/absent fields as `null` and flag them in `missing_fields` than to let the AI guess.
6. **Single-User Local Persistence:** Assumed a local-first workspace (JSON registry + local ChromaDB + local uploads) is sufficient for the prototype/challenge, with no external ERP or multi-user database lock required yet.
