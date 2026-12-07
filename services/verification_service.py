"""Deterministic Decimal-based invoice arithmetic verification and PO matching."""

from decimal import Decimal, InvalidOperation
import re

from schemas.invoice import ExtractedInvoiceData, InvoiceLineItem
from schemas.verification import (
    ArithmeticCheckResult,
    CheckStatus,
    POMatchItem,
    POMatchResult,
)


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", " ", value.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_vendor(value: str | None) -> str:
    tokens = _normalize_text(value).split()
    suffixes = {"ltd", "limited", "inc", "llc", "corp", "corporation", "co", "pvt", "plc"}
    filtered = [tok for tok in tokens if tok not in suffixes]
    return " ".join(filtered or tokens)


def _normalize_code(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _fmt_money(amount: Decimal | None, currency: str | None = None) -> str | None:
    if amount is None:
        return None
    quantized = f"{amount.quantize(Decimal('0.01'))}"
    return f"{quantized} {currency}".strip() if currency else quantized


def _parse_tolerance(tolerance: str | Decimal) -> Decimal:
    try:
        return Decimal(str(tolerance))
    except InvalidOperation:
        return Decimal("0.02")


def verify_invoice_arithmetic(
    invoice: ExtractedInvoiceData,
    *,
    rounding_tolerance: str | Decimal = "0.02",
) -> list[ArithmeticCheckResult]:
    """Run deterministic Decimal arithmetic and consistency checks on an extracted invoice."""
    tol = _parse_tolerance(rounding_tolerance)
    currency = invoice.currency
    checks: list[ArithmeticCheckResult] = []

    # 1. Negative / unexpected values check
    negative_fields: list[str] = []
    for field_name in ("subtotal", "tax_amount", "discount", "grand_total"):
        val = getattr(invoice, field_name)
        if val is not None and val < Decimal("0"):
            negative_fields.append(f"{field_name}={val}")
    for idx, item in enumerate(invoice.line_items, start=1):
        for field_name in ("quantity", "unit_price", "tax_amount", "line_total"):
            val = getattr(item, field_name)
            if val is not None and val < Decimal("0"):
                negative_fields.append(f"line_{idx}.{field_name}={val}")

    if negative_fields:
        checks.append(
            ArithmeticCheckResult(
                check_name="Non-negative values check",
                status="FAIL",
                expected=">= 0.00",
                actual=", ".join(negative_fields),
                explanation="Negative financial amounts or quantities require human investigation.",
            )
        )
    else:
        checks.append(
            ArithmeticCheckResult(
                check_name="Non-negative values check",
                status="PASS",
                expected=">= 0.00",
                actual="All present amounts >= 0",
                explanation="No unexpected negative values detected.",
            )
        )

    # 2. Line-item calculation checks (qty * unit_price == line_total)
    if not invoice.line_items:
        checks.append(
            ArithmeticCheckResult(
                check_name="Line-item calculations",
                status="WARNING",
                expected="At least 1 line item",
                actual="0 line items",
                explanation="No line items were extracted; individual line-item arithmetic could not be checked.",
            )
        )
    else:
        for idx, item in enumerate(invoice.line_items, start=1):
            label = item.description or f"Item {idx}"
            if item.quantity is not None and item.unit_price is not None and item.line_total is not None:
                base_expected = item.quantity * item.unit_price
                tax_inclusive_expected = (
                    base_expected + item.tax_amount if item.tax_amount is not None else None
                )
                diff_base = abs(base_expected - item.line_total)
                diff_tax_inc = (
                    abs(tax_inclusive_expected - item.line_total)
                    if tax_inclusive_expected is not None
                    else None
                )

                if diff_base <= tol or (diff_tax_inc is not None and diff_tax_inc <= tol):
                    matched_expected = (
                        tax_inclusive_expected
                        if (diff_tax_inc is not None and diff_tax_inc < diff_base)
                        else base_expected
                    )
                    checks.append(
                        ArithmeticCheckResult(
                            check_name=f"Line {idx} arithmetic ({label[:35]})",
                            status="PASS",
                            expected=_fmt_money(matched_expected, currency),
                            actual=_fmt_money(item.line_total, currency),
                            explanation="Quantity x unit price matches line total within tolerance.",
                        )
                    )
                else:
                    checks.append(
                        ArithmeticCheckResult(
                            check_name=f"Line {idx} arithmetic ({label[:35]})",
                            status="FAIL",
                            expected=_fmt_money(base_expected, currency),
                            actual=_fmt_money(item.line_total, currency),
                            explanation=(
                                f"Line {idx} mismatch: {item.quantity} x {item.unit_price} = "
                                f"{base_expected.quantize(Decimal('0.01'))}, but invoice shows {item.line_total}."
                            ),
                        )
                    )
            else:
                checks.append(
                    ArithmeticCheckResult(
                        check_name=f"Line {idx} arithmetic ({label[:35]})",
                        status="WARNING",
                        expected="quantity, unit_price, line_total",
                        actual="Incomplete line fields",
                        explanation="Insufficient line-item numeric fields to verify multiplication.",
                    )
                )

    # 3. Sum of line totals vs subtotal
    line_totals = [item.line_total for item in invoice.line_items if item.line_total is not None]
    if line_totals and invoice.subtotal is not None and len(line_totals) == len(invoice.line_items):
        sum_lines = sum(line_totals, Decimal("0"))
        if abs(sum_lines - invoice.subtotal) <= tol:
            checks.append(
                ArithmeticCheckResult(
                    check_name="Line items sum vs subtotal",
                    status="PASS",
                    expected=_fmt_money(sum_lines, currency),
                    actual=_fmt_money(invoice.subtotal, currency),
                    explanation="Sum of line totals matches invoice subtotal within tolerance.",
                )
            )
        else:
            checks.append(
                ArithmeticCheckResult(
                    check_name="Line items sum vs subtotal",
                    status="FAIL",
                    expected=_fmt_money(sum_lines, currency),
                    actual=_fmt_money(invoice.subtotal, currency),
                    explanation=(
                        f"Sum of line totals ({sum_lines.quantize(Decimal('0.01'))}) "
                        f"does not match subtotal ({invoice.subtotal})."
                    ),
                )
            )
    else:
        checks.append(
            ArithmeticCheckResult(
                check_name="Line items sum vs subtotal",
                status="WARNING",
                expected="Complete line totals and subtotal",
                actual="Missing subtotal or line totals",
                explanation="Cannot verify line-item sum against subtotal because fields are missing.",
            )
        )

    # 4. Tax consistency check (only when line taxes or rate + subtotal are explicitly present)
    line_taxes = [item.tax_amount for item in invoice.line_items if item.tax_amount is not None]
    if line_taxes and invoice.tax_amount is not None and len(line_taxes) == len(invoice.line_items):
        sum_tax = sum(line_taxes, Decimal("0"))
        tax_status: CheckStatus = "PASS" if abs(sum_tax - invoice.tax_amount) <= tol else "FAIL"
        checks.append(
            ArithmeticCheckResult(
                check_name="Line tax sum vs invoice tax",
                status=tax_status,
                expected=_fmt_money(sum_tax, currency),
                actual=_fmt_money(invoice.tax_amount, currency),
                explanation=(
                    "Sum of line tax amounts matches total tax."
                    if tax_status == "PASS"
                    else "Sum of line tax amounts differs from header tax amount."
                ),
            )
        )
    elif invoice.tax_amount is None:
        checks.append(
            ArithmeticCheckResult(
                check_name="Tax information check",
                status="WARNING",
                expected="Explicit tax amount (or 0.00)",
                actual="null",
                explanation="Tax amount was not extracted; no tax rate was assumed.",
            )
        )

    # 5. Subtotal + tax - discount vs grand total
    if invoice.grand_total is None:
        checks.append(
            ArithmeticCheckResult(
                check_name="Subtotal + tax - discount vs grand total",
                status="WARNING",
                expected="Grand total present",
                actual="null",
                explanation="Grand total is missing; final total calculation cannot be confirmed.",
            )
        )
    elif invoice.subtotal is not None:
        tax = invoice.tax_amount or Decimal("0")
        discount = invoice.discount or Decimal("0")
        expected_total = invoice.subtotal + tax - discount
        if abs(expected_total - invoice.grand_total) <= tol:
            checks.append(
                ArithmeticCheckResult(
                    check_name="Subtotal + tax - discount vs grand total",
                    status="PASS",
                    expected=_fmt_money(expected_total, currency),
                    actual=_fmt_money(invoice.grand_total, currency),
                    explanation="Subtotal + tax - discount matches grand total within tolerance.",
                )
            )
        else:
            checks.append(
                ArithmeticCheckResult(
                    check_name="Subtotal + tax - discount vs grand total",
                    status="FAIL",
                    expected=_fmt_money(expected_total, currency),
                    actual=_fmt_money(invoice.grand_total, currency),
                    explanation=(
                        f"Expected {expected_total.quantize(Decimal('0.01'))} "
                        f"(subtotal {invoice.subtotal} + tax {tax} - discount {discount}), "
                        f"but grand total is {invoice.grand_total}."
                    ),
                )
            )
    elif line_totals and len(line_totals) == len(invoice.line_items):
        # Some simple invoices omit subtotal and list lines + tax directly into grand_total.
        tax = invoice.tax_amount or Decimal("0")
        discount = invoice.discount or Decimal("0")
        expected_total = sum(line_totals, Decimal("0")) + tax - discount
        if abs(expected_total - invoice.grand_total) <= tol:
            checks.append(
                ArithmeticCheckResult(
                    check_name="Line sum + tax - discount vs grand total",
                    status="PASS",
                    expected=_fmt_money(expected_total, currency),
                    actual=_fmt_money(invoice.grand_total, currency),
                    explanation="Subtotal was omitted, and sum of lines + tax - discount matches grand total.",
                )
            )
        else:
            checks.append(
                ArithmeticCheckResult(
                    check_name="Line sum + tax - discount vs grand total",
                    status="FAIL",
                    expected=_fmt_money(expected_total, currency),
                    actual=_fmt_money(invoice.grand_total, currency),
                    explanation=(
                        f"Expected {expected_total.quantize(Decimal('0.01'))} from line items, "
                        f"but grand total is {invoice.grand_total}."
                    ),
                )
            )
    else:
        checks.append(
            ArithmeticCheckResult(
                check_name="Subtotal + tax - discount vs grand total",
                status="WARNING",
                expected="Subtotal or complete line items",
                actual="Missing subtotal",
                explanation="Subtotal is missing so grand total arithmetic could not be confirmed.",
            )
        )

    # 6. Currency presence check
    if not invoice.currency:
        checks.append(
            ArithmeticCheckResult(
                check_name="Currency consistency",
                status="WARNING",
                expected="Explicit currency code/symbol",
                actual="null",
                explanation="Currency was not explicitly detected on the invoice.",
            )
        )
    else:
        checks.append(
            ArithmeticCheckResult(
                check_name="Currency consistency",
                status="PASS",
                expected=invoice.currency,
                actual=invoice.currency,
                explanation=f"Currency preserved as {invoice.currency}.",
            )
        )

    return checks


def _find_matching_po_item(
    inv_item: InvoiceLineItem,
    po_items: list[InvoiceLineItem],
    used_indices: set[int],
) -> int | None:
    inv_code = _normalize_code(inv_item.item_code)
    inv_desc = _normalize_text(inv_item.description)

    if inv_code:
        for idx, po_item in enumerate(po_items):
            if idx in used_indices:
                continue
            if _normalize_code(po_item.item_code) == inv_code:
                return idx

    if inv_desc:
        for idx, po_item in enumerate(po_items):
            if idx in used_indices:
                continue
            po_desc = _normalize_text(po_item.description)
            if po_desc and (po_desc == inv_desc or inv_desc in po_desc or po_desc in inv_desc):
                return idx

    return None


def match_invoice_against_po(
    invoice: ExtractedInvoiceData,
    po: ExtractedInvoiceData | None,
    *,
    rounding_tolerance: str | Decimal = "0.02",
) -> POMatchResult:
    """Compare an extracted invoice against an extracted purchase order."""
    if po is None:
        return POMatchResult(
            status="WARNING",
            po_number_expected=invoice.purchase_order_number,
            summary=(
                "No purchase order document was matched or selected for comparison. "
                "Human review required if a PO is expected for this spend."
            ),
        )

    tol = _parse_tolerance(rounding_tolerance)
    inv_po_num = _normalize_code(invoice.purchase_order_number)
    po_num = _normalize_code(po.purchase_order_number or po.invoice_number)
    po_number_display = po.purchase_order_number or po.invoice_number

    has_fail = False
    has_warning = False

    # PO number check
    if not inv_po_num or not po_num:
        has_warning = True
    elif inv_po_num != po_num:
        has_fail = True

    # Vendor match
    vendor_match: bool | None = None
    inv_vendor = _normalize_vendor(invoice.vendor_name)
    po_vendor = _normalize_vendor(po.vendor_name)
    if inv_vendor and po_vendor:
        vendor_match = (
            inv_vendor == po_vendor or inv_vendor in po_vendor or po_vendor in inv_vendor
        )
        if not vendor_match:
            has_fail = True
    else:
        has_warning = True

    # Currency match
    currency_match: bool | None = None
    if invoice.currency and po.currency:
        currency_match = invoice.currency.strip().upper() == po.currency.strip().upper()
        if not currency_match:
            has_fail = True
    else:
        has_warning = True

    # Total difference
    total_diff_str: str | None = None
    if invoice.grand_total is not None and po.grand_total is not None:
        diff = invoice.grand_total - po.grand_total
        total_diff_str = _fmt_money(diff, invoice.currency or po.currency)
        if abs(diff) > tol:
            has_warning = True  # Highlight difference; line-item checks determine exact mismatches.

    # Line item comparisons
    item_comparisons: list[POMatchItem] = []
    used_po_indices: set[int] = set()
    extra_items: list[str] = []

    if not invoice.line_items or not po.line_items:
        has_warning = True
    else:
        for inv_item in invoice.line_items:
            label = inv_item.description or inv_item.item_code or "Unnamed item"
            match_idx = _find_matching_po_item(inv_item, po.line_items, used_po_indices)
            if match_idx is None:
                extra_items.append(label)
                has_fail = True
                item_comparisons.append(
                    POMatchItem(
                        description=label,
                        item_code=inv_item.item_code,
                        status="FAIL",
                        invoice_qty=str(inv_item.quantity) if inv_item.quantity is not None else None,
                        po_qty=None,
                        invoice_unit_price=str(inv_item.unit_price) if inv_item.unit_price is not None else None,
                        po_unit_price=None,
                        explanation="Extra invoice item not found on the purchase order.",
                    )
                )
                continue

            used_po_indices.add(match_idx)
            po_item = po.line_items[match_idx]

            qty_mismatch = (
                inv_item.quantity is not None
                and po_item.quantity is not None
                and abs(inv_item.quantity - po_item.quantity) > tol
            )
            price_mismatch = (
                inv_item.unit_price is not None
                and po_item.unit_price is not None
                and abs(inv_item.unit_price - po_item.unit_price) > tol
            )

            if qty_mismatch or price_mismatch:
                has_fail = True
                reasons = []
                if qty_mismatch:
                    reasons.append(f"quantity {inv_item.quantity} vs PO {po_item.quantity}")
                if price_mismatch:
                    reasons.append(f"unit price {inv_item.unit_price} vs PO {po_item.unit_price}")
                item_status: CheckStatus = "FAIL"
                explanation = "Mismatch: " + "; ".join(reasons)
            elif (
                inv_item.quantity is None
                or po_item.quantity is None
                or inv_item.unit_price is None
                or po_item.unit_price is None
            ):
                has_warning = True
                item_status = "WARNING"
                explanation = "Matched item description/code, but quantity or unit price is missing."
            else:
                item_status = "PASS"
                explanation = "Description, quantity, and unit price match PO."

            item_comparisons.append(
                POMatchItem(
                    description=label,
                    item_code=inv_item.item_code or po_item.item_code,
                    status=item_status,
                    invoice_qty=str(inv_item.quantity) if inv_item.quantity is not None else None,
                    po_qty=str(po_item.quantity) if po_item.quantity is not None else None,
                    invoice_unit_price=str(inv_item.unit_price) if inv_item.unit_price is not None else None,
                    po_unit_price=str(po_item.unit_price) if po_item.unit_price is not None else None,
                    explanation=explanation,
                )
            )

    missing_po_items: list[str] = []
    for idx, po_item in enumerate(po.line_items):
        if idx not in used_po_indices:
            label = po_item.description or po_item.item_code or f"PO item {idx + 1}"
            missing_po_items.append(label)
            has_warning = True

    overall: CheckStatus = "FAIL" if has_fail else ("WARNING" if has_warning else "PASS")
    if overall == "PASS":
        summary = f"Invoice matches PO {po_number_display or po.document_id} on vendor, currency, and line items."
    elif overall == "WARNING":
        summary = (
            f"PO comparison against {po_number_display or po.document_id} completed with warnings "
            "(incomplete fields or unbilled PO items)."
        )
    else:
        summary = f"PO comparison against {po_number_display or po.document_id} found confirmed mismatches."

    return POMatchResult(
        status=overall,
        po_document_id=po.document_id,
        po_number_expected=po_number_display,
        po_number_actual=invoice.purchase_order_number,
        vendor_match=vendor_match,
        currency_match=currency_match,
        total_difference=total_diff_str,
        item_comparisons=item_comparisons,
        missing_po_items=missing_po_items,
        extra_invoice_items=extra_items,
        summary=summary,
    )
