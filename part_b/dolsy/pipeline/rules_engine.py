"""Deterministic part of the go-live gate.

The LLM reads text (extractor, classifier); plain code applies thresholds and lookups. This engine:
  * computes chargeable weight (larger of actual and volumetric; PFT typical weight if both missing),
  * derives the reference reason codes and decision from extracted facts + classification + lookup flags,
  * is used to check golden labels are consistent, and as a 'rules only' reference in the report.
"""
from __future__ import annotations

from schemas import ClassifierOutput, ExtractorOutput, ListingInput
from schemas.rules import R, Decision, chargeable_weight_kg, is_fixable, is_overweight, owner_of

ORDER = list(R["reason_codes"])        # stable ordering for reports


def compute_weight(listing: ListingInput, ext: ExtractorOutput) -> float:
    actual = ext.total_weight_kg if ext.total_weight_kg is not None else listing.weight_kg
    dims = ext.dimensions_cm or listing.dimensions
    return chargeable_weight_kg(actual, dims.as_tuple() if dims else None, listing.pft_typical_weight_kg)


def reference_codes(listing: ListingInput, ext: ExtractorOutput, cls: ClassifierOutput) -> list[str]:
    codes = []
    if not listing.seller.tnc_accepted:
        codes.append("TNC_NOT_ACCEPTED")
    if ext.hsn_code is None:
        codes.append("HSN_MISSING")
    if is_overweight(compute_weight(listing, ext)):
        codes.append("OVERWEIGHT")
    if cls.sa_restricted_category:
        codes.append("MISCLASSIFIED_RESTRICTED" if cls.category_mismatch else "RESTRICTED_CATEGORY_SA")
    if cls.restricted_brand:
        codes.append("RESTRICTED_BRAND_SA")
    if ext.counterfeit_signals:
        codes.append("COUNTERFEIT_SUSPECTED")
    if listing.seller.risk_flag:
        codes.append("SELLER_RISK_FLAG")
    if listing.sku_commercial_block:
        codes.append("SKU_COMMERCIAL_BLOCK")
    return sorted(codes, key=ORDER.index)


def reference_decision(listing: ListingInput, ext: ExtractorOutput, cls: ClassifierOutput) -> dict:
    codes = reference_codes(listing, ext, cls)
    low_conf = cls.confidence < R["classifier"]["manual_review_below_confidence"]
    manual = low_conf or "COUNTERFEIT_SUSPECTED" in codes
    if any(not is_fixable(c) for c in codes):
        decision = Decision.BLOCK
    elif manual:
        decision = Decision.HOLD_FOR_REVIEW
    elif codes:
        decision = Decision.NEEDS_FIX
    else:
        decision = Decision.GO_LIVE
    return {
        "decision": decision.value,
        "codes": codes,
        "owners": {c: owner_of(c).value for c in codes},
        "chargeable_weight_kg": compute_weight(listing, ext),
        "manual_review": manual,
        "escalate_to_trust_safety": "MISCLASSIFIED_RESTRICTED" in codes,
    }
