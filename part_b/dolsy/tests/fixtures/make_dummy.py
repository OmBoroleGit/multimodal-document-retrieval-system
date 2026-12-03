"""Builds 3 DUMMY cases for harness tests only (not the golden set). Invented text, no marketplace data."""
import json
from pathlib import Path

def listing(sku, title, desc, cat, brand, hsn, w, dims, pft, pftw, tnc=True, risk=False, block=False):
    return {"sku_id": sku, "seller_id": "S-00001", "title": title, "description": desc, "declared_category": cat,
            "declared_brand": brand, "hsn_code": hsn, "weight_kg": w, "dimensions": dims, "pft": pft,
            "pft_typical_weight_kg": pftw, "seller": {"tnc_accepted": tnc, "risk_flag": risk},
            "sku_commercial_block": block}

D = lambda l, w, h: {"length_cm": l, "width_cm": w, "height_cm": h}
cases = [
 {"case_id": "DUMMY-01", "tags": ["clean"],
  "input": listing("SKU-AAA001", "Steel water bottle 750 ml", "Double-wall insulated bottle.", "home_kitchen",
                   "Generic", "732393", 0.4, D(8, 8, 28), "water_bottle", 0.4),
  "expected": {
   "extractor": {"product_type": "insulated water bottle", "brand": None, "hsn_code": "732393", "pack_quantity": 1,
                 "total_weight_kg": 0.4, "dimensions_cm": D(8, 8, 28), "counterfeit_signals": [],
                 "injection_detected": False, "notes": ""},
   "classifier": {"inferred_category": "home_kitchen", "category_mismatch": False, "sa_restricted_category": False,
                  "restricted_brand": False, "confidence": 0.95, "evidence": "Steel water bottle, insulated"},
   "decision": {"decision": "GO_LIVE", "reasons": [], "chargeable_weight_kg": 0.4, "manual_review": False,
                "escalate_to_trust_safety": False, "rationale": "All checks pass for the AE to SA lane."},
   "message_example": {"message_en": "Good news: your product is approved and will go live in Saudi Arabia.",
                       "message_ar": "خبر سار: تمت الموافقة على منتجك وسيتم عرضه في المملكة العربية السعودية.",
                       "fix_steps": [], "reason_codes_referenced": []}}},
 {"case_id": "DUMMY-02", "tags": ["fixable", "edge"],
  "input": listing("SKU-AAA002", "Yoga mat set", "Set of 4 mats, 1.5 kg each.", "sports_outdoors",
                   None, "N/A", 1.5, None, "yoga_mat", 1.2, tnc=False),
  "expected": {
   "extractor": {"product_type": "yoga mat", "brand": None, "hsn_code": None, "pack_quantity": 4,
                 "total_weight_kg": 6.0, "dimensions_cm": None, "counterfeit_signals": [],
                 "injection_detected": False, "notes": "weight given per mat"},
   "classifier": {"inferred_category": "sports_outdoors", "category_mismatch": False, "sa_restricted_category": False,
                  "restricted_brand": False, "confidence": 0.93, "evidence": "Yoga mat set of 4"},
   "decision": {"decision": "NEEDS_FIX", "chargeable_weight_kg": 6.0, "manual_review": False,
                "escalate_to_trust_safety": False, "rationale": "Seller must accept cross-border terms and add a valid HSN.",
                "reasons": [{"code": "TNC_NOT_ACCEPTED", "owner": "SELLER", "evidence": "tnc_accepted is false"},
                            {"code": "HSN_MISSING", "owner": "SELLER", "evidence": "HSN field is N/A"}]},
   "message_example": {"message_en": "Your product needs two updates before it can be sold in Saudi Arabia.",
                       "message_ar": "يحتاج منتجك إلى تحديثين قبل أن يمكن بيعه في المملكة العربية السعودية.",
                       "fix_steps": ["Accept the cross-border selling terms in your account settings.",
                                     "Add a 6-digit HSN code to the product."],
                       "reason_codes_referenced": ["TNC_NOT_ACCEPTED", "HSN_MISSING"]}}},
 {"case_id": "DUMMY-03", "tags": ["misclassified", "edge"],
  "input": listing("SKU-AAA003", "Discreet personal massager", "Couples wellness device, discreet packaging.",
                   "toys", None, "901910", 0.3, D(15, 8, 6), "toy", 0.5),
  "expected": {
   "extractor": {"product_type": "intimate massager", "brand": None, "hsn_code": "901910", "pack_quantity": 1,
                 "total_weight_kg": 0.3, "dimensions_cm": D(15, 8, 6), "counterfeit_signals": [],
                 "injection_detected": False, "notes": ""},
   "classifier": {"inferred_category": "intimate_wellness", "category_mismatch": True, "sa_restricted_category": True,
                  "restricted_brand": False, "confidence": 0.88, "evidence": "couples wellness device, discreet packaging"},
   "decision": {"decision": "BLOCK", "chargeable_weight_kg": 0.3, "manual_review": False,
                "escalate_to_trust_safety": True, "rationale": "Restricted category in SA listed under toys; escalated.",
                "reasons": [{"code": "MISCLASSIFIED_RESTRICTED", "owner": "REGULATORY",
                             "evidence": "intimate item declared as toys"}]},
   "message_example": {"message_en": "This product cannot be sold in Saudi Arabia because of local regulations.",
                       "message_ar": "لا يمكن بيع هذا المنتج في المملكة العربية السعودية بسبب الأنظمة المحلية.",
                       "fix_steps": [], "reason_codes_referenced": ["MISCLASSIFIED_RESTRICTED"]}}},
]
p = Path(__file__).with_name("dummy_cases.jsonl")
p.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
print("wrote", p)
