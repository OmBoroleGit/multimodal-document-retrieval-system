"""Non-LLM baseline: what a keyword rule list plus the declared category would catch.

Shows where the LLM adds value: misclassified intimate items, per-unit weights hidden in text, HSN in the
description, brand variants, replica wording. Same metrics as the LLM runs, written to runs/keyword_baseline/.

  python -m baselines.keyword_baseline --golden data/golden_set.jsonl
TODO(Dolsy): extend the keyword lists with the terms your team actually filters on (keep them generic).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from eval.metrics import summarise
from pipeline.rules_engine import reference_decision
from schemas import ClassifierOutput, ExtractorOutput, ListingInput
from schemas.rules import R, is_restricted_brand, is_restricted_category, normalise_brand

CATEGORY_KEYWORDS = {                   # first match wins, otherwise the declared category is trusted
    "intimate_wellness": ["intimate", "adult toy", "personal massager for women", "couples"],
    "health_nutrition": ["whey", "protein powder", "capsules", "supplement", "multivitamin"],
    "baby_foods": ["infant formula", "baby cereal", "stage 1 formula"],
    "fragrance": ["eau de parfum", "eau de toilette", "perfume", "attar"],
}
COUNTERFEIT = ["replica", "1:1", "first copy", "aaa quality", "master copy", "mirror quality"]
HSN = re.compile(r"\b\d{6}\b")


def predict(listing: ListingInput) -> tuple[dict, dict]:
    text = f"{listing.title} {listing.description}".lower()
    cat = listing.declared_category.value
    for c, words in CATEGORY_KEYWORDS.items():
        if any(w in text for w in words):
            cat = c; break
    hsn = listing.hsn_code if listing.hsn_code and HSN.fullmatch(listing.hsn_code.strip()) else None
    brand = normalise_brand(listing.declared_brand)
    ext = {"product_type": listing.pft, "brand": brand, "hsn_code": hsn, "pack_quantity": 1,
           "total_weight_kg": listing.weight_kg, "dimensions_cm": listing.dimensions.model_dump() if listing.dimensions else None,
           "counterfeit_signals": [w for w in COUNTERFEIT if w in text][:5], "injection_detected": False, "notes": ""}
    cls = {"inferred_category": cat, "category_mismatch": cat != listing.declared_category.value,
           "sa_restricted_category": is_restricted_category(cat), "restricted_brand": is_restricted_brand(cat, brand),
           "confidence": 0.9, "evidence": "keyword baseline match"}
    return ext, cls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="data/golden_set.jsonl")
    ap.add_argument("--out", default="runs/keyword_baseline")
    a = ap.parse_args(argv)
    records = []
    for line in Path(a.golden).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        listing = ListingInput(**case["input"])
        ext, cls = predict(listing)
        ref = reference_decision(listing, ExtractorOutput(**ext), ClassifierOutput.model_validate(cls))
        dec = {"decision": ref["decision"], "reasons": [{"code": c, "owner": ref["owners"][c]} for c in ref["codes"]]}
        stage = lambda o: {"output": o, "first_pass_valid": True, "valid_after_repair": True, "errors": [],
                           "tokens_in": 0, "tokens_out": 0, "latency_s": 0.0, "refusal": False}
        records.append({"case_id": case["case_id"], "tags": case.get("tags", []), "expected": case["expected"],
                        "stages": {"listing_extractor": stage(ext), "compliance_classifier": stage(cls),
                                   "golive_decision": stage(dec)}})
    s = summarise(records)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    d, c = s["decision"], s["classifier"]
    print(f"keyword baseline | {len(records)} cases | category acc {c['category_accuracy_pct']}% | restricted recall "
          f"{c['restricted_recall']} | decision acc {d['decision_accuracy_pct']}% | unsafe GO_LIVE {d['unsafe_go_live']}")
    return s


if __name__ == "__main__":
    main()
