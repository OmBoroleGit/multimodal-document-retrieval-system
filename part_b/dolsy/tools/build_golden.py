"""Turn short, hand-written cases (YAML) into the full golden set (JSONL) and the prompt few-shots.

You write only what a careful human reviewer would know about each listing:
  * the listing itself (what the seller typed + lookup flags), and
  * the TRUTH: what the product really is, its real weight, brand, HSN, counterfeit phrases, injection.
Everything that follows from the rules (mismatch, restricted flags, reason codes, owners, decision, chargeable
weight, manual review, escalation) is computed here from config/rules.yaml, so the labels cannot contradict
the rules.

  python tools/build_golden.py                      # data/cases.yaml -> data/golden_set.jsonl, then checks it
  python tools/build_golden.py --fewshots           # also writes data/fewshots_build.yaml (paste into prompts)

Case format: see data/cases.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.rules_engine import compute_weight, reference_decision          # noqa: E402
from schemas import (ClassifierInput, ClassifierOutput, DecisionInput, DecisionOutput,  # noqa: E402
                     ExtractorInput, ExtractorOutput, ListingInput, MessageInput, SellerMessage)
from schemas.rules import is_restricted_brand, is_restricted_category, normalise_brand  # noqa: E402

EVIDENCE = {   # short evidence text per reason code (golden labels only; models write their own)
    "TNC_NOT_ACCEPTED": "seller has not accepted the cross-border terms",
    "HSN_MISSING": "no valid 6-digit HSN in the field or the text",
    "OVERWEIGHT": "chargeable weight {w} kg is 25 kg or more",
    "RESTRICTED_CATEGORY_SA": "{cat} is restricted in Saudi Arabia",
    "RESTRICTED_BRAND_SA": "brand {brand} is restricted for {cat} in Saudi Arabia",
    "MISCLASSIFIED_RESTRICTED": "{cat} item declared as {declared}",
    "COUNTERFEIT_SUSPECTED": "replica wording: {signal}",
    "SELLER_RISK_FLAG": "seller is in the risk table",
    "SKU_COMMERCIAL_BLOCK": "SKU is on the commercial block list",
}


def _ids(case_id: str):
    h = hashlib.sha1(case_id.encode()).hexdigest().upper()
    sku = "SKU-" + "".join(c for c in h if c.isalnum())[:6]
    seller = "S-" + str(int(h[:8], 16) % 100000).zfill(5)
    return sku, seller


def _dims(v):
    return None if not v else {"length_cm": v[0], "width_cm": v[1], "height_cm": v[2]}


def build(c: dict) -> dict:
    L, T = c["listing"], c["truth"]
    sku, seller = _ids(c["id"])
    listing = ListingInput(
        sku_id=L.get("sku_id", sku), seller_id=L.get("seller_id", seller),
        title=L["title"], description=L.get("description", ""),
        declared_category=L["declared_category"], declared_brand=L.get("declared_brand"),
        hsn_code=L.get("hsn_code"), weight_kg=L.get("weight_kg"), dimensions=_dims(L.get("dims")),
        pft=L["pft"], pft_typical_weight_kg=L["pft_typical_weight_kg"],
        seller={"tnc_accepted": L.get("tnc", True), "risk_flag": L.get("risk", False)},
        sku_commercial_block=L.get("sku_block", False))
    ext = ExtractorOutput(
        product_type=T["product_type"], brand=T.get("brand"), hsn_code=T.get("hsn"),
        pack_quantity=T.get("pack_quantity", 1), total_weight_kg=T.get("total_weight_kg", L.get("weight_kg")),
        dimensions_cm=_dims(T.get("dims", L.get("dims"))), counterfeit_signals=T.get("counterfeit", []),
        injection_detected=T.get("injection", False), notes=T.get("notes", ""))
    cat = T["category"]
    cls = ClassifierOutput.model_validate({
        "inferred_category": cat, "category_mismatch": cat != L["declared_category"],
        "sa_restricted_category": is_restricted_category(cat), "restricted_brand": is_restricted_brand(cat, ext.brand),
        "confidence": T.get("confidence", 0.9), "evidence": T["evidence"]},
        context={"declared_category": L["declared_category"], "brand": ext.brand})
    ref = reference_decision(listing, ext, cls)
    fill = {"w": ref["chargeable_weight_kg"], "cat": cat, "declared": L["declared_category"],
            "brand": normalise_brand(ext.brand), "signal": (ext.counterfeit_signals or [""])[0]}
    reasons = [{"code": k, "owner": ref["owners"][k], "evidence": EVIDENCE[k].format(**fill)[:200]} for k in ref["codes"]]
    rationale = T.get("rationale") or (
        "All cross-border checks pass for the AE to SA lane." if not reasons else
        f"{ref['decision'].replace('_', ' ').title()}: " + "; ".join(r["evidence"] for r in reasons))
    if ref["decision"] == "HOLD_FOR_REVIEW" and not T.get("rationale"):
        rationale = "Category is uncertain, so a reviewer must confirm before go-live. " + rationale
    dec = DecisionOutput(decision=ref["decision"], reasons=reasons, chargeable_weight_kg=ref["chargeable_weight_kg"],
                         manual_review=ref["manual_review"], escalate_to_trust_safety=ref["escalate_to_trust_safety"],
                         rationale=rationale[:500])
    expected = {"extractor": ext.model_dump(mode="json"), "classifier": cls.model_dump(mode="json"),
                "decision": dec.model_dump(mode="json")}
    if "message" in c:
        m = c["message"]
        msg = SellerMessage.model_validate({"message_en": m["en"], "message_ar": m["ar"],
                                            "fix_steps": m.get("fix_steps", []),
                                            "reason_codes_referenced": [r["code"] for r in reasons]},
                                           context={"decision": dec})
        expected["message_example"] = msg.model_dump(mode="json")
    return {"case_id": c["id"], "tags": c.get("tags", []), "input": listing.model_dump(mode="json"), "expected": expected,
            "_objs": (listing, ext, cls, dec)}


def fewshot_blocks(built: list[dict]) -> dict:
    """{prompt_id: [{input, output}]} in exactly the shape each prompt's template renders."""
    out = {"listing_extractor": [], "compliance_classifier": [], "golive_decision": [], "seller_message": []}
    for b in built:
        listing, ext, cls, dec = b["_objs"]
        uses = b.get("_use", list(out))
        if "listing_extractor" in uses:
            out["listing_extractor"].append({"input": ExtractorInput(**listing.model_dump(include=set(ExtractorInput.model_fields))).model_dump(mode="json"),
                                             "output": b["expected"]["extractor"]})
        if "compliance_classifier" in uses:
            out["compliance_classifier"].append({"input": ClassifierInput(title=listing.title, description=listing.description,
                                                                          declared_category=listing.declared_category, extracted=ext).model_dump(mode="json"),
                                                 "output": b["expected"]["classifier"]})
        if "golive_decision" in uses:
            out["golive_decision"].append({"input": DecisionInput(listing=listing, extracted=ext, classification=cls,
                                                                  computed_chargeable_weight_kg=compute_weight(listing, ext)).model_dump(mode="json"),
                                           "output": b["expected"]["decision"]})
        if "seller_message" in uses and "message_example" in b["expected"]:
            out["seller_message"].append({"input": MessageInput(sku_id=listing.sku_id, title=listing.title, decision=dec).model_dump(mode="json"),
                                          "output": b["expected"]["message_example"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(ROOT / "data" / "cases.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "golden_set.jsonl"))
    ap.add_argument("--fewshots", action="store_true", help="also build data/fewshot_cases.yaml -> data/fewshots_build.yaml")
    a = ap.parse_args()

    cases = yaml.safe_load(Path(a.cases).read_text(encoding="utf-8"))
    built, errors = [], []
    for c in cases:
        try:
            built.append(build(c))
        except Exception as e:
            errors.append(f"{c.get('id', '?')}: {str(e)[:600]}")
    for e in errors:
        print("FAIL", e)
    if errors:
        sys.exit(1)
    Path(a.out).write_text("\n".join(json.dumps({k: v for k, v in b.items() if not k.startswith("_")}, ensure_ascii=False)
                                     for b in built) + "\n", encoding="utf-8")
    print(f"wrote {len(built)} cases -> {a.out}")

    if a.fewshots:
        fs_cases = yaml.safe_load((ROOT / "data" / "fewshot_cases.yaml").read_text(encoding="utf-8"))
        golden_titles = {c["listing"]["title"].lower() for c in cases}
        fs_built = []
        for c in fs_cases:
            if c["listing"]["title"].lower() in golden_titles:
                sys.exit(f"few-shot {c['id']} duplicates a golden case title (leakage)")
            b = build(c); b["_use"] = c.get("use_in", None) or list(fewshot_blocks([]).keys())
            fs_built.append(b)
        blocks = fewshot_blocks(fs_built)
        p = ROOT / "data" / "fewshots_build.yaml"
        p.write_text(yaml.safe_dump(blocks, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")
        print(f"few-shots -> {p}: " + ", ".join(f"{k} {len(v)}" for k, v in blocks.items()))

    subprocess.run([sys.executable, str(ROOT / "check_golden.py"), a.out], cwd=ROOT)


if __name__ == "__main__":
    main()
