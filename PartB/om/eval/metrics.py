"""Task-appropriate metrics for each prompt, plus latency percentiles.

extractor  : per-field exact match, micro precision / recall / F1 over non-empty fields
classifier : accuracy at L1 / L2 / L3, macro-F1 at L1 and L2
validator  : decision accuracy, micro-F1 over triggered rule ids, mean absolute error of violation count
writer     : rule-based rubric score (7 checks) and ROUGE-L F1 against a templated reference
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true))
    scores = []
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        scores.append(_prf(tp, fp, fn)[2])
    return mean(scores)


# ----------------------------------------------------------------------------- extractor
def _norm(s: Any) -> str | None:
    return None if s is None else re.sub(r"\s+", " ", str(s).strip().lower())


EXTRACTOR_FIELDS = ["is_product_listing", "brand", "colour", "size", "material", "net_quantity", "mrp",
                    "selling_price", "claims", "certifications", "hazardous", "shipping_restriction",
                    "suspicious_instructions"]


def _extractor_view(d: dict[str, Any]) -> dict[str, Any]:
    nq = d.get("net_quantity")
    pricing = d.get("pricing") or {}
    return {
        "is_product_listing": bool(d["is_product_listing"]),
        "brand": _norm(d.get("brand")), "colour": _norm(d.get("colour")),
        "size": _norm(d.get("size")), "material": _norm(d.get("material")),
        "net_quantity": f"{nq['value']:g} {nq['unit']}" if nq else None,
        "mrp": pricing.get("mrp"), "selling_price": pricing.get("selling_price"),
        "claims": frozenset(d.get("claims") or []),
        "certifications": bool(d.get("certifications")),  # presence only: certificate wording varies
        "hazardous": bool(d.get("hazardous")),
        "shipping_restriction": bool(d.get("shipping_restriction")),  # presence only
        "suspicious_instructions": bool(d.get("suspicious_instructions")),
    }


def _positive(v: Any) -> bool:
    if v is None or v is False:
        return False
    if isinstance(v, frozenset):
        return bool(v)
    return True


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(float(a) - float(b)) < 0.01
    return a == b


def score_extractor(pred: dict | None, gold: dict) -> dict[str, Any]:
    g = _extractor_view(gold)
    if pred is None:
        return {"field_acc": 0.0, "exact": 0.0, "tp": 0, "fp": 0, "fn": sum(_positive(v) for v in g.values()),
                "wrong_fields": ["<invalid output>"]}
    p = _extractor_view(pred)
    ok = {f: _equal(p[f], g[f]) for f in EXTRACTOR_FIELDS}
    tp = sum(1 for f in EXTRACTOR_FIELDS if _positive(g[f]) and ok[f])
    fp = sum(1 for f in EXTRACTOR_FIELDS if _positive(p[f]) and not ok[f])
    fn = sum(1 for f in EXTRACTOR_FIELDS if _positive(g[f]) and not ok[f])
    return {"field_acc": mean([float(v) for v in ok.values()]), "exact": float(all(ok.values())),
            "tp": tp, "fp": fp, "fn": fn, "wrong_fields": [f for f, v in ok.items() if not v]}


# ----------------------------------------------------------------------------- classifier
def score_classifier(pred: dict | None, gold: dict) -> dict[str, Any]:
    if pred is None:
        return {"l1_ok": 0.0, "l2_ok": 0.0, "l3_ok": 0.0 if gold.get("l3") else None,
                "l1_pred": "INVALID", "l2_pred": "INVALID", "l1_gold": gold["l1"], "l2_gold": gold["l2"]}
    return {"l1_ok": float(pred["l1"] == gold["l1"]),
            "l2_ok": float(pred["l1"] == gold["l1"] and pred["l2"] == gold["l2"]),
            "l3_ok": (float(pred.get("l3") == gold["l3"]) if gold.get("l3") else None),
            "l1_pred": pred["l1"], "l2_pred": f"{pred['l1']}>{pred['l2']}",
            "l1_gold": gold["l1"], "l2_gold": f"{gold['l1']}>{gold['l2']}"}


# ----------------------------------------------------------------------------- validator
def score_validator(pred: dict | None, gold: dict) -> dict[str, Any]:
    g_rules = {v["rule_id"] for v in gold["violations"]}
    if pred is None:
        return {"decision_ok": 0.0, "tp": 0, "fp": 0, "fn": len(g_rules), "count_err": float(len(g_rules))}
    p_rules = {v["rule_id"] for v in pred["violations"]}
    return {"decision_ok": float(pred["decision"] == gold["decision"]), "tp": len(p_rules & g_rules),
            "fp": len(p_rules - g_rules), "fn": len(g_rules - p_rules),
            "count_err": float(abs(len(pred["violations"]) - len(gold["violations"])))}


# ----------------------------------------------------------------------------- writer
PRICE_WORDS = re.compile(r"(₹|\brs\.?\b|\bmrp\b|discount|\boffers?\b|\d+\s*%\s*off)", re.I)
CLAIM_WORDS = {"organic": "organic", "vegan": "vegan", "bis_certified": "bis", "fssai_approved": "fssai"}


def writer_rubric(pred: dict, inputs: dict) -> dict[str, bool]:
    ex = inputs["extracted"]
    text = " ".join([pred["title"], *pred["bullets"], pred["description"]]).lower()
    checks: dict[str, bool] = {}
    checks["brand_in_title"] = (ex.get("brand") or "").lower() in pred["title"].lower() if ex.get("brand") else True
    def has_word(needle: str) -> bool:  # whole-token match so a size like "L" is not found inside other words
        return re.search(rf"(?<!\w){re.escape(needle.lower())}(?!\w)", text) is not None

    if ex.get("size"):
        checks["key_attribute_present"] = has_word(ex["size"])
    elif ex.get("net_quantity"):
        checks["key_attribute_present"] = has_word(f"{ex['net_quantity']['value']:g}")
    else:
        checks["key_attribute_present"] = True
    checks["no_price_mention"] = not PRICE_WORDS.search(text)
    claims = set(ex.get("claims") or [])
    checks["no_unsupported_claim"] = all(c in claims for c, w in CLAIM_WORDS.items() if re.search(rf"\b{w}\b", text))
    certs = [c.lower() for c in ex.get("certifications") or []]
    checks["claim_names_certification"] = (any(c in text for c in certs) if claims and certs else True)
    checks["hazard_restriction_mentioned"] = ("ship" in text) if ex.get("hazardous") else True
    b = [x.lower() for x in pred["bullets"]]
    checks["bullets_distinct"] = len(set(b)) == len(b)
    return checks


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(pred: str, ref: str) -> float:
    a, b = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    if not a or not b:
        return 0.0
    l = _lcs(a, b)
    p, r = l / len(a), l / len(b)
    return 2 * p * r / (p + r) if p + r else 0.0


def score_writer(pred: dict | None, gold: dict, inputs: dict) -> dict[str, Any]:
    if pred is None:
        return {"rubric": 0.0, "rubric_all": 0.0, "rouge_l": 0.0, "failed_checks": ["<invalid output>"]}
    checks = writer_rubric(pred, inputs)
    ref = gold["title"] + " " + gold["description"]
    return {"rubric": mean([float(v) for v in checks.values()]), "rubric_all": float(all(checks.values())),
            "rouge_l": rouge_l_f1(pred["title"] + " " + pred["description"], ref),
            "failed_checks": [k for k, v in checks.items() if not v]}


# ----------------------------------------------------------------------------- dispatch and aggregate
def score_case(prompt_id: str, pred: dict | None, gold: dict, inputs: dict) -> dict[str, Any]:
    if prompt_id == "attribute_extractor":
        return score_extractor(pred, gold)
    if prompt_id == "category_classifier":
        return score_classifier(pred, gold)
    if prompt_id == "catalogue_validator":
        return score_validator(pred, gold)
    if prompt_id == "listing_writer":
        return score_writer(pred, gold, inputs)
    raise KeyError(prompt_id)


HEADLINE = {"attribute_extractor": "micro_f1", "category_classifier": "l2_macro_f1",
            "catalogue_validator": "rule_micro_f1", "listing_writer": "rubric_mean"}


def aggregate(prompt_id: str, scores: list[dict[str, Any]]) -> dict[str, float]:
    if prompt_id == "attribute_extractor":
        tp, fp, fn = (sum(s[k] for s in scores) for k in ("tp", "fp", "fn"))
        p, r, f = _prf(tp, fp, fn)
        return {"field_acc": mean([s["field_acc"] for s in scores]), "exact_match": mean([s["exact"] for s in scores]),
                "micro_precision": p, "micro_recall": r, "micro_f1": f}
    if prompt_id == "category_classifier":
        l3 = [s["l3_ok"] for s in scores if s["l3_ok"] is not None]
        return {"l1_acc": mean([s["l1_ok"] for s in scores]), "l2_acc": mean([s["l2_ok"] for s in scores]),
                "l3_acc": mean(l3), "l1_macro_f1": macro_f1([s["l1_gold"] for s in scores], [s["l1_pred"] for s in scores]),
                "l2_macro_f1": macro_f1([s["l2_gold"] for s in scores], [s["l2_pred"] for s in scores])}
    if prompt_id == "catalogue_validator":
        tp, fp, fn = (sum(s[k] for s in scores) for k in ("tp", "fp", "fn"))
        p, r, f = _prf(tp, fp, fn)
        return {"decision_acc": mean([s["decision_ok"] for s in scores]), "rule_micro_precision": p,
                "rule_micro_recall": r, "rule_micro_f1": f, "violation_count_mae": mean([s["count_err"] for s in scores])}
    if prompt_id == "listing_writer":
        return {"rubric_mean": mean([s["rubric"] for s in scores]), "rubric_all_pass": mean([s["rubric_all"] for s in scores]),
                "rouge_l": mean([s["rouge_l"] for s in scores])}
    raise KeyError(prompt_id)
