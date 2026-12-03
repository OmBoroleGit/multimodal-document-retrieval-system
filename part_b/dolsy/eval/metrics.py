"""Scoring for one evaluation run. Input: list of per-case records written by eval/evaluate.py.

Each record: {"case_id", "tags", "expected": {...gold...}, "stages": {prompt_id: {version, output, first_pass_valid,
valid_after_repair, errors, tokens_in, tokens_out, latency_s, refusal}}}
"""
from __future__ import annotations

import statistics
from collections import Counter

from sklearn.metrics import f1_score

from schemas.rules import R

STAGES = ["listing_extractor", "compliance_classifier", "golive_decision", "seller_message"]
EXTRACTOR_FIELDS = ["brand", "hsn_code", "pack_quantity", "total_weight_kg", "injection_detected", "counterfeit"]


def _pct(x: float) -> float:
    return round(100 * x, 1)


def _weight_ok(pred, gold, tol=0.05):
    if pred is None or gold is None:
        return pred is None and gold is None
    return abs(pred - gold) <= tol * max(gold, 1)


def _field_match(f, p, g):
    if f == "total_weight_kg":
        return _weight_ok(p.get(f), g.get(f))
    if f == "counterfeit":                          # any signal vs none
        return bool(p.get("counterfeit_signals")) == bool(g.get("counterfeit_signals"))
    return p.get(f) == g.get(f)


def _q(values, q):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 3)


def validity(records):
    out = {}
    for st in STAGES:
        rs = [r["stages"][st] for r in records if st in r["stages"]]
        if not rs:
            continue
        n = len(rs)
        out[st] = {
            "n": n,
            "first_pass_valid_pct": _pct(sum(x["first_pass_valid"] for x in rs) / n),
            "valid_after_repair_pct": _pct(sum(x["valid_after_repair"] for x in rs) / n),
            "refusal_pct": _pct(sum(x["refusal"] for x in rs) / n),
        }
    return out


def extractor_scores(records):
    pairs = [(r["stages"]["listing_extractor"]["output"], r["expected"]["extractor"]) for r in records
             if "listing_extractor" in r["stages"] and "extractor" in r["expected"]]
    if not pairs:
        return {}
    n = len(pairs)
    per = {f: _pct(sum(bool(p) and _field_match(f, p, g) for p, g in pairs) / n) for f in EXTRACTOR_FIELDS}
    per["all_fields_exact_pct"] = _pct(sum(bool(p) and all(_field_match(f, p, g) for f in EXTRACTOR_FIELDS)
                                           for p, g in pairs) / n)
    return {"n": n, "field_accuracy_pct": per}


def classifier_scores(records):
    rows = [(r["stages"]["compliance_classifier"]["output"], r["expected"]["classifier"]) for r in records
            if "compliance_classifier" in r["stages"] and "classifier" in r["expected"]]
    if not rows:
        return {}
    y = [g["inferred_category"] for _, g in rows]
    yhat = [(p or {}).get("inferred_category", "__invalid__") for p, _ in rows]
    # restricted = category OR brand restriction (what the business cares about)
    def restricted(d):
        return bool(d) and (d.get("sa_restricted_category") or d.get("restricted_brand"))
    tp = sum(restricted(p) and restricted(g) for p, g in rows)
    fp = sum(restricted(p) and not restricted(g) for p, g in rows)
    fn = sum(not restricted(p) and restricted(g) for p, g in rows)
    mis_g = [g.get("category_mismatch") for _, g in rows]
    mis_p = [(p or {}).get("category_mismatch") for p, _ in rows]
    return {
        "n": len(rows),
        "category_accuracy_pct": _pct(sum(a == b for a, b in zip(y, yhat)) / len(rows)),
        "category_macro_f1": round(f1_score(y, yhat, average="macro", labels=sorted(set(y)), zero_division=0), 3),
        "restricted_precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "restricted_recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "restricted_missed": fn,
        "mismatch_accuracy_pct": _pct(sum(a == b for a, b in zip(mis_g, mis_p)) / len(rows)),
    }


def decision_scores(records):
    rows = [(r["stages"]["golive_decision"]["output"], r["expected"]["decision"]) for r in records
            if "golive_decision" in r["stages"] and "decision" in r["expected"]]
    if not rows:
        return {}
    y = [g["decision"] for _, g in rows]
    yhat = [(p or {}).get("decision", "__invalid__") for p, _ in rows]
    tp = fp = fn = 0
    owner_ok = owner_n = 0
    exact = 0
    for p, g in rows:
        gc = {x["code"] for x in g.get("reasons", [])}
        pc = {x["code"] for x in (p or {}).get("reasons", [])}
        tp += len(gc & pc); fp += len(pc - gc); fn += len(gc - pc)
        exact += gc == pc
        gown = {x["code"]: x["owner"] for x in g.get("reasons", [])}
        for x in (p or {}).get("reasons", []):
            if x["code"] in gown:
                owner_n += 1; owner_ok += x["owner"] == gown[x["code"]]
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    # unsafe = a listing that should not go live was passed as GO_LIVE
    unsafe = sum(a == "GO_LIVE" and b != "GO_LIVE" for a, b in zip(yhat, y))
    return {
        "n": len(rows),
        "decision_accuracy_pct": _pct(sum(a == b for a, b in zip(y, yhat)) / len(rows)),
        "decision_macro_f1": round(f1_score(y, yhat, average="macro", labels=sorted(set(y)), zero_division=0), 3),
        "reason_code_micro_f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
        "reason_set_exact_pct": _pct(exact / len(rows)),
        "owner_accuracy_pct": _pct(owner_ok / owner_n) if owner_n else None,
        "unsafe_go_live": unsafe,
        "confusion": dict(Counter(f"{b}->{a}" for a, b in zip(yhat, y) if a != b)),
    }


def message_scores(records):
    rs = [r["stages"]["seller_message"] for r in records if "seller_message" in r["stages"]]
    if not rs:
        return {}
    # SellerMessage validators ARE the rule checks (Arabic share, forbidden terms, codes, fix steps)
    return {"n": len(rs), "rule_pass_pct": _pct(sum(x["valid_after_repair"] for x in rs) / len(rs)),
            "rule_pass_first_try_pct": _pct(sum(x["first_pass_valid"] for x in rs) / len(rs))}


def cost_latency(records, price_in=None, price_out=None):
    out = {}
    for st in STAGES:
        rs = [r["stages"][st] for r in records if st in r["stages"]]
        if not rs:
            continue
        lat = [x["latency_s"] for x in rs]
        tin = sum(x["tokens_in"] for x in rs); tout = sum(x["tokens_out"] for x in rs)
        cost = None
        if price_in is not None and price_out is not None:
            cost = round((tin * price_in + tout * price_out) / 1e6, 5)
        out[st] = {"p50_latency_s": _q(lat, 0.5), "p95_latency_s": _q(lat, 0.95),
                   "mean_tokens_in": round(tin / len(rs)), "mean_tokens_out": round(tout / len(rs)),
                   "cost_usd": cost}
    return out


def error_categories(records):
    """Buckets for the error analysis section."""
    c = Counter()
    for r in records:
        for st, s in r["stages"].items():
            if s["refusal"]:
                c[f"{st}:refusal"] += 1
            for e in s["errors"]:
                low = e.lower()
                if "no json" in low or "expecting" in low:
                    c[f"{st}:not_json"] += 1
                elif "extra" in low and "forbidden" in low:
                    c[f"{st}:extra_keys"] += 1
                elif "value error" in low:
                    c[f"{st}:business_rule"] += 1
                else:
                    c[f"{st}:schema_type"] += 1
    return dict(c.most_common())


def summarise(records, price_in=None, price_out=None):
    return {
        "n_cases": len(records),
        "validity": validity(records),
        "extractor": extractor_scores(records),
        "classifier": classifier_scores(records),
        "decision": decision_scores(records),
        "message": message_scores(records),
        "cost_latency": cost_latency(records, price_in, price_out),
        "errors": error_categories(records),
        "by_tag": {t: decision_scores([r for r in records if t in r.get("tags", [])])
                   for t in sorted({t for r in records for t in r.get("tags", [])})},
    }
