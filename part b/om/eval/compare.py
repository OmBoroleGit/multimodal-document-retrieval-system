"""Turn eval/results/*/summary.csv into the report tables, version comparisons and migration gates.

    python eval/compare.py table                                  # prompt x model results table (markdown)
    python eval/compare.py versions --prompt category_classifier  # v1 vs v2 of one prompt, per model
    python eval/compare.py gate --baseline qwen3-14b --candidate gpt-oss-20b
    python eval/compare.py best                                   # best model per prompt (selection option b)

Mock results are ignored unless --include-mock is given.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"

HEADLINE_LABEL = {"micro_f1": "micro-F1", "l2_macro_f1": "L2 macro-F1", "rule_micro_f1": "rule F1",
                  "rubric_mean": "rubric"}


def load(include_mock: bool) -> list[dict]:
    rows = []
    for p in sorted(RESULTS.glob("*/summary.csv")):
        with p.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["is_mock"] == "True" and not include_mock:
                    continue
                rows.append(r)
    return rows


def f(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return float("nan")


def latest_rows(rows: list[dict]) -> list[dict]:
    def key(v: str) -> tuple:
        return tuple(int(x) for x in v.split("."))
    best: dict[tuple, dict] = {}
    for r in rows:
        k = (r["model"], r["prompt_id"])
        if k not in best or key(r["version"]) > key(best[k]["version"]):
            best[k] = r
    return list(best.values())


def cmd_table(rows: list[dict]) -> int:
    print("| Prompt | Version | Model | Schema valid (1st pass / after repair) | Task metric | p50 / p95 latency (s) | Avg tokens in/out | Est. cost (USD) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(latest_rows(rows), key=lambda r: (r["prompt_id"], r["model"])):
        print(f"| {r['prompt_id']} | {r['version']} | {r['model']} | {f(r, 'schema_valid_first_pass'):.0%} / "
              f"{f(r, 'schema_valid_after_reprompt'):.0%} | {HEADLINE_LABEL.get(r['headline_metric'], r['headline_metric'])} "
              f"{f(r, 'headline_value'):.3f} | {f(r, 'latency_p50_s'):.1f} / {f(r, 'latency_p95_s'):.1f} | "
              f"{f(r, 'avg_input_tokens'):.0f} / {f(r, 'avg_output_tokens'):.0f} | {f(r, 'est_cost_usd_total'):.4f} |")
    return 0


def cmd_versions(rows: list[dict], prompt: str) -> int:
    sel = [r for r in rows if r["prompt_id"] == prompt]
    if not sel:
        print(f"no results for {prompt}")
        return 1
    print(f"| Model | Version | Valid 1st pass | Headline ({HEADLINE_LABEL.get(sel[0]['headline_metric'])}) | Avg tokens in | p95 latency (s) |")
    print("|---|---|---|---|---|---|")
    for r in sorted(sel, key=lambda r: (r["model"], r["version"])):
        print(f"| {r['model']} | {r['version']} | {f(r, 'schema_valid_first_pass'):.0%} | {f(r, 'headline_value'):.3f} | "
              f"{f(r, 'avg_input_tokens'):.0f} | {f(r, 'latency_p95_s'):.1f} |")
    return 0


def cmd_gate(rows: list[dict], base: str, cand: str, min_valid: float, max_drop: float, max_p95_ratio: float) -> int:
    b = {r["prompt_id"]: r for r in latest_rows(rows) if r["model"] == base}
    c = {r["prompt_id"]: r for r in latest_rows(rows) if r["model"] == cand}
    ok_all = True
    print(f"Regression gates for migrating {base} -> {cand}\n"
          f"  G1 schema validity after repair >= {min_valid:.0%}; G2 headline metric drop <= {max_drop:.3f}; "
          f"G3 p95 latency <= {max_p95_ratio:.1f}x baseline\n")
    print("| Prompt | G1 valid | G2 metric (base -> cand) | G3 p95 ratio | Result |")
    print("|---|---|---|---|---|")
    for pid in sorted(set(b) & set(c)):
        valid = f(c[pid], "schema_valid_after_reprompt")
        drop = f(b[pid], "headline_value") - f(c[pid], "headline_value")
        ratio = f(c[pid], "latency_p95_s") / max(f(b[pid], "latency_p95_s"), 1e-9)
        g1, g2, g3 = valid >= min_valid, drop <= max_drop, ratio <= max_p95_ratio
        ok = g1 and g2 and g3
        ok_all &= ok
        print(f"| {pid} | {valid:.0%} {'pass' if g1 else 'FAIL'} | {f(b[pid], 'headline_value'):.3f} -> "
              f"{f(c[pid], 'headline_value'):.3f} {'pass' if g2 else 'FAIL'} | {ratio:.2f}x {'pass' if g3 else 'FAIL'} | "
              f"{'PASS' if ok else 'FAIL'} |")
    print("\nOverall:", "PASS: safe to start shadow traffic" if ok_all else "FAIL: do not migrate the failing prompts")
    return 0 if ok_all else 1


def cmd_best(rows: list[dict]) -> int:
    print("| Prompt | Best model (by headline metric, ties broken by lower p95) | Headline | Valid after repair | p95 (s) |")
    print("|---|---|---|---|---|")
    by_prompt: dict[str, list[dict]] = {}
    for r in latest_rows(rows):
        by_prompt.setdefault(r["prompt_id"], []).append(r)
    for pid, rs in sorted(by_prompt.items()):
        top = sorted(rs, key=lambda r: (-f(r, "headline_value"), f(r, "latency_p95_s")))[0]
        print(f"| {pid} | {top['model']} | {f(top, 'headline_value'):.3f} | {f(top, 'schema_valid_after_reprompt'):.0%} | "
              f"{f(top, 'latency_p95_s'):.1f} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["table", "versions", "gate", "best"])
    ap.add_argument("--prompt")
    ap.add_argument("--baseline")
    ap.add_argument("--candidate")
    ap.add_argument("--min-valid", type=float, default=0.95)
    ap.add_argument("--max-drop", type=float, default=0.02)
    ap.add_argument("--max-p95-ratio", type=float, default=1.5)
    ap.add_argument("--include-mock", action="store_true")
    a = ap.parse_args()
    rows = load(a.include_mock)
    if not rows:
        print("No results found in eval/results/. Run eval/evaluate.py first (mock results need --include-mock).")
        return 1
    if a.command == "table":
        return cmd_table(rows)
    if a.command == "versions":
        return cmd_versions(rows, a.prompt or "category_classifier")
    if a.command == "best":
        return cmd_best(rows)
    if not (a.baseline and a.candidate):
        print("gate needs --baseline and --candidate")
        return 1
    return cmd_gate(rows, a.baseline, a.candidate, a.min_valid, a.max_drop, a.max_p95_ratio)


if __name__ == "__main__":
    sys.exit(main())
