"""Re-score an earlier run against the current golden set, with no API calls.

  python -m eval.rescore runs/qwen_v1 --out runs/qwen_v1_rescored
Model outputs are kept exactly; only the expected labels are replaced from data/golden_set.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import summarise  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--golden", default=str(ROOT / "data" / "golden_set.jsonl"))
    a = ap.parse_args(argv)
    gold = {json.loads(l)["case_id"]: json.loads(l) for l in Path(a.golden).read_text(encoding="utf-8").splitlines() if l.strip()}
    src = Path(a.run)
    recs = [json.loads(l) for l in (src / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in recs:
        r["expected"] = gold[r["case_id"]]["expected"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    meta = json.loads((src / "run_meta.json").read_text(encoding="utf-8"))
    meta.update({"rescored_from": src.name, "golden": Path(a.golden).name})
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    from pipeline.llm_client import load_models
    m = load_models()["models"].get(meta.get("model"), {})
    summary = summarise(recs, m.get("price_in"), m.get("price_out"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    ex, c = summary["extractor"]["field_accuracy_pct"], summary["classifier"]
    print(f"{src.name} rescored -> {out}: pack {ex['pack_quantity']}%  weight {ex['total_weight_kg']}%  "
          f"all fields {ex['all_fields_exact_pct']}%  category {c['category_accuracy_pct']}%")


if __name__ == "__main__":
    main()
