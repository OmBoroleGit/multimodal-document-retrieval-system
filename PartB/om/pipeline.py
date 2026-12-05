"""Run one listing through all four prompts (extractor -> classifier -> validator -> writer).

    python pipeline.py --model qwen3-14b --case G01
    python pipeline.py --model qwen3-14b --listing my_listing.json
    # per-prompt model assignment (the Task B5(b) idea): different model per stage
    python pipeline.py --assign attribute_extractor=gpt-oss-20b,category_classifier=qwen3-14b,\
catalogue_validator=deepseek-r1-distill-qwen-14b,listing_writer=qwen3-14b --case G12

Each stage output is Pydantic-validated before it feeds the next stage. The writer runs only when the
validator's decision is "approve".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from eval.llm import make_backend  # noqa: E402
from eval.runner import run_prompt  # noqa: E402
from registry.registry import Registry  # noqa: E402

STAGES = ["attribute_extractor", "category_classifier", "catalogue_validator", "listing_writer"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="one model for every stage")
    ap.add_argument("--assign", help="stage=model,stage=model (overrides --model per stage)")
    ap.add_argument("--case", help="case id from the golden set, e.g. G01")
    ap.add_argument("--listing", help="path to a JSON file holding an ExtractorInput")
    ap.add_argument("--config", default=str(ROOT / "models" / "config.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    assign = {s: args.model for s in STAGES}
    if args.assign:
        assign.update(dict(x.split("=", 1) for x in args.assign.split(",")))
    if not all(assign.values()):
        raise SystemExit("give --model or --assign for every stage")

    if args.listing:
        listing = json.loads(Path(args.listing).read_text(encoding="utf-8"))
    elif args.case:
        rows = [json.loads(l) for l in (ROOT / "data" / "golden_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        case = next(r for r in rows if r["case_id"] == args.case)
        listing = case["listing"]
        gold_by_stage = {"attribute_extractor": case["expected"]["extractor"], "category_classifier": case["expected"]["classifier"],
                         "catalogue_validator": case["expected"]["validator"], "listing_writer": case["expected"]["writer"]}
    else:
        raise SystemExit("give --case or --listing")

    reg, backends = Registry(), {}
    gold_by_stage = locals().get("gold_by_stage", {})  # only set with --case; real backends ignore it

    def run(stage: str, inputs: dict):
        model = assign[stage]
        if model not in backends:
            backends[model] = make_backend(cfg["models"][model], cfg.get("defaults", {}))
        res = run_prompt(reg.get(stage, "latest", model), backends[model], inputs, seed=cfg.get("defaults", {}).get("seed", 42),
                         gold=gold_by_stage.get(stage))
        print(f"[{stage}@{reg.latest(stage)} on {model}] stage={res.stage} latency={res.latency_s:.1f}s tokens={res.input_tokens}/{res.output_tokens}")
        if not res.final_valid:
            print(f"  STOP: output invalid after repair: {res.final_error}")
            return None
        out = res.obj.model_dump(mode="json")
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return out

    ext = run("attribute_extractor", listing)
    if ext is None:
        return 1
    cls = run("category_classifier", {"listing_id": listing["listing_id"], "title": listing["raw_title"],
                                      "description": listing["raw_description"], "extracted": ext})
    if cls is None:
        return 1
    val = run("catalogue_validator", {"listing_id": listing["listing_id"], "extracted": ext, "classification": cls})
    if val is None:
        return 1
    if val["decision"] != "approve":
        print(f"\nDecision: {val['decision']}. The writer stage is skipped.")
        return 0
    run("listing_writer", {"listing_id": listing["listing_id"], "extracted": ext, "classification": cls, "decision": "approve"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
