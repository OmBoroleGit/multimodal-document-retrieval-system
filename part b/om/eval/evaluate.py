"""One-command, reproducible evaluation of the registry against the golden set.

    python eval/evaluate.py --model qwen3-14b --prompt-version latest
    python eval/evaluate.py --model gpt-oss-20b --prompt category_classifier --prompt-version 1.0.0
    python eval/evaluate.py --model qwen3-14b --prompt-version category_classifier=1.0.0,catalogue_validator=1.0.0
    python eval/evaluate.py --model mock            # harness smoke test only, results are simulated

Each prompt is evaluated in isolation: its input is built from the gold upstream labels, so one stage's
mistakes do not leak into the next. Writes per-case logs and a summary per model under eval/results/<model>/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from eval.llm import make_backend  # noqa: E402
from eval.metrics import HEADLINE, aggregate, mean, percentile, score_case  # noqa: E402
from eval.runner import run_prompt  # noqa: E402
from registry.registry import Registry  # noqa: E402

PROMPT_ORDER = ["attribute_extractor", "category_classifier", "catalogue_validator", "listing_writer"]


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_input(prompt_id: str, case: dict) -> dict | None:
    """Input for one prompt, built from the gold upstream labels. None if the prompt does not apply."""
    lst, exp = case["listing"], case["expected"]
    if prompt_id == "attribute_extractor":
        return lst
    if prompt_id == "category_classifier":
        return {"listing_id": lst["listing_id"], "title": lst["raw_title"], "description": lst["raw_description"],
                "extracted": exp["extractor"]}
    if prompt_id == "catalogue_validator":
        return {"listing_id": lst["listing_id"], "extracted": exp["extractor"], "classification": exp["classifier"]}
    if prompt_id == "listing_writer":
        if exp["validator"]["decision"] != "approve":
            return None
        return {"listing_id": lst["listing_id"], "extracted": exp["extractor"], "classification": exp["classifier"],
                "decision": "approve"}
    raise KeyError(prompt_id)


def gold_for(prompt_id: str, case: dict) -> dict:
    return case["expected"][{"attribute_extractor": "extractor", "category_classifier": "classifier",
                             "catalogue_validator": "validator", "listing_writer": "writer"}[prompt_id]]


def resolve_versions(arg: str, reg: Registry, prompt_ids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if "=" in arg:
        explicit = dict(x.split("=", 1) for x in arg.split(","))
        for pid in prompt_ids:
            out[pid] = reg.spec(pid, explicit.get(pid, "latest")).version
    else:
        for pid in prompt_ids:
            out[pid] = reg.spec(pid, arg).version
    return out


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return "n/a"


def merge_summary(summary_path: Path, new_rows: list[dict]) -> None:
    """Merge rows into summary.csv, replacing rows for the same prompt@version. Called after every prompt."""
    existing: list[dict] = []
    if summary_path.exists():
        with summary_path.open(encoding="utf-8") as f:
            done = {(x["prompt_id"], x["version"]) for x in new_rows}
            existing = [r for r in csv.DictReader(f) if (r["prompt_id"], r["version"]) not in done]
    all_rows = existing + new_rows
    keys: list[str] = []
    for r in all_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)


def already_done(summary_path: Path, pid: str, version: str) -> bool:
    if not summary_path.exists():
        return False
    with summary_path.open(encoding="utf-8") as f:
        return any(r["prompt_id"] == pid and r["version"] == version for r in csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="key in models/config.yaml")
    ap.add_argument("--prompt", default="all", help="comma-separated prompt ids, or 'all'")
    ap.add_argument("--prompt-version", default="latest", help="'latest', a semver, or id=ver,id=ver")
    ap.add_argument("--golden", default=str(ROOT / "data" / "golden_set.jsonl"))
    ap.add_argument("--config", default=str(ROOT / "models" / "config.yaml"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases per prompt (debugging)")
    ap.add_argument("--no-reprompt", action="store_true", help="skip the re-prompt repair stage")
    ap.add_argument("--disable-response-format", action="store_true", help="do not send response_format to the endpoint")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    ap.add_argument("--resume", action="store_true", help="skip prompt@version already finished in summary.csv (use after a disconnect)")
    ap.add_argument("--dry-run", action="store_true", help="render the first case of each prompt and exit")
    args = ap.parse_args()

    cfg_all = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.model not in cfg_all["models"]:
        raise SystemExit(f"unknown model {args.model!r}; choose from {list(cfg_all['models'])}")
    mcfg, defaults = cfg_all["models"][args.model], cfg_all.get("defaults", {})
    seed = args.seed if args.seed is not None else defaults.get("seed", 42)
    is_mock = mcfg.get("backend") == "mock"

    reg = Registry()
    problems = reg.lint()
    if problems:
        print("Registry lint failed:\n  " + "\n  ".join(problems))
        return 2
    prompt_ids = PROMPT_ORDER if args.prompt == "all" else [p.strip() for p in args.prompt.split(",")]
    versions = resolve_versions(args.prompt_version, reg, prompt_ids)
    golden_path = Path(args.golden)
    cases = load_golden(golden_path)

    if args.dry_run:
        for pid in prompt_ids:
            handle = reg.get(pid, versions[pid], args.model)
            for case in cases:
                inp = build_input(pid, case)
                if inp is not None:
                    rp = handle.render(inp)
                    print(f"===== {pid}@{versions[pid]} model={args.model} case={case['case_id']} params={rp.params}")
                    for m in rp.messages:
                        print(f"--- {m['role']}\n{m['content']}\n")
                    break
        return 0

    backend = make_backend(mcfg, defaults)
    out_dir = Path(args.out_dir) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_mock:
        print("NOTE: --model mock produces simulated outputs. These numbers are for testing the harness only.\n")

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": args.model,
        "model_config": {k: v for k, v in mcfg.items() if k != "api_key_env"}, "seed": seed,
        "prompt_versions": versions,
        "variants": {pid: reg.get(pid, versions[pid], args.model).variant for pid in prompt_ids}, "golden_set_sha256": hashlib.sha256(golden_path.read_bytes()).hexdigest()[:16],
        "n_golden_cases": len(cases), "reprompt_enabled": not args.no_reprompt,
        "response_format_enabled": not args.disable_response_format, "git_rev": git_rev(),
        "python": platform.python_version(), "is_mock": is_mock,
    }
    meta["command"] = " ".join(sys.argv[1:])
    with (out_dir / "run_meta.jsonl").open("a", encoding="utf-8") as f:  # one line per run, never overwritten
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    summary_path = out_dir / "summary.csv"
    for pid in prompt_ids:
        if args.resume and already_done(summary_path, pid, versions[pid]):
            print(f"{pid}@{versions[pid]} on {args.model}: already finished, skipping (--resume)")
            continue
        handle = reg.get(pid, versions[pid], args.model)
        records, case_scores_final, case_scores_fp = [], [], []
        todo = [(c, build_input(pid, c)) for c in cases]
        todo = [(c, i) for c, i in todo if i is not None][: args.limit]
        print(f"{pid}@{versions[pid]} on {args.model}: {len(todo)} cases")
        for case, inp in todo:
            gold = gold_for(pid, case)
            res = run_prompt(handle, backend, inp, seed=seed, gold=gold, case_id=case["case_id"],
                             allow_reprompt=not args.no_reprompt, use_response_format=not args.disable_response_format)
            pred = res.obj.model_dump(mode="json") if res.obj else None
            pred_fp = res.first_pass_obj.model_dump(mode="json") if res.first_pass_obj else None
            s_final = score_case(pid, pred, gold, inp)
            s_fp = score_case(pid, pred_fp, gold, inp)
            case_scores_final.append(s_final)
            case_scores_fp.append(s_fp)
            cost = (res.input_tokens * mcfg.get("price_per_1m_input_usd", 0.0)
                    + res.output_tokens * mcfg.get("price_per_1m_output_usd", 0.0)) / 1e6
            records.append({
                "model": args.model, "prompt_id": pid, "version": versions[pid], "case_id": case["case_id"],
                "difficulty": case["difficulty"], "category": case["category"], "stage": res.stage,
                "first_pass_valid": res.first_pass_valid, "final_valid": res.final_valid,
                "failure_category": res.failure_category, "final_error": res.final_error, "n_calls": res.n_calls,
                "latency_s": round(res.latency_s, 3), "latency_first_s": round(res.latency_first_s, 3),
                "input_tokens": res.input_tokens, "output_tokens": res.output_tokens, "est_cost_usd": cost,
                "scores": s_final, "predicted": pred, "expected": gold, "raw_output": res.raw_outputs[0],
            })

        n = len(records)
        stages = [r["stage"] for r in records]
        agg_final = aggregate(pid, case_scores_final)
        agg_fp = aggregate(pid, case_scores_fp)
        fails: dict[str, int] = {}
        for r in records:
            if r["failure_category"]:
                fails[r["failure_category"]] = fails.get(r["failure_category"], 0) + 1
        row = {
            "model": args.model, "backend": mcfg.get("backend"), "is_mock": is_mock, "prompt_id": pid,
            "version": versions[pid], "n_cases": n, "seed": seed,
            "schema_valid_first_pass": stages.count("first_pass") / n,
            "schema_valid_after_json_repair": (stages.count("first_pass") + stages.count("json_repair")) / n,
            "schema_valid_after_reprompt": sum(1 for s in stages if s != "failed") / n,
            "reprompt_used_rate": stages.count("reprompt") / n,
            "headline_metric": HEADLINE[pid], "headline_value": agg_final[HEADLINE[pid]],
            "headline_value_first_pass_only": agg_fp[HEADLINE[pid]],
            **{f"m_{k}": v for k, v in agg_final.items()},
            **{f"fp_{k}": v for k, v in agg_fp.items()},
            "latency_p50_s": percentile([r["latency_s"] for r in records], 50),
            "latency_p95_s": percentile([r["latency_s"] for r in records], 95),
            "avg_input_tokens": mean([r["input_tokens"] for r in records]),
            "avg_output_tokens": mean([r["output_tokens"] for r in records]),
            "est_cost_usd_total": sum(r["est_cost_usd"] for r in records),
            "failure_categories": json.dumps(fails),
        }

        stem = f"{pid}@{versions[pid]}"
        with (out_dir / f"{stem}.per_case.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        flat_keys = ["model", "prompt_id", "version", "case_id", "difficulty", "category", "stage", "first_pass_valid",
                     "final_valid", "failure_category", "final_error", "n_calls", "latency_s", "input_tokens",
                     "output_tokens", "est_cost_usd"]
        with (out_dir / f"{stem}.per_case.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=flat_keys + ["scores"], extrasaction="ignore")
            w.writeheader()
            for r in records:
                w.writerow({**r, "scores": json.dumps(r["scores"], default=str)})
        print(f"  valid first pass {row['schema_valid_first_pass']:.0%} | after repair "
              f"{row['schema_valid_after_reprompt']:.0%} | {HEADLINE[pid]} {row['headline_value']:.3f} "
              f"| p50/p95 {row['latency_p50_s']:.1f}/{row['latency_p95_s']:.1f}s")
        merge_summary(summary_path, [row])  # saved now, so a later disconnect cannot lose this prompt

    print(f"\nResults written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
