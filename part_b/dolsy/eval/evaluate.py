"""Run the go-live pipeline on the golden set and score it.

Examples
  python -m eval.evaluate --model mock --golden tests/fixtures/dummy_cases.jsonl          # offline harness check
  python -m eval.evaluate --model qwen3.6-27b                                               # latest version of every prompt
  python -m eval.evaluate --model gpt-oss-20b --versions compliance_classifier=1.1.0 --mode e2e
Outputs (in --out, default runs/<model>_<mode>_<timestamp>/):
  results.jsonl   one line per case with every stage's output, validity, errors, tokens, latency
  summary.json    all metrics (eval/metrics.py)
  run_meta.json   model, provider, quantisation, hardware, prompt versions, seed, git commit
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import summarise                       # noqa: E402
from pipeline.llm_client import ChatClient, MockClient, load_models   # noqa: E402
from pipeline.run import STAGES, run_case                 # noqa: E402
from registry.registry import Registry                    # noqa: E402


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _parse_versions(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if k not in STAGES:
            raise SystemExit(f"unknown prompt {k}; choose from {STAGES}")
        out[k] = v
    return out


def _serialise(stage_out):
    r = stage_out["result"]
    return {"version": stage_out["version"],
            "output": r.output.model_dump(mode="json") if r.output is not None else None,
            "first_pass_valid": r.first_pass_valid, "valid_after_repair": r.valid_after_repair,
            "errors": r.errors, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
            "latency_s": round(r.latency_s, 3), "refusal": r.refusal,
            "raw": r.raw if not r.valid_after_repair else ""}      # keep raw text only for failures


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in models/config.yaml, or 'mock'")
    ap.add_argument("--versions", nargs="*", help="prompt_id=semver pins; default latest")
    ap.add_argument("--mode", choices=["isolated", "e2e"], default="isolated")
    ap.add_argument("--golden", default=str(ROOT / "data" / "golden_set.jsonl"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--stages", nargs="*", help="isolated mode: only call these prompts; reuse the rest from --base")
    ap.add_argument("--base", help="earlier run folder whose results are reused for the stages not called")
    a = ap.parse_args(argv)
    skip, base = frozenset(), {}
    if a.stages:
        if a.mode != "isolated" or not a.base:
            ap.error("--stages needs --mode isolated and --base <earlier run folder>")
        skip = frozenset(set(STAGES) - set(a.stages))
        base = {json.loads(l)["case_id"]: json.loads(l) for l in
                (Path(a.base) / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    cases = [json.loads(l) for l in Path(a.golden).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        cases = cases[:a.limit]
    reg = Registry()
    versions = _parse_versions(a.versions)
    if a.model == "mock":
        client, meta_model = MockClient(), {"provider": "mock"}
    else:
        client, meta_model = ChatClient(a.model, seed=a.seed), load_models()["models"][a.model]

    out = Path(a.out or ROOT / "runs" / f"{a.model}_{a.mode}_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = {}
    if res_path.exists():                                  # resume: keep every case that already scored
        prev = [json.loads(l) for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        done = {r["case_id"]: r for r in prev if "harness_error" not in r}
        if prev:
            bak = out / f"results.backup_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
            bak.write_text(res_path.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"Resuming: {len(done)} case(s) already done, kept; backup -> {bak.name}")
    records, fatal = [], None
    tmp = out / "results.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for case in tqdm(cases, desc=a.model):
            if case["case_id"] in done:
                rec = done[case["case_id"]]
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            if fatal:                                      # stop calling the API after a key or quota error
                rec = {"case_id": case["case_id"], "tags": case.get("tags", []), "expected": case["expected"],
                       "stages": {}, "harness_error": f"not run: {fatal}"}
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            try:
                stages = run_case(case, client, reg, versions, mode=a.mode, skip=skip)
                ser = {k: _serialise(v) for k, v in stages.items()}
                for pid in skip:                                    # reused stage results, same order as STAGES
                    ser[pid] = base[case["case_id"]]["stages"][pid]
                ser = {pid: ser[pid] for pid in STAGES if pid in ser}
                rec = {"case_id": case["case_id"], "tags": case.get("tags", []), "expected": case["expected"],
                       "stages": ser}
            except Exception as e:                                       # network or harness error: keep going
                rec = {"case_id": case["case_id"], "tags": case.get("tags", []), "expected": case["expected"],
                       "stages": {}, "harness_error": repr(e)[:500]}
                msg = repr(e)
                if "401" in msg or "403" in msg or "RateLimitExhausted" in msg:
                    fatal = msg[:160]
                    print(f"\nStopping API calls: {fatal}")
            records.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(res_path)

    used = {pid: reg.get(pid, versions.get(pid)).version for pid in STAGES}
    if skip:
        used.update({pid: f"reused from {Path(a.base).name}" for pid in skip})
    meta = {"model": a.model, **meta_model, "mode": a.mode, "seed": a.seed, "prompt_versions": used,
            "golden": Path(a.golden).name, "n_cases": len(cases), "git_commit": _git_commit(),
            "started": out.name, "harness_errors": sum("harness_error" in r for r in records)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary = summarise(records, meta_model.get("price_in"), meta_model.get("price_out"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    d, c, v = summary["decision"], summary["classifier"], summary["validity"]
    print(f"\n{a.model} | {a.mode} | {len(cases)} cases -> {out}")
    errs = [r for r in records if "harness_error" in r]
    if errs:
        print(f"  {len(errs)} case(s) failed before scoring. First error: {errs[0]['harness_error'][:300]}")
    for st, s in v.items():
        print(f"  {st:24s} valid first pass {s['first_pass_valid_pct']:5.1f}%  after repair {s['valid_after_repair_pct']:5.1f}%")
    if c:
        print(f"  category acc {c['category_accuracy_pct']}%  restricted recall {c['restricted_recall']}  precision {c['restricted_precision']}")
    if d:
        print(f"  decision acc {d['decision_accuracy_pct']}%  macro-F1 {d['decision_macro_f1']}  reason F1 {d['reason_code_micro_f1']}  unsafe GO_LIVE {d['unsafe_go_live']}")
    return out


if __name__ == "__main__":
    main()
