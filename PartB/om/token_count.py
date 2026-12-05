"""Proves the registry meets the size constraints: >= 4,000 tokens in total and >= 500 per prompt.

    python token_count.py                    # best available tokenizer
    python token_count.py --tokenizer qwen   # Qwen/Qwen3-14B tokenizer (needs `transformers` and HF access)
    python token_count.py --tokenizer tiktoken

What is counted: for every prompt (latest version, and separately every version) the rendered system
message + user message, with the first few-shot input used as a placeholder instance. That text is
instructions, business rules, the taxonomy / rule tables, few-shot examples and the output-schema
description, i.e. all static prompt content.

If neither `transformers` nor `tiktoken` can be loaded the script falls back to a rough word-and-
punctuation count and says so. Re-run with a real tokenizer before reporting numbers.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from registry.registry import Registry  # noqa: E402

MIN_PER_PROMPT = 500
MIN_TOTAL = 4000


def get_counter(kind: str):
    if kind in ("auto", "qwen"):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
            return "Qwen/Qwen3-14B (transformers)", lambda t: len(tok.encode(t)), True
        except Exception as e:  # noqa: BLE001
            if kind == "qwen":
                raise SystemExit(f"Could not load the Qwen tokenizer: {e}")
    if kind in ("auto", "tiktoken"):
        try:
            import tiktoken
            enc = tiktoken.get_encoding("o200k_base")
            return "tiktoken o200k_base (close to the gpt-oss tokenizer)", lambda t: len(enc.encode(t)), True
        except Exception as e:  # noqa: BLE001
            if kind == "tiktoken":
                raise SystemExit(f"Could not load tiktoken: {e}")
    return ("APPROXIMATE word+punctuation count (no tokenizer installed)",
            lambda t: len(re.findall(r"\w+|[^\w\s]", t)), False)


def static_text(registry: Registry, prompt_id: str, version: str) -> str:
    handle = registry.get(prompt_id, version)
    placeholder = handle.spec.few_shots[0]["input"]
    r = handle.render(placeholder)
    return "\n\n".join(m["content"] for m in r.messages)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="auto", choices=["auto", "qwen", "tiktoken", "approx"])
    args = ap.parse_args()

    name, count, real = get_counter(args.tokenizer)
    reg = Registry()
    print(f"Tokenizer: {name}\n")
    print(f"{'prompt_id':<22}{'version':<9}{'tokens':>8}  {'latest':<7}{'>=500':<6}")
    rows, latest_total, all_total, ok = [], 0, 0, True
    for pid in reg.ids():
        for v in reg.versions(pid):
            n = count(static_text(reg, pid, v))
            is_latest = v == reg.latest(pid)
            all_total += n
            if is_latest:
                latest_total += n
                ok &= n >= MIN_PER_PROMPT
            print(f"{pid:<22}{v:<9}{n:>8}  {'yes' if is_latest else '':<7}{'ok' if n >= MIN_PER_PROMPT else 'LOW':<6}")
            rows.append((pid, v, n, is_latest))
    print(f"\nTotal, latest version of each prompt : {latest_total}  (need >= {MIN_TOTAL})")
    print(f"Total, every version in the registry  : {all_total}")
    ok &= latest_total >= MIN_TOTAL
    if not real:
        print("\nWARNING: approximate count. Install `transformers` or `tiktoken` and re-run before reporting.")
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
