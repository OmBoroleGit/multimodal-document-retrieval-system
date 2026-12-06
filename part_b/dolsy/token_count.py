"""Token count of every rendered prompt (system + user, tiktoken o200k_base), for the token-budget table.

  python token_count.py                         # renders each prompt with the first case of the golden set
  python token_count.py --golden tests/fixtures/dummy_cases.jsonl

o200k_base is a proxy: Qwen, DeepSeek and gpt-oss tokenisers differ; real counts come from the API usage
fields in each run's results.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tiktoken

from pipeline.rules_engine import compute_weight
from registry.registry import Registry
from schemas import (ClassifierInput, ClassifierOutput, DecisionInput, DecisionOutput, ExtractorInput,
                     ExtractorOutput, ListingInput, MessageInput)

ap = argparse.ArgumentParser()
ap.add_argument("--golden", default="data/golden_set.jsonl")
a = ap.parse_args()
case = json.loads(Path(a.golden).read_text(encoding="utf-8").splitlines()[0])
listing = ListingInput(**case["input"])
g = case["expected"]
ext = ExtractorOutput(**g["extractor"])
cls = ClassifierOutput.model_validate(g["classifier"], context={})
dec = DecisionOutput(**g["decision"])
inputs = {
    "listing_extractor": ExtractorInput(**listing.model_dump(include=set(ExtractorInput.model_fields))),
    "compliance_classifier": ClassifierInput(title=listing.title, description=listing.description,
                                             declared_category=listing.declared_category, extracted=ext),
    "golive_decision": DecisionInput(listing=listing, extracted=ext, classification=cls,
                                     computed_chargeable_weight_kg=compute_weight(listing, ext)),
    "seller_message": MessageInput(sku_id=listing.sku_id, title=listing.title, decision=dec),
}
try:
    enc = tiktoken.get_encoding("o200k_base")       # downloads the vocabulary once (needs internet)
    count, unit = (lambda t: len(enc.encode(t))), "o200k tokens"
except Exception:
    count, unit = (lambda t: len(t) // 4), "approx tokens (chars/4; tiktoken vocab not downloadable here)"
reg = Registry()
print(unit)
print(f"{'prompt':24s} {'ver':7s} {'system':>7s} {'user':>6s} {'total':>6s}  todo")
for pid, versions in reg.list().items():
    for v in versions:
        spec = reg.get(pid, v)
        msgs = reg.render(spec, inputs[pid])
        s, u = (count(m["content"]) for m in msgs)
        todo = "TODO(Dolsy)" in spec.template["system"] or not spec.few_shots
        print(f"{pid:24s} {v:7s} {s:7d} {u:6d} {s + u:6d}  {'yes' if todo else ''}")
