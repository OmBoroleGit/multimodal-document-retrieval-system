# Cross-border listing go-live gate (AE → SA): a versioned prompt registry with schema-validated evaluation

PCAM ZG516 Applied Generative AI, Assignment 2, Part B (individual). Dolsy.

A marketplace lets UAE sellers list products for Saudi buyers. Before a listing goes live on the AE→SA lane, it must
pass the cross-border rules: seller terms accepted, a 6-digit HSN, chargeable weight under 25 kg, no Saudi-restricted
category or brand, no counterfeit wording, no seller-risk or SKU commercial block. Lookups and thresholds are plain
code. The LLM handles the parts that need reading: **what the product really is** (intimate items listed as toys),
**weights hidden in text** ("set of 4, 7 kg each"), HSN written in the description, brand variants, replica wording,
and a **bilingual English/Arabic message** to the seller.

All data in this repo is synthetic. See `data/DATA_STATEMENT.md`.

## Pipeline

```
ListingInput ──► listing_extractor ──► compliance_classifier ──► golive_decision ──► seller_message
 (+ seller flags,    facts from text       true category,           GO_LIVE / NEEDS_FIX /    EN + AR message,
  SKU block)                               SA restrictions          HOLD_FOR_REVIEW / BLOCK  fix steps
                         │                                              ▲
                         └── chargeable weight computed in code ────────┘
```

Every prompt output is a Pydantic v2 model. Business rules are validators, so "valid" means that the JSON parses
*and* the rules hold (e.g. OVERWEIGHT is present exactly when weight ≥ 25 kg, a NEEDS_FIX decision has only fixable
reasons, the Arabic message is in Arabic, the seller message never mentions fraud or risk flags).

## Repo layout

| Path | What it is |
|---|---|
| `config/rules.yaml` | Single source of truth for the rules: categories, SA restrictions, brands, weight, reason codes (owner, fixable, Seller Terms clause), seller-message rules |
| `schemas/` | Pydantic models for the input and for the four prompt outputs, with the business-rule validators |
| `registry/prompts/<id>/<semver>.yaml` | The prompt registry: one YAML file per prompt version (metadata, template, few-shots, per-model variants, changelog) |
| `registry/registry.py` | `Registry().list()`, `.get(id, version, model)`, `.render(spec, input)` |
| `models/config.yaml` | Providers, model IDs, quantisation, hardware, prices |
| `pipeline/` | LLM client (OpenAI-compatible), mock client, rule engine, the 4-stage runner |
| `eval/` | `evaluate.py` (CLI) and `metrics.py` |
| `baselines/keyword_baseline.py` | Non-LLM keyword baseline, for the "what does the LLM add" comparison |
| `tools/build_golden.py` | Builds the golden set from short hand-written cases (`data/cases.yaml`); labels that follow from the rules are computed, not typed |
| `tools/inject_fewshots.py` | Copies built few-shots (`data/fewshot_cases.yaml`) into a prompt version |
| `check_golden.py` | Validates the golden set against the schemas and the rule engine |
| `token_count.py` | Token budget per prompt version |
| `data/golden_set.jsonl` | Golden cases (synthetic) |
| `tests/` | Offline tests (`pytest -q`), with 3 dummy cases in `tests/fixtures/` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY=...          # Qwen3-32B and gpt-oss-20b
# DeepSeek, free: Ollama on your Mac (no key) or OpenRouter :free (export OPENROUTER_API_KEY=...)
pytest -q                        # offline, no keys needed
```

Check the `model_id` values in `models/config.yaml` against the providers' current model lists before the first run.

## Running

```bash
python check_golden.py                                   # gold labels agree with schemas and rules
python token_count.py                                    # token budget table
python -m baselines.keyword_baseline                     # keyword baseline
python -m eval.evaluate --model mock --golden tests/fixtures/dummy_cases.jsonl   # harness check

python -m eval.evaluate --model qwen3.8-27b                # isolated: each prompt gets gold upstream inputs
python -m eval.evaluate --model gpt-oss-20b
python -m eval.evaluate --model deepseek-r1-8b-local   # needs `ollama serve` running
python -m eval.evaluate --model qwen3.8-27b --mode e2e     # errors propagate through the chain

# prompt v1 -> v2 comparison
python -m eval.evaluate --model qwen3.8-27b --versions compliance_classifier=1.0.0
python -m eval.evaluate --model qwen3.8-27b --versions compliance_classifier=1.1.0
```

Each run writes `runs/<model>_<mode>_<timestamp>/results.jsonl`, `summary.json` and `run_meta.json`
(model, provider, quantisation, hardware, prompt versions, seed, git commit).

## Metrics

| Area | Metric |
|---|---|
| Structure | schema validity first pass, and after one repair attempt (reported separately); refusals |
| Extractor | field accuracy (brand, HSN, pack qty, total weight ±5%, counterfeit yes/no, injection) |
| Classifier | category accuracy and macro-F1; **restricted recall** (missed restricted items are the costly error) and precision; mismatch accuracy |
| Decision | accuracy, macro-F1, reason-code micro-F1, exact reason set, owner accuracy, **unsafe GO_LIVE count**, confusion |
| Message | rule pass rate (Arabic script, no forbidden terms, codes match, fix steps when fixable) |
| Ops | p50/p95 latency, mean tokens in/out, cost per run |
| Errors | not JSON, extra keys, schema type, business rule, refusal; per stage |

## Prompt versioning

Semantic versions per prompt: **major** = output schema change; **minor** = instruction or few-shot change;
**patch** = wording fix. A new version is a new file (`1.1.0.yaml`) with a changelog entry; old versions stay so
any run can be reproduced. Per-model differences (Qwen `/no_think`, gpt-oss `reasoning_effort`, think-tag stripping,
JSON mode) live in `model_variants` inside the prompt file, not in code.

## What is left to do (Dolsy)

- [ ] Review and rewrite the drafted instructions in `registry/prompts/*/1.0.0.yaml` in your own words
- [ ] Review the few-shot cases in `data/fewshot_cases.yaml`; rebuild with `python tools/build_golden.py --fewshots`
      then `python tools/inject_fewshots.py 1.0.0`
- [ ] Golden set: write 24+ cases in `data/cases.yaml` (8 drafted, plan for the rest at the bottom), at least 5
      tagged `edge`; `python tools/build_golden.py` writes `data/golden_set.jsonl` and runs the checks
- [ ] Confirm volumetric divisor (5000 assumed in `config/rules.yaml`)
- [ ] Runs on the three models; v1 → v2 of one prompt (suggested: `compliance_classifier`)
- [ ] Report (≤ 8 pages)

## Golden case format (one JSON object per line)

```json
{"case_id": "GC-001", "tags": ["misclassified", "edge"],
 "input":    {ListingInput fields: sku_id, seller_id, title, description, declared_category, declared_brand,
              hsn_code, weight_kg, dimensions, pft, pft_typical_weight_kg, seller{tnc_accepted, risk_flag},
              sku_commercial_block},
 "expected": {"extractor": {ExtractorOutput}, "classifier": {ClassifierOutput}, "decision": {DecisionOutput},
              "message_example": {SellerMessage}   (optional; used by the mock client only)}}
```

See `tests/fixtures/dummy_cases.jsonl` for three complete examples.


## Declaration of AI assistance

Claude (Anthropic) was used as a coding and writing assistant: boilerplate code (registry loader, evaluation harness with resume and rescoring, metrics, tests), formatting the author's case descriptions into YAML, and drafting the report from the results. The business rules, golden-set cases and labels, and the analysis are the author's own work.
