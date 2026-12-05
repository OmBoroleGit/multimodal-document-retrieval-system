# Retail Catalogue Normalisation: Versioned Prompt Registry (PCAM ZG516, Assignment 2, Part B)

A production-shaped prompt registry for a four-stage retail pipeline. Messy supplier listings go in; validated,
structured catalogue entries (or a review/reject decision) come out.

```
raw listing -> attribute_extractor -> category_classifier -> catalogue_validator -> (approved only) listing_writer
```

| Prompt | Role | Versions | Output contract |
|---|---|---|---|
| `attribute_extractor` | Extractor | 1.0.0 | `ExtractorOutput` |
| `category_classifier` | Classifier | 1.0.0 (flat), 1.1.0 (hierarchical + disambiguation) | `ClassifierOutput` |
| `catalogue_validator` | Validator (SOP rules R1 to R10) | 1.0.0 | `ValidatorOutput` |
| `listing_writer` | Generator | 1.0.0 | `WriterOutput` |

All data is synthetic (see `data/DATA_STATEMENT.md`). Models: open-weight only (Qwen3-14B, DeepSeek-R1-Distill-Qwen-14B, gpt-oss-20b), run through Ollama.

## Setup (free)

**Recommended: free Google Colab GPU.** Open `colab/PART_B_Colab.ipynb` in Google Colab, set the runtime to a T4 GPU and
run the cells top to bottom. The notebook installs Ollama, pulls the three models, runs the tests, runs the full
evaluation for every model, saves results to your Drive and prints the report tables.

**Your own machine** (needs about 16 GB of RAM or VRAM): `pip install -r requirements.txt`, install Ollama, then
`ollama pull qwen3:14b`, `ollama pull deepseek-r1:14b`, `ollama pull gpt-oss:20b`, and start the server with a larger
context window (the prompts are long): `OLLAMA_CONTEXT_LENGTH=12288 ollama serve`.

**Hosted endpoints:** `models/config.hosted.yaml` (use `--config models/config.hosted.yaml`). Groq serves gpt-oss-20b
for free with rate limits; OpenRouter models cost a few cents.

Fill the `FILL:` fields in `models/config.yaml` with the values the notebook prints (quantisation, hardware).

## Reproduce the evaluation (one command)

```bash
python eval/evaluate.py --model qwen3-14b --prompt-version latest
```

Repeat with `--model deepseek-r1-distill-qwen-14b` and `--model gpt-oss-20b`. Useful variants:

```bash
python eval/evaluate.py --model qwen3-14b --prompt category_classifier --prompt-version 1.0.0   # v1 of one prompt
python eval/evaluate.py --model qwen3-14b --prompt-version category_classifier=1.0.0,catalogue_validator=1.0.0
python eval/evaluate.py --model gpt-oss-20b --disable-response-format    # if the endpoint rejects response_format
python eval/evaluate.py --model qwen3-14b --dry-run                      # print the rendered prompts, no model call
```

Fixed seed (`models/config.yaml`, default 42) and temperature 0.0 (0.6 for the DeepSeek-R1 distill, as its authors recommend; seed still fixed). Outputs, per model, in `eval/results/<model>/`:
`<prompt>@<version>.per_case.jsonl|csv` (every case, raw output, parsed output, scores, repair stage),
`summary.csv` and `run_meta.jsonl` (config, versions, golden-set hash, git revision).

Then build the report tables:

```bash
python eval/compare.py table                                    # prompt x model results table
python eval/compare.py versions --prompt category_classifier    # v1.0.0 vs v1.1.0, per model
python eval/compare.py gate --baseline qwen3-14b --candidate gpt-oss-20b   # migration regression gates
python eval/compare.py best                                     # best model per prompt (selection option b)
python eval/error_analysis.py --examples 3                      # error counts, injection outcomes, annotated examples
python token_count.py                                           # proves >= 4,000 tokens, each prompt >= 500
python pipeline.py --model qwen3-14b --case G12                 # one listing through all four stages
python -m pytest -q tests                                       # schemas, registry, golden set, parsing, metrics
```

## Validity is reported in three separate stages (nothing hidden)

| Stage | Meaning |
|---|---|
| `first_pass` | strict JSON (after the model variant's own `<think>` stripping) that validates against the Pydantic schema |
| `json_repair` | valid only after deterministic repair: code fences, text around the object, trailing commas |
| `reprompt` | valid only after one re-prompt that sends the validation error back |

Task metrics are computed on the final outputs, and also on first-pass-only outputs (`fp_*` columns) so repair cannot
mask a weak model.

## Repository layout

```
registry/prompts/*.yaml      one file per prompt version (id, version, owner, description, task_type, input/output
                             schema, system_prompt, template, few_shots, variables, model_variants, default_params,
                             changelog, created_at)
registry/registry.py         load / list / get(id, version, model) / render / lint
schemas/catalogue.py         Pydantic v2 input and output models, enums, nested models, constraints, business validators
schemas/business_rules.py    the SOP rule table and a deterministic rule engine (labels for the validator stage)
schemas/taxonomy.py          category tree used by prompts, validators and the golden set
data/golden_set.jsonl        24 cases (8 easy, 8 medium, 4 hard, 4 edge); data/build_golden_set.py regenerates it
data/DATA_STATEMENT.md       data handling statement and label provenance
eval/                        evaluate.py, metrics.py, runner.py, parsing.py, llm.py, compare.py, error_analysis.py, results/
models/config.yaml           endpoints, quantisation, hardware, prices per model
token_count.py               token counts per prompt and in total
pipeline.py                  end-to-end run, optionally with a different model per stage
tests/                       pytest suite
docs/AI_ASSISTANT_DECLARATION.md, report/REPORT_OUTLINE.md
colab/PART_B_Colab.ipynb     one-notebook free run on a Colab GPU
```

## Design notes

* **Prompt composition.** System prompt, task template, few-shot examples, typed variables and the output contract
  (rendered from the Pydantic schema) are separate parts of each YAML entry.
* **Model portability.** One registry entry runs on every model. Differences live in `model_variants`: Qwen3 gets the
  `/no_think` switch and think-tag stripping, the DeepSeek-R1 distill gets think-tag stripping and a larger token
  budget, gpt-oss gets `reasoning_effort` and a `json_schema` response format.
* **Evaluation in isolation.** Each prompt is fed gold upstream labels, so a stage is scored on its own quality.
  `pipeline.py` shows the chained behaviour.
* **Injection defences.** Delimited untrusted text, explicit rules in every prompt, a `suspicious_instructions` flag
  extracted by stage 1 and rule R10 in stage 3, plus an injection case in the golden set.

## Before you submit

* Everything marked `FILL:` in `models/config.yaml` and the bracketed notes in `data/DATA_STATEMENT.md`.
* Review the golden-set labels yourself and fill `reviewed_by` / `review_date`. The business rules, golden set and
  analysis must be your own work; edit them to match what you know of real catalogue practice.
* Run `python token_count.py` with `transformers` or `tiktoken` installed so the count uses a real tokenizer.
* Run the evaluation on three real models. The `mock` model in the config only tests the harness: never report its numbers.
* Complete `docs/AI_ASSISTANT_DECLARATION.md` and write `report.pdf` (outline in `report/REPORT_OUTLINE.md`).
