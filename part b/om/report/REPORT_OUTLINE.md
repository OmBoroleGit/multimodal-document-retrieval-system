# report.pdf outline (<= 8 pages), following the Part B template

Write this yourself from your own runs. Each line says where the evidence comes from.

## Anchor (about 1 page)
- Organisation and domain: retail marketplace catalogue team (anonymised). Business process: suppliers submit listings,
  catalogue executives fix titles, units, categories and flag errors by hand before go-live. Say what it costs today
  (time per listing, error rate) from your own knowledge of the process.
- Why an LLM with structured output; what "correct" means (SOP rules R1 to R10, taxonomy labels).
- Prompt workflow diagram: extractor -> classifier -> validator -> writer (the flow at the top of the README).
- Data source and Data Handling Statement: copy the paragraph from `data/DATA_STATEMENT.md`.

## Apply (about 3 pages)
- Registry architecture: YAML per version, `registry.get(id, version, model)`, variant resolution (exact key, then
  longest prefix, then default), lint.
- Prompt inventory table: prompt id, role, versions, tokens (tokenizer used), input schema, output schema, total.
  Source: `python token_count.py`.
- Schema design: key models and the business-rule validators, each with the rule it encodes
  (taxonomy membership, confidence < 0.6 forces review, decision follows worst severity, severity fixed by SOP,
  non-product record must be empty, writer only on approved listings, banned promotional words).
- Prompt-engineering choices: few-shot selection, instruction ordering, format enforcement, injection defences.
- Version diff: `category_classifier` 1.0.0 vs 1.1.0 (see its changelog), and why.

## Analyse (about 3 pages)
- Golden set: composition (easy 8, medium 8, hard 4, edge 4), provenance (hand labels, rule-engine validator labels,
  templated writer references), how you checked it, and its limits.
- Evaluation set-up: for each model, name, size, quantisation, provider, hardware, parameters, seed
  (`eval/results/<model>/run_meta.jsonl` and `models/config.yaml`).
- Results table, prompt x model: `python eval/compare.py table`. Report first-pass and after-repair validity separately.
- Error analysis: run `python eval/error_analysis.py --examples 3` (counts per error type, injection outcomes, example cases), then read the cases and explain each one; also use `failure_categories` in `summary.csv`; 2 or 3 annotated examples each for
  schema break, hallucinated field, wrong class, reasoning-tag leakage, refusal, injection success.
- Version comparison: `python eval/compare.py versions --prompt category_classifier`.
- Iteration log (worth a short paragraph): your first Qwen3 run had Qwen3 thinking on, which used up the token limit and produced empty or
  cut-off outputs (e.g. 7 of 17 writer outputs empty, avg 766 output tokens for the extractor). You switched thinking off with
  `reasoning_effort: none` in the model variant and raised the token ceilings, then re-ran. The model-variant mechanism is what made this a one-line fix.
- Migration plan (`eval/compare.py gate`, with your own gate thresholds, rollback and canary plan) OR per-prompt model
  selection (`eval/compare.py best`, then justify each choice with the evidence).

## Reflect (about 1 page)
- What surprised you across model families (reasoning model vs instruct model with strict JSON).
- Limits of a 24-case golden set and how you would grow and refresh it.
- Production needs: monitoring, drift detection, prompt governance and approval, cost controls.
- One thing you would do differently.

## Also include
- Declaration of AI-assistant use (`docs/AI_ASSISTANT_DECLARATION.md`).
- The repo (zip or link) with the one-command reproduction in the README.
