# Declaration of AI coding-assistant use

Required by the assignment (constraint 17): AI coding assistants may be used for boilerplate, and the use must be
declared. Prompts, business rules, the golden set and the analysis must be the student's own work.

**Student:** Om Borole - 2025PAML527

**Assistant used:** Claude (Anthropic), in a chat session.

**What the assistant generated (boilerplate and scaffolding):**

* Repository structure, `registry/registry.py`, `token\_count.py`, `eval/` harness (runner, parsing, metrics code,
backends, comparison and gate script), `pipeline.py`, tests, README.
* Suggested draft wording for several parts of the report (Anchor, Apply, and parts of Analyse and Reflect), and the formatting of the results tables from my run outputs.

**What the student did to make it their own:** I ran all evaluations myself on a free Google Colab T4 GPU with three open-weight models. I reviewed the golden-set labels and kept four disputed cases (G05, G08, G16, G20) after deciding each one myself. I replaced six golden-set cases (1 to 6) with products of my own invention. I found that Qwen3 over-applied rule R2 and added an explicit scope sentence in a new prompt version, catalogue\_validator 1.0.1. I reworded business rules R3, R6 and R9 in my own words and reviewed the full rule table. I described the organisation scenario and chose the assumptions (4 minutes per listing, 15% with errors) myself.

**Not delegated:** the choice of models for each prompt, the interpretation of the results, and the decisions in the report. I reviewed and edited the assistant's draft wording and agree with it.

Signed: Om Borole  Date: 05-12-2026

