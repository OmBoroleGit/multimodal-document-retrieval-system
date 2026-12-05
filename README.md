# Multimodal Document Retrieval System

## PCAM ZG516 - Assignment 2 Part A

A citation-grounded multimodal Retrieval-Augmented Generation (RAG) system for e-commerce and retail marketplace research.

## 1. Problem Statement

Marketplace analysts need reliable information from large collections of business documents. Relevant information may appear in narrative text, financial tables, charts, and presentation slides.

This project combines hybrid retrieval and LLM-based generation to produce evidence-supported answers with traceable citations.

## 2. Target Users and Corpus

- Marketplace category analysts.
- Seller-growth analysts.
- Researchers studying marketplace performance.

The corpus inventory contains approximately 113 public documents, including corporate reports, financial disclosures, investor presentations, and seller-policy documents.

## 3. System Architecture

```text
Public Business Documents
          |
Document Ingestion
          |
Text / Table / Image Processing
          |
Chunking and Metadata Extraction
          |
Embedding Generation + BM25 Index
          |
ChromaDB + Hybrid Retrieval (RRF)
          |
User Query -> Guardrail Validation
          |
Evidence Selection
          |
Prompt Construction
          |
Groq LLM
          |
Answer with Source Citations
          |
Evaluation and Logging
```

### Retrieval

- Dense semantic retrieval using BAAI/bge-small-en-v1.5.
- Sparse keyword retrieval using BM25.
- Reciprocal Rank Fusion (RRF) to combine rankings.
- Metadata filtering with fallback retrieval.
- Support for text, table, and image-derived evidence.

The shared retrieval interface is implemented in retrieval_contract.py and the retriever is implemented in retrieval/rag_retrieval.py.

### Answer Generation

The answer-generation pipeline validates the query, applies guardrails, retrieves supporting evidence, constructs a prompt, calls the Groq-hosted LLM, and generates a cited answer.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Environment | Google Colab |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector database | ChromaDB |
| Sparse retrieval | BM25 |
| Ranking fusion | Reciprocal Rank Fusion |
| LLM provider | Groq |
| LLM model | openai/gpt-oss-20b |
| Prompt templates | Python f-strings and Jinja2 |
| Data processing | Pandas and NumPy |
| Testing | Python unittest |

## 5. Repository Structure

```text
multimodal-document-retrieval-system/
|-- README.md
|-- docs/
|   |-- architecture.md
|   |-- lld.md
|-- retrieval_contract.py
|-- retrieval/
|   |-- rag_retrieval.py
|   |-- stub.py
|-- prompting/
|   |-- answer_generator.py
|   |-- guardrails.py
|   |-- llm_client.py
|   |-- prompt_variants.py
|-- tests/
|   |-- test_guardrails.py
|-- eval/
|   |-- golden_set.csv
|   |-- prompt_ablation_live_results.csv
|   |-- prompt_ablation_manual_scored.csv
|   |-- prompt_ablation_scored_v2.csv
|   |-- score_prompt_ablation.py
|   |-- post_fix_validation.csv
|-- notebooks/
    |-- 01_collect_corpus.ipynb
    |-- 02_ingest_index_retrieve.ipynb
    |-- 03_end_to_end.ipynb
```

The source corpus, generated chunks, retrieval configuration, and persistent index are maintained in Google Drive rather than committed to GitHub.

## 6. Prompt Engineering

Five prompt variants were implemented and evaluated:

- zero_shot: direct instruction-based prompting.
- f_string: Python f-string prompt construction.
- three_shot: few-shot prompting with examples.
- jinja2: Jinja2 template-based prompting.
- react_create: reasoning-oriented prompt variant.

The variants instruct the model to answer using supplied evidence and provide source citations.

## 7. Guardrails

Implemented in prompting/guardrails.py:

- Maximum query-length validation.
- Prompt-injection pattern detection.
- Domain relevance validation.
- Email and phone-number PII detection.
- Aadhaar-like identifier detection.
- Request rate limiting.
- Evidence sufficiency checks.
- Citation-grounded generation.
- Refusal when supporting evidence is insufficient.

The answer generator uses a minimum evidence-score threshold of 0.015.

## 8. Evaluation Methodology

The final evaluation uses a golden set of **30 hand-checked questions** (10 text, 12 table, 8 image) and five prompt variants, giving 150 live runs. Final results are in `eval/final/RESULTS.md`, produced by `notebooks/03_end_to_end.ipynb`, and summarised in the section "Final evaluation (notebook 03)" below. The failure analysis covers three of those questions (G020, G003, G016).

### Earlier run (1 Dec 2026, first 15 questions)

The tables in this subsection are kept as a record of the first run, made on the first 15 golden questions before the annual-revenue fix: 5 prompt variants × 15 questions = 75 runs. They are superseded by the final results.

#### Prompt Variant Results

| Variant | Citation | Refusal | Manual correctness | Numeric match | Latency (s) |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 80.00% | 20.00% | 73.33% | 73.33% | 4.752 |
| F-string | 80.00% | 20.00% | 66.67% | 66.67% | 4.486 |
| Three-shot | 86.67% | 13.33% | 66.67% | 66.67% | 6.029 |
| Jinja2 | 80.00% | 20.00% | 73.33% | 73.33% | 6.629 |
| ReAct-style | 86.67% | 13.33% | 66.67% | 66.67% | 6.844 |

#### Overall Results

| Metric | Result |
|---|---:|
| Live evaluation runs | 75 |
| Overall citation rate | 82.67% |
| Overall refusal rate | 17.33% |
| Average response latency | 5.748 seconds |
| Manual correctness | 69.33% |
| Improved numeric match rate | 69.33% |

#### Improved Numeric Evaluation

The script eval/score_prompt_ablation.py implements an improved numeric matching method. It handles number words, financial units, percentages, numerical ranges, and equivalent quantities expressed at different scales.

| Metric | Original scorer | Improved scorer |
|---|---:|---:|
| Numeric matches | 37/75 | 52/75 |
| Numeric match rate | 49.33% | 69.33% |

The improved scorer recovered 15 previously missed manually correct cases without regressions on this evaluation dataset. It achieved 100% agreement with the manual labels on these 75 responses. This is dataset-specific agreement, not a general guarantee of scoring accuracy.

#### Post-Fix Validation

| Test | Expected | Actual | Status |
|---|---|---|---|
| G003 | 15.7% | 15.7% | PASS |
| G005 | £31.1 million | £31.1 million | PASS |
| G008 | €683.8 million | €683.8 million | PASS |
| G013 | €590.7 million | €590.7 million | PASS |

All four targeted post-fix validation cases passed in this spot check on 2 Dec. In the final 30-question run, G003 was answered wrongly by all five prompts (19.9% instead of 15.7%); it is one of the three failure-analysis cases.

### Evaluation Limitations

- The golden set has 30 questions (10 text, 12 table, 8 image); a larger set would give tighter estimates.
- The whole-page token baseline and the 5-run consistency test used a fixed stratified sample of 12 questions because of the Groq free-tier daily token limit.
- Consistency was measured for the production (zero-shot) prompt only.
- Model and API behaviour can affect results; Groq does not guarantee identical wording at temperature 0 with a fixed seed.
- Citation presence does not independently establish citation correctness.
- Numeric matching is heuristic and may miss contextual errors.

## 9. Setup and Execution

The project is designed to run in Google Colab.

### Install Dependencies

```bash
pip install chromadb rank-bm25 sentence-transformers groq python-dotenv jinja2 pydantic pandas numpy
```

### Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

The expected asset directory is /content/drive/MyDrive/genai_a2/. It should contain retrieval_config.json, chunks_c400.parquet, and the persistent index directory.

Set the retrieval configuration path:

```python
import os
os.environ['RETRIEVAL_CONFIG'] = '/content/drive/MyDrive/genai_a2/retrieval_config.json'
```

### Configure the API Key

Store GROQ_API_KEY in Google Colab Secrets. Do not hardcode API keys or commit secrets to GitHub.

```python
from google.colab import userdata
import os
os.environ['GROQ_API_KEY'] = userdata.get('GROQ_API_KEY')
```

### Run the RAG Pipeline

```python
from prompting.answer_generator import answer
result = answer("What was Shopify's GMV growth in 2025?")
print(result)
```

### Run Guardrail Tests

```bash
python -m unittest discover -s tests -p 'test_guardrails.py' -v
```

### Reproduce Numeric Scoring

```bash
python eval/score_prompt_ablation.py
```

This reads the existing scored evaluation CSV and generates eval/prompt_ablation_scored_v2.csv. It does not rerun the live Groq evaluations.

### Notebooks

- notebooks/01_collect_corpus.ipynb: corpus collection workflow.
- notebooks/02_ingest_index_retrieve.ipynb: ingestion, indexing, and retrieval workflow.

The existing persistent index can be reused without repeating document ingestion.

## 10. Example End-to-End Result

Query: What was Shopify's GMV growth in 2025?

Generated answer: Shopify's GMV grew by 29% in 2025.

Supporting citations: D022_p2_txt1 and D021_p39_txt1.

| Metric | Result |
|---|---:|
| Refused | No |
| Input tokens | 1,634 |
| Output tokens | 89 |
| Latency | 0.551 seconds |

## Final evaluation (notebook 03)

Golden set: 30 questions (12 table, 10 text, 8 image). Design documents: `docs/architecture.md`, `docs/lld.md`.

| variant | n | correct_% | judge_faithfulness_1to5 | numbers_grounded_% | citation_% | refusal_% | tokens_in | tokens_out | P50_s | P95_s | identical_answers_% | identical_retrieval_% | input_token_saving_vs_baseline_% (same 12 questions) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 30 | 86.7 | 4.72 | 93.1 | 96.7 | 3.3 | 2008.0 | 112.0 | 0.998 | 1.646 | 58.3 | 100.0 | 54.0 |
| F-string | 30 | 86.7 | 5.0 | 96.6 | 96.7 | 3.3 | 1994.0 | 108.0 | 0.923 | 1.538 | not run | not run | 54.3 |
| Three-shot | 30 | 86.7 | 5.0 | 96.6 | 96.7 | 3.3 | 2081.0 | 104.0 | 0.845 | 1.37 | not run | not run | 52.2 |
| Jinja2 (ontology) | 30 | 80.0 | 4.86 | 96.6 | 96.7 | 3.3 | 2269.0 | 108.0 | 0.758 | 1.053 | not run | not run | 47.7 |
| ReAct/CREATE | 30 | 86.7 | 5.0 | 96.4 | 93.3 | 6.7 | 2050.0 | 121.0 | 0.629 | 1.048 | not run | not run | 53.0 |
| Naive baseline: whole pages | 12 | 91.7 |  |  | 100.0 | 0.0 | 4069.0 | 113.0 | 0.791 | 1.222 | not run | not run | 0.0 |

## 11. Future Improvements

- Expand the golden evaluation dataset.
- Improve retrieval recall for complex financial questions.
- Strengthen table and chart understanding.
- Evaluate citation correctness in addition to citation presence.
- Improve semantic and numerical evaluation.
- Optimize response latency and token efficiency.
- Develop a user-facing analyst interface.

## 12. Contributors

- Om Borole: Prompt engineering, answer generation, guardrails, evaluation, and integration.
- Dolsy Narang: Document ingestion, multimodal processing, indexing, and retrieval implementation.

## 13. Repository

https://github.com/OmBoroleGit/multimodal-document-retrieval-system

## Disclaimer

This project is an academic prototype. Generated answers should be checked against their cited source documents before being used for business decisions.
