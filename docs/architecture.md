# System Architecture

## 1. High-Level Architecture

```mermaid
flowchart TD
    A[Public Retail and E-commerce Documents] --> B[Document Ingestion]
    B --> C[Text, Table and Image Extraction]
    C --> D[Chunking and Metadata]
    D --> E[Embedding and Indexing]
    E --> F[Chroma Vector Index]
    D --> G[BM25 Sparse Index]
    H[User Query] --> I[Hybrid Retrieval]
    F --> I
    G --> I
    I --> J[Ranked Evidence Chunks]
    J --> K[Prompt Construction and Guardrails]
    K --> L[Groq LLM]
    L --> M[Citation and Answer Validation]
    M --> N[Grounded Answer or Refusal]
```

## 2. OM Component: Answer Generation and Guardrails

```mermaid
flowchart TD
    A[User Query] --> B[Input Validation]
    B -->|Rejected| C[Safe Refusal]
    B -->|Allowed| D[Retrieve Evidence]
    D --> E{Sufficient Evidence?}
    E -->|No| C
    E -->|Yes| F[Select Prompt Variant]
    F --> G[Build Evidence-Grounded Prompt]
    G --> H[Groq LLM]
    H --> I[Extract Answer and Citations]
    I --> J{Citations Grounded?}
    J -->|No| C
    J -->|Yes| K[Return Answer]
    K --> L[Log Metrics]
    C --> L
    L --> M[Evaluation Pipeline]
```

## 3. Main Components

| Component | Responsibility |
|---|---|
| Ingestion | Extracts document text, tables and images |
| Chunking | Creates evidence chunks with source metadata |
| Chroma | Dense vector retrieval |
| BM25 | Lexical retrieval |
| Hybrid retriever | Combines rankings using reciprocal rank fusion |
| Guardrails | Checks input, scope, PII, injection and rate limits |
| Prompt variants | Compares five answer-generation strategies |
| Groq LLM | Generates evidence-grounded answers |
| Citation validation | Checks cited source IDs against retrieved evidence |
| Evaluation | Measures correctness, numeric match, citations, refusals and latency |

## 4. Answer Generation Variants

- Zero-shot
- F-string
- Three-shot
- Jinja2
- ReAct-style (`react_create`)

## 5. Evidence and Safety Flow

The system uses retrieved chunks as evidence rather than relying on unsupported model knowledge. Queries that fail validation or lack sufficient evidence receive a safe refusal. Generated answers are expected to cite source chunk identifiers.

```
