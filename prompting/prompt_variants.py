from pathlib import Path

from jinja2 import Template
from retrieval_contract import Chunk


def get_context(chunks: list[Chunk]) -> str:
    """Format retrieved evidence with traceable source metadata."""
    return "\n\n".join(
        (
            f"[{c.chunk_id} | {c.doc_title} p.{c.page} | {c.modality}]\n"
            f"{c.text}"
        )
        for c in chunks
    )


def zero_shot(query: str, chunks: list[Chunk]) -> str:
    return f"""
You are a careful marketplace research analyst.
Answer the question using only the supplied evidence.
Do not invent facts. Cite every factual claim using
[SOURCE: chunk_id], using only IDs from the evidence.

Evidence:
{get_context(chunks)}

Question: {query}
Answer:
"""


def f_string_prompt(query: str, chunks: list[Chunk]) -> str:
    return f"""
You are a marketplace research analyst.
Answer accurately using only the evidence below.
Cite every factual claim using [SOURCE: chunk_id].

Evidence:
{get_context(chunks)}

Question: {query}
Answer:
"""


def three_shot(query: str, chunks: list[Chunk]) -> str:
    return f"""
You are a document research assistant.

Example 1:
Question: What was revenue growth?
Answer: Revenue grew by 12%. [SOURCE: source_1]

Example 2:
Question: Which category grew fastest?
Answer: Electronics grew fastest at 20%. [SOURCE: source_2]

Example 3:
Question: Is there evidence for a regional comparison?
Answer: The available evidence does not provide enough information.

Now answer the actual question using ONLY the supplied evidence.
Cite real source IDs using [SOURCE: chunk_id].
Never copy the example citations.

Evidence:
{get_context(chunks)}

Question: {query}
Answer:
"""


_ONTOLOGY_PATH = Path(__file__).resolve().parents[1] / "corpus" / "ontology.yaml"


def load_ontology() -> dict:
    try:
        import yaml
        return yaml.safe_load(_ONTOLOGY_PATH.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


ONTOLOGY = load_ontology()

# Answer-style rules keyed by the ontology's doc_type values.
DOC_TYPE_GUIDANCE = {
    "filing": (
        "Company filings (annual_report, quarterly_filing, earnings_release, "
        "transcript): quote the exact reported figure, its unit and its period."
    ),
    "deck": (
        "Presentations (earnings_presentation, investor_presentation, "
        "training_deck): slide figures may be rounded; say so if relevant."
    ),
    "secondary": (
        "analyst_deck is a secondary summary, not a company publication: "
        "prefer a company filing when both give a figure."
    ),
    "public": (
        "Industry, statistics, policy and regulation documents: name the "
        "publisher and the reference period."
    ),
}
_DOC_TYPE_GROUP = {
    "annual_report": "filing", "quarterly_filing": "filing",
    "earnings_release": "filing", "transcript": "filing",
    "earnings_presentation": "deck", "investor_presentation": "deck",
    "training_deck": "deck", "analyst_deck": "secondary",
}

_JINJA2_TEMPLATE = Template("""
You are a retail marketplace research analyst.
Use only the supplied evidence. Do not invent facts.
Cite factual claims using [SOURCE: chunk_id].

Answer-style rules for the document types in this evidence:
{% for rule in rules %}- {{ rule }}
{% endfor %}
{% for chunk in chunks %}
Source: [{{ chunk.chunk_id }} | {{ chunk.doc_title }} p.{{ chunk.page }} | {{ chunk.modality }}]
{% for field in fields if chunk.metadata.get(field) not in (None, "", "unknown") %}{{ field }}: {{ chunk.metadata.get(field) }}
{% endfor %}Content: {{ chunk.text }}

{% endfor %}
Question: {{ query }}
Answer:
""")


def jinja2_prompt(query: str, chunks: list[Chunk]) -> str:
    """Jinja2 template whose metadata placeholders and style rules come from ontology.yaml."""
    doc_fields = list((ONTOLOGY.get("document_fields") or {}).keys())
    fields = [f for f in doc_fields if f not in ("sensitivity",)] + ["section"]
    if not doc_fields:
        fields = ["doc_type", "company", "year", "section"]
    known = set((ONTOLOGY.get("document_fields") or {})
                .get("doc_type", {}).get("values", []) or [])
    groups = []
    for chunk in chunks:
        doc_type = chunk.metadata.get("doc_type")
        if known and doc_type not in known:
            continue
        group = _DOC_TYPE_GROUP.get(doc_type, "public")
        if group not in groups:
            groups.append(group)
    rules = [DOC_TYPE_GUIDANCE[g] for g in groups] or [DOC_TYPE_GUIDANCE["filing"]]
    return _JINJA2_TEMPLATE.render(query=query, chunks=chunks,
                                   fields=fields, rules=rules)


def instruction_prompt(instruction: str):
    """Variant built from a free-text instruction (used by the self-improving loop)."""
    def build(query: str, chunks: list[Chunk]) -> str:
        return (
            f"{instruction.strip()}\n\nEvidence:\n{get_context(chunks)}"
            f"\n\nQuestion: {query}\nAnswer:\n"
        )
    return build


def react_create(query: str, chunks: list[Chunk]) -> str:
    return f"""
You are a careful research assistant.

REASON:
Identify what information the question requires.

ACT:
Examine the retrieved text, tables and image descriptions.

CHECK:
Verify that every factual claim is supported by the evidence.
Cite claims using [SOURCE: chunk_id].

EVALUATE:
If evidence is insufficient, explicitly state the limitation.
Do not invent facts or citations.

ANSWER:
Provide a concise, evidence-grounded response.

Evidence:
{get_context(chunks)}

Question: {query}
"""


PROMPT_VARIANTS = {
    "zero_shot": zero_shot,
    "f_string": f_string_prompt,
    "three_shot": three_shot,
    "jinja2": jinja2_prompt,
    "react_create": react_create,
}


def build_variant(name: str, query: str, chunks: list[Chunk]) -> str:
    if name not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt variant: {name}")

    return PROMPT_VARIANTS[name](query, chunks)
