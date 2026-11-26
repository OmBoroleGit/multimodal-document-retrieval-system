
from jinja2 import Template
from retrieval_contract import Chunk

def get_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{c.chunk_id}] ({c.modality}) {c.text}"
        for c in chunks
    )


def zero_shot(query: str, chunks: list[Chunk]) -> str:
    return f"""
Answer the question using the provided evidence.
Do not invent facts. Cite source IDs.

Evidence:
{get_context(chunks)}

Question: {query}
Answer:
"""


def f_string_prompt(query: str, chunks: list[Chunk]) -> str:
    context = get_context(chunks)
    return f"""
You are a marketplace research analyst.
Answer accurately using only the evidence below.
Cite every factual claim with its source ID.

Evidence:
{context}

Question: {query}
"""


def three_shot(query: str, chunks: list[Chunk]) -> str:
    return f"""
You are a document research assistant.

Example 1:
Question: What was revenue growth?
Answer: Revenue grew by 12%. [source_1]

Example 2:
Question: Which category grew fastest?
Answer: Electronics grew fastest at 20%. [source_2]

Example 3:
Question: Is there evidence for a regional comparison?
Answer: The available evidence does not provide enough information.

Now answer the actual question using ONLY the evidence.
Cite the real source IDs.

Evidence:
{get_context(chunks)}

Question: {query}
Answer:
"""


def jinja2_prompt(query: str, chunks: list[Chunk]) -> str:
    template = Template("""
You are a retail marketplace research analyst.

Use the following evidence to answer the question.
Cite source IDs and do not invent information.

{% for chunk in chunks %}
Source: {{ chunk.chunk_id }}
Modality: {{ chunk.modality }}
Document type: {{ chunk.metadata.get("doc_type", "unknown") }}
Company: {{ chunk.metadata.get("company", "unknown") }}
Year: {{ chunk.metadata.get("year", "unknown") }}
Content: {{ chunk.text }}

{% endfor %}

Question: {{ query }}
Answer:
""")
    return template.render(query=query, chunks=chunks)


def react_create(query: str, chunks: list[Chunk]) -> str:
    return f"""
You are a careful research assistant.

REASON:
Identify what information the question requires.

ACT:
Examine the retrieved evidence, including text, tables and image descriptions.

CHECK:
Verify that each factual claim is supported by a source.

EVALUATE:
If evidence is insufficient, explicitly state the limitation.

ANSWER:
Provide a concise, cited response. Do not invent facts.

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
