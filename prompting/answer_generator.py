
import re

from retrieval_contract import Chunk
from prompting.prompt_variants import build_variant
from prompting.guardrails import validate_request
from prompting.llm_client import generate_response


def answer(
    query: str,
    history: list[dict] | None = None,
    prompt_variant: str = "zero_shot",
    chunks: list[Chunk] | None = None,
    user_id: str = "default"
) -> dict:

    if chunks is None:
        chunks = []

    # 1. Validate request using guardrails
    validation = validate_request(
        query=query,
        chunks=chunks,
        user_id=user_id
    )

    if not validation["allowed"]:
        return {
            "answer": validation["reason"],
            "citations": [],
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_s": 0.0,
            "refused": True,
            "prompt": None,
            "prompt_variant": prompt_variant
        }

    # 2. Build selected prompt variant
    prompt = build_variant(
        prompt_variant,
        query,
        chunks
    )

    # 3. Add strict grounding and citation instructions
    source_ids = [chunk.chunk_id for chunk in chunks]

    prompt += (
        "\n\nIMPORTANT RULES:\n"
        "Answer using only the supplied source material.\n"
        "Do not invent facts or citations.\n"
        "If the sources do not contain the answer, say so.\n"
        "Cite supporting sources using exactly this format: "
        "[SOURCE: chunk_id].\n"
        "Only cite IDs from this available list: "
        + ", ".join(source_ids)
    )

    # 4. Generate a real answer using Groq
    result = generate_response(prompt)

    # 5. Extract citations and reject unknown source IDs
    cited_ids = re.findall(
        r"\[SOURCE:\s*([^\]]+)\]",
        result["answer"]
    )

    valid_ids = set(source_ids)

    citations = list(dict.fromkeys(
        source_id.strip()
        for source_id in cited_ids
        if source_id.strip() in valid_ids
    ))

    return {
        "answer": result["answer"],
        "citations": citations,
        "tokens_in": result["tokens_in"],
        "tokens_out": result["tokens_out"],
        "latency_s": result["latency_s"],
        "refused": False,
        "prompt": prompt,
        "prompt_variant": prompt_variant,
        "model": result["model"]
    }
