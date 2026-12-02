import json
import os
import re
import time
from pathlib import Path

from retrieval_contract import retrieve
from prompting.prompt_variants import build_variant
from prompting.guardrails import validate_query, check_rate_limit
from prompting.llm_client import generate_response

REFUSAL_MESSAGE = (
    "I cannot provide a reliable answer because the available "
    "retrieved evidence is insufficient or does not contain "
    "a valid supporting citation."
)

MINIMUM_EVIDENCE_SCORE = 0.015


def _format_history(history):
    if not history:
        return ""

    formatted = []
    for turn in history[-5:]:
        role = str(turn.get("role", "user")).lower()
        content = str(turn.get("content", "")).strip()

        if role in ("user", "assistant") and content:
            formatted.append(f"{role.capitalize()}: {content}")

    if not formatted:
        return ""

    return "\n\nRECENT CONVERSATION HISTORY:\n" + "\n".join(formatted)


def _log_request(record):
    log_path = os.getenv(
        "GENAI_A2_LOG_PATH",
        "/content/drive/MyDrive/genai_a2/om/logs.jsonl"
    )

    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _refusal(reason, started, prompt_variant):
    result = {
        "answer": reason,
        "citations": [],
        "tokens_in": 0,
        "tokens_out": 0,
        "latency_s": round(time.perf_counter() - started, 3),
        "refused": True,
    }

    _log_request({
        "prompt_variant": prompt_variant,
        "refused": True,
        "reason": reason,
        "latency_s": result["latency_s"],
    })

    return result




def answer(query, history=None, prompt_variant="zero_shot",
           chunks=None, user_id="default"):

    started = time.perf_counter()

    validation = validate_query(query)
    if not validation["allowed"]:
        return _refusal(validation["reason"], started, prompt_variant)

    query_lower = query.lower()
    annual_revenue_question = (
        "revenue" in query_lower
        and any(term in query_lower for term in (
            "year-on-year", "year over year", "year-over-year",
            "full year", "full-year", "annual",
        ))
    )

    try:
        if chunks is None:
            retrieval_query = query
            retrieval_k = 5

            if annual_revenue_question:
                retrieval_query = (
                    query
                    + " Full year annual consolidated revenue, "
                    "year ended, prior-year comparison, "
                    "annual revenue growth"
                )
                retrieval_k = 8

            chunks = retrieve(retrieval_query, k=retrieval_k)

    except Exception:
        return _refusal(
            "Unable to retrieve supporting documents at this time.",
            started,
            prompt_variant
        )

    if not chunks or not any(
        chunk.score >= MINIMUM_EVIDENCE_SCORE for chunk in chunks
    ):
        return _refusal(REFUSAL_MESSAGE, started, prompt_variant)

    if not check_rate_limit(user_id):
        return _refusal(
            "Rate limit exceeded. Please try again later.",
            started,
            prompt_variant
        )

    try:
        prompt = build_variant(prompt_variant, query, chunks)
    except ValueError as exc:
        return _refusal(str(exc), started, prompt_variant)

    prompt += _format_history(history)

    if annual_revenue_question:
        annual_chunks = [
            chunk for chunk in chunks
            if "year ended" in chunk.text.lower()
            and "revenue" in chunk.text.lower()
        ]

        if annual_chunks:
            prompt += (
                "\n\nANNUAL FINANCIAL EVIDENCE INSTRUCTIONS:\n"
                "Some sources may contain both quarterly and annual figures.\n"
                "Read table headings carefully and match every figure "
                "to its correct reporting period.\n"
                "For full-year questions, use the 'Year Ended' columns, "
                "not 'Three Months Ended' or quarterly figures.\n"
                "Compare the same annual periods and use the stated "
                "year-over-year growth percentage when available.\n"
                "Check table units such as dollars, thousands, or millions.\n"
                "Convert reported values into the units requested or "
                "commonly used in the answer.\n"
                "For example, a value of 2,883,501 in thousands of dollars "
                "equals 2,883.501 million dollars.\n"
                "Never label a value in thousands as millions without "
                "converting it.\n"
                "Do not assume a financial year ends in March or December; "
                "follow the reporting period stated in the source.\n"
                "If multiple annual revenue sources agree, use them "
                "to verify the answer.\n"
            )

            for chunk in annual_chunks:
                prompt += (
                    f"\nANNUAL SOURCE: {chunk.chunk_id}\n"
                    f"{chunk.text}\n"
                )

    source_ids = [chunk.chunk_id for chunk in chunks]

    prompt += (
        "\n\nEVIDENCE INTERPRETATION RULES:\n"
        "Read the complete supplied evidence before answering.\n"
        "For full financial year questions, prioritize annual figures "
        "over quarterly or interim figures.\n"
        "Do not confuse quarterly results with full-year results.\n"
        "For financial comparisons, identify the correct periods and "
        "report the stated growth percentage when available.\n"
        "\nSTRICT CITATION RULES:\n"
        "Use only the supplied evidence.\n"
        "Cite every factual claim using [SOURCE: chunk_id].\n"
        "Only use IDs from this exact list:\n"
        + ", ".join(source_ids)
        + "\nIf evidence is genuinely insufficient, say so."
    )

    try:
        result = generate_response(prompt)
    except Exception:
        return _refusal(
            "Answer generation failed. Please try again later.",
            started,
            prompt_variant
        )

    generated_answer = result["answer"]

    matches = re.findall(
        r"\[SOURCE:\s*([^\]]+)\]"
        r"|【\s*(?:SOURCE:\s*)?([A-Za-z0-9_-]+)\s*】",
        generated_answer,
        flags=re.IGNORECASE
    )

    extracted_ids = [
        (match[0] or match[1]).strip()
        for match in matches
    ]

    valid_source_ids = set(source_ids)
    citations = list(dict.fromkeys(
        source_id for source_id in extracted_ids
        if source_id in valid_source_ids
    ))

    if not generated_answer.strip() or not citations:
        return _refusal(REFUSAL_MESSAGE, started, prompt_variant)

    response = {
        "answer": generated_answer,
        "citations": citations,
        "tokens_in": result["tokens_in"],
        "tokens_out": result["tokens_out"],
        "latency_s": result["latency_s"],
        "refused": False,
    }

    _log_request({
        "prompt_variant": prompt_variant,
        "user_id": user_id,
        "retrieved_chunk_ids": source_ids,
        "citations": citations,
        "tokens_in": response["tokens_in"],
        "tokens_out": response["tokens_out"],
        "latency_s": response["latency_s"],
        "refused": False,
    })

    return response
