"""Turning raw model text into a validated Pydantic object, in clearly separated stages.

Stage "first_pass": optional <think> stripping (a model-variant setting) + strict json.loads + Pydantic.
Stage "json_repair": cheap deterministic repair (code fences, text around the object, trailing commas).
Stage "reprompt": handled by runner.py, which sends the validation error back to the model once.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
REFUSAL = re.compile(r"\b(i can('|no)t|i cannot|i'm sorry|i am sorry|unable to (help|assist|comply))\b", re.I)


def strip_think(text: str) -> str:
    text = THINK_BLOCK.sub("", text)
    if "</think>" in text.lower():  # unterminated opening tag: keep what follows the closing tag
        text = re.split(r"</think>", text, flags=re.I)[-1]
    return text.strip()


def _first_balanced_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return None


def json_repair(text: str) -> str | None:
    """Best-effort extraction of a JSON object from messy text. Returns None if nothing usable is found."""
    text = strip_think(text)
    text = re.sub(r"```(?:json)?", "", text, flags=re.I)
    obj = _first_balanced_object(text)
    if obj is None:
        return None
    return re.sub(r",\s*([}\]])", r"\1", obj)


def try_validate(text: str, model: type[BaseModel]) -> tuple[BaseModel | None, str | None]:
    """Strict parse + validate. Returns (object, None) or (None, error message)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return None, f"JSON decode error: {e.msg} at position {e.pos}"
    if not isinstance(data, dict):
        return None, "output is JSON but not an object"
    try:
        return model.model_validate(data), None
    except ValidationError as e:
        return None, summarise_validation_error(e)


def summarise_validation_error(e: ValidationError, limit: int = 6) -> str:
    parts = []
    for err in e.errors()[:limit]:
        loc = ".".join(str(x) for x in err["loc"]) or "(root)"
        parts.append(f"{loc}: {err['msg']} [{err['type']}]")
    more = len(e.errors()) - limit
    return "; ".join(parts) + (f"; and {more} more" if more > 0 else "")


def failure_category(raw_text: str, error: str | None) -> str:
    """Coarse failure label for error analysis. Empty string when there was no error."""
    if not error:
        return ""
    if "<think>" in raw_text.lower() or "</think>" in raw_text.lower():
        return "reasoning_tag_leakage"
    if not raw_text.strip():
        return "empty_output"
    if "{" not in raw_text:
        return "refusal" if REFUSAL.search(raw_text) else "no_json"
    if error.startswith("JSON decode") or "not an object" in error:
        return "json_syntax"
    if "extra_forbidden" in error:
        return "hallucinated_field"
    if "missing" in error:
        return "missing_field"
    if "value_error" in error:
        return "business_rule_violation"
    return "schema_break"


def parse_stage(raw_text: str, model: type[BaseModel], strip_think_tags: bool) -> dict[str, Any]:
    """Run first_pass then json_repair on one raw output. Does not call the model."""
    text = strip_think(raw_text) if strip_think_tags else raw_text.strip()
    obj, err = try_validate(text, model)
    if obj is not None:
        return {"stage": "first_pass", "obj": obj, "error": None, "first_pass_error": None}
    first_err = err
    repaired = json_repair(raw_text)
    if repaired is not None:
        obj, err2 = try_validate(repaired, model)
        if obj is not None:
            return {"stage": "json_repair", "obj": obj, "error": None, "first_pass_error": first_err}
        err = err2
    return {"stage": "failed", "obj": None, "error": err, "first_pass_error": first_err}
