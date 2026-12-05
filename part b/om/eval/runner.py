"""Runs one prompt on one input against one backend, with separately reported repair stages.

first_pass   : output (after optional <think> stripping from the model variant) is strict JSON that
               validates against the output schema.
json_repair  : valid only after cheap deterministic repair (code fences, text around the object, trailing commas).
reprompt     : valid only after one re-prompt that sends the validation error back to the model.
failed       : still invalid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from eval.llm import Backend, rough_tokens
from eval.parsing import failure_category, parse_stage, try_validate, json_repair, strip_think
from registry.registry import ResolvedPrompt


@dataclass
class RunResult:
    obj: BaseModel | None
    stage: str
    first_pass_valid: bool
    first_pass_obj: BaseModel | None
    failure_category: str
    final_error: str | None
    raw_outputs: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    latency_first_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    n_calls: int = 0

    @property
    def final_valid(self) -> bool:
        return self.obj is not None


def run_prompt(handle: ResolvedPrompt, backend: Backend, inputs: dict[str, Any] | BaseModel, *, seed: int,
               gold: dict[str, Any] | None = None, case_id: str = "", allow_reprompt: bool = True,
               use_response_format: bool = True) -> RunResult:
    rp = handle.render(inputs)
    strip = bool(rp.variant.get("strip_think_tags", False))
    meta = {"gold": gold, "case_id": case_id, "prompt_id": rp.prompt_id}

    resp = backend.generate(rp, seed=seed, meta=meta, use_response_format=use_response_format)
    in_tok = resp.input_tokens if resp.input_tokens is not None else sum(rough_tokens(m["content"]) for m in rp.messages)
    out_tok = resp.output_tokens if resp.output_tokens is not None else rough_tokens(resp.text)
    res = RunResult(obj=None, stage="failed", first_pass_valid=False, first_pass_obj=None, failure_category="",
                    final_error=None, raw_outputs=[resp.text], latency_s=resp.latency_s,
                    latency_first_s=resp.latency_s, input_tokens=in_tok, output_tokens=out_tok, n_calls=1)

    # strict first pass: only the variant's own think-stripping is allowed
    text = strip_think(resp.text) if strip else resp.text.strip()
    first_obj, first_err = try_validate(text, rp.output_model)
    if first_obj is not None:
        res.obj, res.stage, res.first_pass_valid, res.first_pass_obj = first_obj, "first_pass", True, first_obj
        return res
    res.failure_category = failure_category(resp.text, first_err)

    parsed = parse_stage(resp.text, rp.output_model, strip)
    if parsed["obj"] is not None:
        res.obj, res.stage = parsed["obj"], "json_repair"
        return res
    res.final_error = parsed["error"] or first_err

    if allow_reprompt:
        messages = rp.messages + [
            {"role": "assistant", "content": resp.text},
            {"role": "user", "content": "Your previous reply failed validation: "
             f"{res.final_error}\nReturn ONLY the corrected JSON object, with no commentary."},
        ]
        r2 = backend.generate(rp, seed=seed, meta={**meta, "repair": True}, messages=messages,
                              use_response_format=use_response_format)
        res.n_calls += 1
        res.raw_outputs.append(r2.text)
        res.latency_s += r2.latency_s
        res.input_tokens += r2.input_tokens if r2.input_tokens is not None else sum(rough_tokens(m["content"]) for m in messages)
        res.output_tokens += r2.output_tokens if r2.output_tokens is not None else rough_tokens(r2.text)
        p2 = parse_stage(r2.text, rp.output_model, strip)
        if p2["obj"] is not None:
            res.obj, res.stage, res.final_error = p2["obj"], "reprompt", None
        else:
            res.final_error = p2["error"]
    return res
