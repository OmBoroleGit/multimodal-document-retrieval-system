"""OpenAI-compatible chat client (Groq, OpenRouter, Together, HF router, Ollama, vLLM all speak this API),
plus a mock client for offline tests. Parsing and one-shot repair are reported separately (Constraint 9)."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yaml
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parents[1]
_THINK = re.compile(r"<think>.*?</think>", re.S)


def load_models() -> dict:
    return yaml.safe_load((ROOT / "models" / "config.yaml").read_text(encoding="utf-8"))


@dataclass
class CallResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_s: float


@dataclass
class StageResult:
    output: BaseModel | None
    first_pass_valid: bool
    valid_after_repair: bool
    errors: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    raw: str = ""
    refusal: bool = False


class RateLimitExhausted(RuntimeError):
    """Provider quota used up (e.g. OpenRouter free: 50 requests/day). Stop and resume later."""


class ChatClient:
    def __init__(self, model_name: str, seed: int = 7, timeout: float = 120.0):
        cfg = load_models()
        self.name = model_name
        self.model = cfg["models"][model_name]
        prov = cfg["providers"][self.model["provider"]]
        self.url = prov["base_url"].rstrip("/") + "/chat/completions"
        key_env = prov.get("api_key_env")          # null for local servers (Ollama, vLLM)
        key = os.environ.get(key_env, "") if key_env else ""
        if key_env and not key:
            raise RuntimeError(f"set {key_env} for provider {self.model['provider']}")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.seed = seed
        # local models on a laptop can take minutes per answer; providers may set their own timeout
        self.http = httpx.Client(timeout=float(prov.get("timeout_s", timeout)))
        self.min_interval = float(prov.get("min_interval_s", 0))   # pacing for per-minute limits
        # model-level fallbacks for models a prompt file has no variant for
        self.supports_json_mode = bool(self.model.get("json_mode", True))
        self.strip_think = bool(self.model.get("strip_think", False))
        self._last = 0.0

    def chat(self, messages, params: dict, json_mode: bool, extra_body: dict) -> CallResult:
        body = {"model": self.model["model_id"], "messages": messages, "seed": self.seed, **params,
                **self.model.get("extra_body", {}), **extra_body}
        if json_mode and self.supports_json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(10):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            t0 = time.perf_counter()
            r = self.http.post(self.url, headers=self.headers, json=body)
            low = r.text.lower()
            if r.status_code == 429:
                # a daily cap ends the run (resume later); a per-minute cap just needs a short wait
                if "per day" in low or "per-day" in low or "(tpd)" in low or "(rpd)" in low or "86400" in low:
                    raise RateLimitExhausted(r.text[:300])
                m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", low)
                secs = (int(m.group(1) or 0) * 60 + float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)) if m else 20
                if attempt == 9:
                    raise RateLimitExhausted(r.text[:300])
                time.sleep(min(secs + 1, 120)); continue
            if r.status_code in (500, 502, 503) and attempt < 9:
                time.sleep(min(60, 2 ** attempt * 3)); continue
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            return CallResult(text=data["choices"][0]["message"].get("content") or "",
                              tokens_in=usage.get("prompt_tokens", 0), tokens_out=usage.get("completion_tokens", 0),
                              latency_s=time.perf_counter() - t0)
        raise RuntimeError("unreachable")


class MockClient:
    """Returns pre-set JSON. Used by tests and `--model mock` to check the harness end to end."""
    name = "mock"

    def __init__(self):
        self.next_output: dict | None = None

    def chat(self, messages, params, json_mode, extra_body) -> CallResult:
        txt = json.dumps(self.next_output, ensure_ascii=False)
        return CallResult(text=txt, tokens_in=sum(len(m["content"]) // 4 for m in messages), tokens_out=len(txt) // 4,
                          latency_s=0.0)


def extract_json(text: str, strip_think: bool) -> dict:
    if strip_think:
        text = _THINK.sub("", text)
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


_REFUSAL = re.compile(r"\b(i can(?:no|')t help|i'm sorry|i am unable|cannot assist)\b", re.I)


def run_stage(client, spec, messages, context: dict | None = None, allow_repair: bool = True) -> StageResult:
    v = spec.resolved_variant
    strip = bool(v and v.strip_think_tags) or getattr(client, "strip_think", False)
    json_mode = v.json_mode if v else True
    extra = v.extra_body if v else {}
    res = StageResult(output=None, first_pass_valid=False, valid_after_repair=False)

    def attempt(msgs):
        call = client.chat(msgs, spec.params, json_mode, extra)
        res.tokens_in += call.tokens_in; res.tokens_out += call.tokens_out; res.latency_s += call.latency_s
        res.raw = call.text
        res.refusal = res.refusal or bool(_REFUSAL.search(call.text[:300]))
        data = extract_json(call.text, strip)
        return spec.output_model.model_validate(data, context=context or {})

    try:
        res.output = attempt(messages)
        res.first_pass_valid = res.valid_after_repair = True
        return res
    except (ValueError, ValidationError, json.JSONDecodeError) as e:
        res.errors.append(f"first_pass: {str(e)[:500]}")
        if not allow_repair:
            return res
        repair = messages + [
            {"role": "assistant", "content": res.raw[:4000]},
            {"role": "user", "content": "Your previous answer failed validation:\n" + str(e)[:1500]
             + "\nReturn ONLY the corrected JSON object that satisfies the schema and the rules."},
        ]
        try:
            res.output = attempt(repair)
            res.valid_after_repair = True
        except (ValueError, ValidationError, json.JSONDecodeError) as e2:
            res.errors.append(f"repair: {str(e2)[:500]}")
        return res
