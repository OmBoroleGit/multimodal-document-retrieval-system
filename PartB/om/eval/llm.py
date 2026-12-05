"""Model backends. Every backend turns a RenderedPrompt into text plus usage and latency.

* OpenAICompatBackend: any OpenAI-compatible chat endpoint (Ollama, vLLM, LM Studio, llama.cpp server,
  Groq, Together, OpenRouter, Fireworks, Hugging Face Inference). Configure it in models/config.yaml.
* MockBackend: deterministic simulator for smoke-testing the harness. Its numbers are NOT results and
  must never be reported. It is only reachable with `--model mock`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from registry.registry import RenderedPrompt


@dataclass
class LLMResponse:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float
    raw: dict[str, Any] = field(default_factory=dict)


def rough_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


class Backend:
    name = "base"

    def generate(self, rp: RenderedPrompt, *, seed: int, meta: dict[str, Any], messages: list[dict[str, str]] | None = None,
                 use_response_format: bool = True) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatBackend(Backend):
    name = "openai_compat"

    def __init__(self, cfg: dict[str, Any], defaults: dict[str, Any]):
        self.cfg = cfg
        self.url = cfg["base_url"].rstrip("/") + "/chat/completions"
        key_env = cfg.get("api_key_env") or ""
        self.api_key = os.environ.get(key_env, "") if key_env else ""
        if key_env and not self.api_key:
            raise SystemExit(f"Environment variable {key_env} is not set (needed for {cfg['model_name']}).")
        self.timeout = defaults.get("timeout_s", 180)
        self.http_retries = defaults.get("http_retries", 3)
        self.min_interval = float(cfg.get("min_interval_s", 0))  # spacing between calls, for rate-limited providers
        self._last_call = 0.0
        self.session = requests.Session()

    def generate(self, rp, *, seed, meta, messages=None, use_response_format=True):
        params = rp.params
        payload: dict[str, Any] = {
            "model": self.cfg["model_name"],
            "messages": messages or rp.messages,
            "temperature": params.get("temperature", 0.0),
            "max_tokens": params.get("max_tokens", 1024),
            "seed": seed,
        }
        if use_response_format and rp.response_format:
            payload["response_format"] = rp.response_format
        if rp.variant.get("reasoning_effort"):
            if self.cfg.get("provider") == "openrouter":  # OpenRouter takes a nested "reasoning" object
                payload["reasoning"] = {"effort": rp.variant["reasoning_effort"]}
            else:
                payload["reasoning_effort"] = rp.variant["reasoning_effort"]
        payload.update(rp.variant.get("extra_body", {}))
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err = None
        for attempt in range(self.http_retries):
            gap = self.min_interval - (time.monotonic() - self._last_call)
            if gap > 0:
                time.sleep(gap)
            t0 = time.perf_counter()
            try:
                resp = self.session.post(self.url, headers=headers, data=json.dumps(payload), timeout=self.timeout)
                dt = time.perf_counter() - t0
                self._last_call = time.monotonic()
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    try:
                        delay = float(resp.headers.get("retry-after", 2 ** attempt))
                    except ValueError:
                        delay = 2 ** attempt
                    time.sleep(min(max(delay, 1.0), 60.0))
                    continue
                resp.raise_for_status()
                body = resp.json()
                msg = body["choices"][0]["message"]
                text = msg.get("content") or ""
                usage = body.get("usage") or {}
                return LLMResponse(text=text, input_tokens=usage.get("prompt_tokens"),
                                   output_tokens=usage.get("completion_tokens"), latency_s=dt,
                                   raw={"finish_reason": body["choices"][0].get("finish_reason")})
            except (requests.RequestException, KeyError, ValueError) as e:
                last_err = str(e)
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Model call failed after {self.http_retries} attempts: {last_err}")


class MockBackend(Backend):
    """Simulates a model by perturbing the gold answer. For harness smoke tests only."""
    name = "mock"

    def __init__(self, cfg: dict[str, Any], defaults: dict[str, Any]):
        self.cfg = cfg

    def generate(self, rp, *, seed, meta, messages=None, use_response_format=True):
        gold = meta.get("gold")
        if gold is None:
            raise SystemExit("The mock backend simulates outputs from gold labels, so it only works with "
                             "eval/evaluate.py or pipeline.py --case. Use a real model for new listings.")
        key =f"{seed}|{meta.get('case_id')}|{rp.prompt_id}|{rp.version}|{meta.get('repair', False)}"
        rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2**32))
        text = json.dumps(gold, ensure_ascii=False)
        if not meta.get("repair"):
            roll = rng.random()
            if roll < 0.12:
                text = "```json\n" + text + "\n```"
            elif roll < 0.20:
                text = "<think>Let me work through the rules first.</think>\n" + text
            elif roll < 0.27:
                bad = json.loads(text)
                bad["unexpected_key"] = "hallucinated"
                text = json.dumps(bad)
            elif roll < 0.32:
                text = text[: len(text) // 2]
            elif roll < 0.40 and rp.prompt_id == "category_classifier":
                bad = json.loads(text)
                bad["l2"] = "Wrong Category"
                text = json.dumps(bad)
            elif roll < 0.46 and rp.prompt_id == "attribute_extractor":
                bad = json.loads(text)
                bad["brand"] = None
                text = json.dumps(bad)
        in_tok = sum(rough_tokens(m["content"]) for m in (messages or rp.messages))
        out_tok = rough_tokens(text)
        return LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok,
                           latency_s=round(0.4 + rng.random() * 2.5, 3), raw={"mock": True})


def make_backend(cfg: dict[str, Any], defaults: dict[str, Any]) -> Backend:
    kind = cfg.get("backend", "openai_compat")
    if kind == "mock":
        return MockBackend(cfg, defaults)
    if kind == "openai_compat":
        return OpenAICompatBackend(cfg, defaults)
    raise SystemExit(f"Unknown backend type {kind!r}")
