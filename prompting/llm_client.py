import os
import re
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:          # python-dotenv is optional (Colab uses Secrets)
    pass

MODEL_NAME = "openai/gpt-oss-20b"
REQUEST_TIMEOUT = 30.0       # DoS guard: hard cap on one LLM call (seconds)
MAX_RATE_LIMIT_RETRIES = 6   # retries on HTTP 429 from Groq
MAX_RETRY_WAIT_S = 90.0      # a longer Retry-After means the quota is spent


class QuotaExhausted(RuntimeError):
    """Groq quota is used up (e.g. tokens-per-day). Re-run later; it is not a refusal."""


def _retry_after_seconds(exc) -> float:
    """Read the wait time from a Groq 429 error (header or message)."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    if value:
        try:
            return float(value)
        except ValueError:
            pass
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
    if match:
        return float(match.group(1) or 0) * 60 + float(match.group(2))
    return 5.0


def generate_response(prompt: str, model: str | None = None,
                      max_completion_tokens: int = 2048,
                      json_mode: bool = False) -> dict:
    """Generate an answer with Groq (temperature 0, fixed seed, request timeout).

    Rate-limit (429) retries happen here and their waiting time is returned
    separately as rate_limit_wait_s, so benchmarks can exclude quota waits from
    system latency. latency_s is the duration of the successful call only.
    """
    from groq import Groq, RateLimitError

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found.")

    model = model or MODEL_NAME
    client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT, max_retries=0)

    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_completion_tokens=max_completion_tokens,
        seed=42,
    )
    if model.startswith("openai/gpt-oss"):
        kwargs.update(reasoning_effort="low", include_reasoning=False)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    waited = 0.0
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        start_time = time.perf_counter()
        try:
            response = client.chat.completions.create(**kwargs)
            break
        except RateLimitError as exc:
            wait = _retry_after_seconds(exc) + 1.0
            if wait > MAX_RETRY_WAIT_S or attempt == MAX_RATE_LIMIT_RETRIES:
                raise QuotaExhausted(str(exc)) from exc
            time.sleep(wait)
            waited += wait

    latency = time.perf_counter() - start_time
    message = response.choices[0].message
    content = (message.content or "").strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()

    return {
        "answer": content,
        "tokens_in": response.usage.prompt_tokens,
        "tokens_out": response.usage.completion_tokens,
        "latency_s": round(latency, 3),
        "rate_limit_wait_s": round(waited, 1),
        "model": model,
        "finish_reason": response.choices[0].finish_reason,
    }
