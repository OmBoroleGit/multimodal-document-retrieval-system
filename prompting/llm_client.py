import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"
REQUEST_TIMEOUT = 30.0


def generate_response(prompt: str) -> dict:
    """Generate a grounded answer using Groq with request timeout."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found.")

    client = Groq(
        api_key=api_key,
        timeout=REQUEST_TIMEOUT
    )

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        reasoning_effort="low",
        include_reasoning=False,
        max_completion_tokens=2048,
        seed=42
    )

    latency = time.perf_counter() - start_time
    message = response.choices[0].message

    return {
        "answer": (message.content or "").strip(),
        "tokens_in": response.usage.prompt_tokens,
        "tokens_out": response.usage.completion_tokens,
        "latency_s": round(latency, 3),
        "model": MODEL_NAME,
        "finish_reason": response.choices[0].finish_reason
    }
