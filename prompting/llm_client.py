
import os
import time

from dotenv import load_dotenv
from groq import Groq


load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"


def generate_response(prompt: str) -> dict:
    """
    Generate an answer using the Groq API.
    Returns the answer, token usage and latency.
    """

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Check your .env file."
        )

    client = Groq(api_key=api_key)

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=1024
    )

    latency = time.perf_counter() - start_time

    answer_text = response.choices[0].message.content or ""

    return {
        "answer": answer_text,
        "tokens_in": response.usage.prompt_tokens,
        "tokens_out": response.usage.completion_tokens,
        "latency_s": round(latency, 3),
        "model": MODEL_NAME
    }
