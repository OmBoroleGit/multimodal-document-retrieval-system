"""Find which DeepSeek model IDs currently answer on NVIDIA's free API (one tiny request each).

  python tools/probe_nvidia.py
"""
import os
import httpx

CANDIDATES = [
    "deepseek-ai/deepseek-v4-pro", "deepseek-ai/deepseek-v4-flash", "deepseek-ai/deepseek-v4-flash-0731",
    "deepseek-ai/deepseek-v3.2", "deepseek-ai/deepseek-v3_2", "deepseek-ai/deepseek-v3.1-terminus",
    "deepseek-ai/deepseek-v3_1-terminus", "deepseek-ai/deepseek-v3.1", "deepseek-ai/deepseek-v3_1",
    "deepseek-ai/deepseek-r1", "deepseek-ai/deepseek-r1-distill-qwen-14b", "deepseek-ai/deepseek-r1-distill-llama-8b",
]
key = os.environ["NVIDIA_API_KEY"]
for m in CANDIDATES:
    try:
        r = httpx.post("https://integrate.api.nvidia.com/v1/chat/completions", timeout=60,
                       headers={"Authorization": f"Bearer {key}"},
                       json={"model": m, "messages": [{"role": "user", "content": "Reply with the word OK."}],
                             "max_tokens": 5, "temperature": 0})
        print(f"{r.status_code}  {m}" + ("   <-- works" if r.status_code == 200 else ""))
    except Exception as e:
        print(f"ERR  {m}  {type(e).__name__}")
