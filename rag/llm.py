"""One small function that calls an open-weight model on Groq."""
import json
import os
import urllib.request

API_URL = "https://api.groq.com/openai/v1/chat/completions"


def ask_llm(model: str, system: str, user: str, max_tokens: int, timeout: float) -> str:
    body = {
        "model": model,
        "temperature": 0,
        "max_completion_tokens": max_tokens,   # includes the model's hidden reasoning
        "reasoning_effort": "low",
        "include_reasoning": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    request = urllib.request.Request(API_URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
        "Content-Type": "application/json",
        "User-Agent": "djbot/1.0",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    text = (reply["choices"][0]["message"].get("content") or "").strip()
    if not text:
        raise ValueError("empty reply")
    return text
