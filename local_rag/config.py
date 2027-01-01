"""Settings. There are no secrets here: a local model needs no API key."""
from __future__ import annotations

import os
from dataclasses import dataclass

# Any server with an OpenAI-compatible API works. llama.cpp is what I used.
MODEL_URL = os.environ.get("LOCAL_RAG_URL", "http://127.0.0.1:8001/v1")
MODEL_NAME = os.environ.get("LOCAL_RAG_MODEL", "local")

# How much the model thinks before it writes. I timed one short prompt on Qwen3.8-27B:
#
#   nothing sent .............................. 32.9s
#   thinking_budget_tokens=0 .................. 53.3s   <- slower than sending nothing
#   reasoning_effort=none ...................... 3.3s
#   chat_template_kwargs.enable_thinking=False . 1.8s
#
# All four gave the same answer, so thinking is off unless you ask for it.
PROFILES = {
    "quick": {
        "temperature": 0.3,
        "max_tokens": 900,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "think": {
        "temperature": 0.6,
        "max_tokens": 2048,
        "reasoning_effort": "low",
        "thinking_budget_tokens": 1024,
    },
}


@dataclass
class Settings:
    notes: str = "notes"

    # Refuse when the best chunk covers less than this share of the question's words.
    # 0.5 suits the sample notes. Try your own questions before you trust it.
    # (My private version reads a reranker score instead, with a floor of -2.0.)
    refuse_below: float = 0.5

    context_k: int = 6     # chunks the model sees
    retries: int = 1       # second chances after a failed check
    profile: str = "quick"
