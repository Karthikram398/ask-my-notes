"""Watch the loop refuse, answer and catch a wrong number. No model needed.

Search, the gate and the checker are the real code. The model's replies are written by
hand below, so you can see what happens when a model gets a number wrong.

Run:  python3 demo.py
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from local_rag import Settings, ask
from local_rag.cli import render
from local_rag.model import Completion

NOTES = str(Path(__file__).parent / "notes")

GOOD = {
    "answer": "Six of the 9 people stopped at the photo step because their bike wasn't with them [E1].",
    "citations": [{
        "evidence": "E1",
        "quoted_span": "Six of them stopped at the photo step because the bike was not with them",
    }],
}
QUOTE = "18 of 240 visitors bought it"
WRONG = {
    "answer": "28 of 240 visitors bought the yearly plan [E1].",
    "citations": [{"evidence": "E1", "quoted_span": QUOTE}],
}
FIXED = {**WRONG, "answer": "18 of 240 visitors bought the yearly plan [E1]."}

SWAPPED = {**WRONG, "answer": "11 of 240 visitors bought the yearly plan [E1]."}

CASES = [
    ("The notes don't cover it", "What is the capital of Burkina Faso?", []),
    ("The notes cover it", "Why did people stop at the photo step?", [GOOD]),
    ("The model gets a number wrong", "How many visitors bought the yearly plan?", [WRONG, FIXED]),
    ("The model mixes up two groups", "How many visitors bought the yearly plan?", [SWAPPED, FIXED]),
]


def run(question: str, replies: list[dict]):
    scripted = [(reply, Completion("", 0.0, 0, 0, "stop")) for reply in replies]
    with patch("local_rag.loop.model.complete_json", side_effect=scripted):
        return ask(question, Settings(notes=NOTES))


if __name__ == "__main__":
    for title, question, replies in CASES:
        print(f"\n{title}\nQ: {question}\n")
        print(render(run(question, replies)))
