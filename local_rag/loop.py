"""The loop: search -> gate -> write -> check -> (one retry).

Searching, the gate and the check are plain Python. Only writing costs a model call, and
on my Mac that one call was about 95% of the wait. So the free steps go first and last.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from . import model, prompts, store, verify
from .config import PROFILES, Settings


@dataclass
class Step:
    name: str
    seconds: float
    model_calls: int = 0
    detail: str = ""


@dataclass
class Answer:
    answered: bool
    text: str = ""
    reason: str = ""
    citations: list[dict] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)

    @property
    def model_calls(self) -> int:
        return sum(step.model_calls for step in self.steps)

    @property
    def seconds(self) -> float:
        return round(sum(step.seconds for step in self.steps), 2)

    def as_dict(self) -> dict:
        return {**asdict(self), "model_calls": self.model_calls, "seconds": self.seconds}


def ask(question: str, settings: Settings | None = None) -> Answer:
    settings = settings or Settings()
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")

    steps: list[Step] = []

    def record(name: str, started: float, detail: str, model_calls: int = 0) -> None:
        steps.append(Step(name, round(time.monotonic() - started, 2), model_calls, detail))

    # 1. Search the notes.
    started = time.monotonic()
    hits = store.search(question, settings.notes, k=settings.context_k)
    record("search", started, f"{len(hits)} chunks")

    # 2. Gate. If the notes don't cover it, stop before the model gets a chance to guess.
    started = time.monotonic()
    best = max((hit.score for hit in hits), default=0.0)
    if best < settings.refuse_below:
        record("gate", started, f"best match {best:.2f}, needs {settings.refuse_below}")
        return Answer(False, reason="the notes don't cover this question", steps=steps)
    record("gate", started, f"best match {best:.2f}, good enough")

    handles = {f"E{number}": hit for number, hit in enumerate(hits, start=1)}
    evidence = {hit.chunk_id: hit.snippet for hit in hits}
    complaint = ""

    for attempt in range(settings.retries + 1):
        # 3. Write. This is the only step that calls the model.
        started = time.monotonic()
        name = "write" if attempt == 0 else "rewrite"
        try:
            payload, completion = model.complete_json(
                prompts.ANSWER_SYSTEM,
                prompts.answer_user_prompt(question, hits, complaint),
                **PROFILES[settings.profile],
            )
        except model.ModelError as exc:
            record(name, started, str(exc), 1)
            return Answer(False, reason=f"the local model failed: {exc}", steps=steps)
        count = completion.completion_tokens
        record(name, started, f"{count} tokens" if count else "", 1)

        if payload.get("answered") is False:
            return Answer(
                False,
                reason=str(payload.get("answer") or "the model found too little evidence"),
                steps=steps,
            )

        # 4. Check. Every quote must be in the notes and every number in a cited chunk.
        started = time.monotonic()
        text = str(payload.get("answer") or "")
        citations, unknown = _citations(payload, handles)
        backed = {item.chunk_id for item in citations}
        bare = [
            label
            for label in dict.fromkeys(re.findall(r"\bE\d+\b", text))
            if label not in handles or handles[label].chunk_id not in backed
        ]
        if unknown:
            verdict = verify.Verdict(False, f"cited evidence it never saw: {', '.join(unknown)}")
        elif bare:
            verdict = verify.Verdict(False, f"these markers have no quote: {', '.join(bare)}")
        else:
            verdict = verify.verify(text, citations, evidence)
        record("check", started, verdict.reason)

        if verdict.ok:
            return Answer(
                True,
                text=text,
                citations=[
                    {"chunk": item.chunk_id, "quote": item.quoted_span} for item in citations
                ],
                steps=steps,
            )
        complaint = verdict.reason  # 5. The retry is told exactly what failed.

    return Answer(False, reason=f"no answer passed the check: {complaint}", steps=steps)


def _citations(payload: dict, handles: dict[str, store.Hit]):
    """Turn the model's short [E1] labels back into real chunk ids."""
    citations, unknown = [], []
    for raw in payload.get("citations") or []:
        if not isinstance(raw, dict):
            continue
        label = str(raw.get("evidence", "")).strip().upper()
        if label not in handles:
            unknown.append(label or "?")
            continue
        quote = str(raw.get("quoted_span") or "")
        citations.append(verify.Citation(handles[label].chunk_id, quote))
    return citations, unknown
