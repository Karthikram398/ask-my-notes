"""Prompts for the local model.

A 27B model followed a short contract better than a long one, slipped when copying long
identifiers, and padded answers unless told not to. So evidence carries short labels
([E1]...), the reply is one small JSON object, and the instructions forbid filler.
"""
from __future__ import annotations

ANSWER_SYSTEM = """\
You are a research assistant answering from a private folder of notes.

Rules, in priority order:
1. Use ONLY the numbered evidence given. Never add facts from your own knowledge.
2. Every claim must be supported by an evidence item you cite.
3. Quote verbatim. A `quoted_span` must be copied character-for-character from that \
evidence item, at least 8 characters, and must be the words that support your claim.
4. Never state a number that does not appear in the evidence you cite. For a count
   like "18 of 240", include the entire pair together in one verbatim quote.
5. If the evidence does not answer the question, set "answered": false and say what is \
missing. Refusing is correct behaviour, not failure.
6. No preamble, no restating the question, no "based on the evidence" filler.
7. Be compact. Answer in at most 180 words.
8. Keep each `quoted_span` SHORT: 8 to 20 words, the shortest run of words that proves
   the claim. Long spans are slower and far likelier to mis-copy.

Reply with ONE JSON object and nothing else:
{"answered": true|false,
 "answer": "your answer in markdown; cite inline as [E1], [E2]",
 "citations": [{"evidence": "E1", "quoted_span": "verbatim words from E1"}],
 "confidence": 0.0-1.0}
"""

def render_evidence(hits) -> str:
    """Number the evidence and label its provenance."""
    blocks = []
    for index, hit in enumerate(hits, start=1):
        header = f"[E{index}] source={hit.source}\ntitle: {hit.title}"
        blocks.append(f"{header}\n{hit.snippet.strip()}")
    return "\n\n".join(blocks)


def answer_user_prompt(question: str, hits, retry_reason: str = "") -> str:
    parts = [f"EVIDENCE\n{render_evidence(hits)}", f"QUESTION\n{question}"]
    if retry_reason:
        parts.append(
            "YOUR PREVIOUS ANSWER WAS REJECTED\n"
            f"{retry_reason}\n"
            "Fix exactly that. Copy quoted spans character-for-character from the "
            "evidence above, and drop any number you cannot quote."
        )
    return "\n\n".join(parts)
