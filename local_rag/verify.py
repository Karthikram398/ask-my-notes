"""Check an answer against its evidence. Plain Python, no model call.

1. Every quote must appear word for word in a chunk the model was shown. If one quote
   fails, the whole answer fails. Removing a bad citation would leave its claim behind.
2. Every number written as digits must appear as a whole number in a cited chunk, so "12"
   can't be proved by "112" or "0.12".
3. A count like "18 of 240" needs both values together in one quoted span.

The first two checks grew out of studying the RAG examples in github.com/Shubhamsaboo/awesome-llm-apps.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

MIN_QUOTE_CHARS = 8
"""A span shorter than this is too generic to prove grounding."""

_WS = re.compile(r"\s+")

# Markdown emphasis and heading markers are formatting, not content. A model asked to
# quote "**Production traces and bug reports** are worth more" reliably writes it
# without the asterisks, which is the correct reading of the sentence; failing the
# citation for that would reject a true quote. It was the only cause of failed quotes in
# my first live run (1 of 5).
_MARKUP = re.compile(r"(\*\*|__|\*|_|`|~~|^#{1,6}\s*)", re.MULTILINE)

# Numbers written as digits: integers, decimals, thousands separators, currency, and
# anything glued to letters, such as 28k, $28M, 2.5x or 28th. Numbers written as words
# ("twenty-eight") are not checked.
_NUMBER = re.compile(r"(?<![\w.])[$£€]?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)([A-Za-z]*)")

_SCALE = {"k": ("thousand", 10**3), "m": ("million", 10**6), "b": ("billion", 10**9)}
_SCALE["bn"] = _SCALE["b"]


def normalize(text: str) -> str:
    """Collapse whitespace and unicode so quoting survives reformatting."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("—", "-").replace("–", "-")
    text = _MARKUP.sub("", text)
    return _WS.sub(" ", text).strip().casefold()


def numbers_in(text: str) -> list[str]:
    """Numeric tokens asserted in a piece of text, with any letters glued to them."""
    out = []
    for match in _NUMBER.finditer(text or ""):
        token = match.group(1) + match.group(2)
        if token not in out:
            out.append(token)
    return out


def _forms(token: str) -> set[str]:
    """Ways the same number may be written in a note: 1,200 and 1200, 28k and 28,000."""
    number, suffix = re.fullmatch(r"([\d.,]*\d)([A-Za-z]*)", token).groups()
    plain = number.replace(",", "")
    if suffix:
        forms = {number + suffix, f"{number} {suffix}"}
        if suffix.lower() in _SCALE:
            word, size = _SCALE[suffix.lower()]
            value = round(float(plain) * size)
            forms |= {f"{number} {word}", str(value), f"{value:,}"}
        return forms
    forms = {number, plain}
    if "." not in plain:
        forms.add(f"{int(plain):,}")
    return forms


def number_present(token: str, haystack: str) -> bool:
    """Is `token` in `haystack` as a whole number?

    Guards the edges so "12" does not match inside "112", "0.12" or "12th".
    """
    return any(
        re.search(rf"(?<![A-Za-z0-9.,]){re.escape(form)}(?![A-Za-z0-9]|[.,]\d)", haystack, re.I)
        for form in _forms(token)
    )


# Keep numerator and denominator together. Exclude decimals and longer slash dates.
_INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_PAIR = re.compile(
    rf"(?<![\w.,/])({_INTEGER})(?:\s+(?:out\s+)?of\s+|\s*/\s*)({_INTEGER})(?![\w/]|[.,]\d)"
)


def _pairs(normalized: str) -> set[tuple[str, str]]:
    """Return explicit whole-number pairs, preserving order and ignoring grouping commas."""
    return {(a.replace(",", ""), b.replace(",", "")) for a, b in _PAIR.findall(normalized)}


@dataclass
class Citation:
    chunk_id: str
    quoted_span: str


@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    code: str = ""
    valid_citations: list[Citation] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "code": self.code,
            "citations": [c.chunk_id for c in self.valid_citations],
            "unsupported_numbers": self.unsupported_numbers,
        }


def verify(
    answer_text: str,
    citations: list[Citation],
    evidence: dict[str, str],
    *,
    check_numbers: bool = True,
) -> Verdict:
    """Verify an answer against the evidence it was given.

    `evidence` maps chunk_id -> the chunk text that was actually shown to the model.
    Citing a chunk that was never retrieved is a failure, not a lookup.
    """
    if not answer_text or not answer_text.strip():
        return Verdict(False, "empty answer", "P01")
    if not citations:
        return Verdict(False, "answer carries no citations", "P07")

    normalized = {cid: normalize(text) for cid, text in evidence.items()}

    for citation in citations:
        if citation.chunk_id not in normalized:
            return Verdict(
                False,
                f"citation {citation.chunk_id} was not in the retrieved evidence",
                "P07",
            )
        span = normalize(citation.quoted_span)
        if len(span) < MIN_QUOTE_CHARS:
            return Verdict(
                False,
                f"quoted span for {citation.chunk_id} is too short to prove grounding",
                "P01",
            )
        if span not in normalized[citation.chunk_id]:
            return Verdict(
                False,
                f"quoted span for {citation.chunk_id} is not verbatim in that chunk",
                "P01",
            )

    unsupported = []
    if check_numbers:
        cited = " ".join(evidence[c.chunk_id] for c in citations if c.chunk_id in evidence)
        for token in numbers_in(answer_text):
            if not number_present(token, cited):
                unsupported.append(token)
        if unsupported:
            return Verdict(
                False,
                "numbers asserted but absent from the cited evidence: "
                + ", ".join(unsupported),
                "P01",
                unsupported_numbers=unsupported,
            )

        required = _pairs(normalize(answer_text))
        if required:
            for citation in citations:
                # A verbatim substring can still clip a leading or trailing digit.
                # Check the boundaries in the original paragraph as well as the quote.
                quoted = _pairs(normalize(citation.quoted_span))
                required -= quoted & _pairs(normalized[citation.chunk_id])
            if required:
                missing = ", ".join(f"{a} of {b}" for a, b in sorted(required))
                return Verdict(False, f"quote each count and total together: {missing}", "P01")

    return Verdict(True, "grounded", "", valid_citations=list(citations))
