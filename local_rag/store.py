"""Search a folder of Markdown or text notes. Standard library only.

My private version uses embeddings, BM25 and a reranker over an index I can't share.
This is the small replacement, so you can point the same loop at your own notes.

Notes are split on blank lines. Chunks are ranked with BM25. The score the gate reads
is simpler: the share of the question's meaningful words that appear in the best chunk.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

WORD = re.compile(r"[a-z0-9]+")
STOP = set(
    "a an and are as at be but by can could did do does for from had has have how i if in "
    "is it its me my of on or our should that the their them there they this to up was we "
    "were what when where which who why will with would you your".split()
)


@dataclass
class Hit:
    chunk_id: str
    source: str
    title: str
    snippet: str
    score: float


def words(text: str) -> list[str]:
    found = []
    for word in WORD.findall((text or "").lower()):
        if word in STOP:
            continue
        # "interviews" should find "interview". Crude, but easy to predict.
        found.append(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return found


def load(folder: str | Path) -> list[Hit]:
    """Read every .md and .txt file into paragraph-sized chunks."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"no notes folder at {root}")
    chunks = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".md", ".txt") or not path.is_file():
            continue
        title = path.stem.replace("-", " ")
        blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8"))
        for number, block in enumerate(blocks, start=1):
            block = block.strip()
            if block.startswith("#") and "\n" not in block:
                title = block.lstrip("# ").strip()
                continue
            if block:
                name = str(path.relative_to(root))
                chunks.append(Hit(f"{name}#{number}", name, title, block, 0.0))
    return chunks


def search(question: str, folder: str | Path, *, k: int = 6) -> list[Hit]:
    """Best chunks first. `score` runs from 0 to 1."""
    chunks = load(folder)
    terms = set(words(question))
    if not chunks or not terms:
        return []
    bags = [Counter(words(f"{chunk.title} {chunk.snippet}")) for chunk in chunks]
    average = sum(sum(bag.values()) for bag in bags) / len(bags) or 1
    found_in = {term: sum(term in bag for bag in bags) for term in terms}

    ranked = []
    for chunk, bag in zip(chunks, bags):
        size, rank = sum(bag.values()), 0.0
        for term in terms:
            count = bag[term]
            if count:
                rarity = math.log(1 + (len(bags) - found_in[term] + 0.5) / (found_in[term] + 0.5))
                rank += rarity * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * size / average))
        if rank:
            chunk.score = round(sum(term in bag for term in terms) / len(terms), 2)
            ranked.append((rank, chunk))
    ranked.sort(key=lambda pair: -pair[0])
    return [chunk for _, chunk in ranked[:k]]
