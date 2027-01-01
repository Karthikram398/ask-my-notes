"""Compare retrieval only. No answer model, private index, or network."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from local_rag.store import load, search

HERE = Path(__file__).resolve().parent
NOTES = HERE.parent / "notes"
SCORES = HERE / "scores.json"


def inputs():
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    documents = {h.chunk_id: h.title + " " + h.snippet for h in load(NOTES)}
    if any(not set(ids) <= documents.keys() or (group == "missing") != (not ids)
           for group, _, ids in questions):
        raise ValueError("Check evidence IDs and missing labels.")
    return questions, documents


def fingerprint(questions, documents):
    data = [[q for _, q, _ in questions], list(documents.items())]
    return sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def cached(questions, documents):
    data = json.loads(SCORES.read_text(encoding="utf-8"))
    scores = data["similarities"]
    if (data["digest"] != fingerprint(questions, documents)
            or len(scores) != len(questions)
            or any(len(row) != len(documents) or any(not math.isfinite(x) for x in row)
                   for row in scores)):
        raise ValueError("Cached scores do not match the benchmark inputs.")
    return scores


def fuse(*rankings):
    """Equal-weight reciprocal rank fusion. Break ties by evidence ID."""
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (60 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def evaluate(questions, documents, scores):
    rows = []
    for (kind, question, ids), values in zip(questions, scores, strict=True):
        lexical = [h.chunk_id for h in search(question, NOTES, k=len(documents))]
        similarities = dict(zip(documents, values, strict=True))
        dense = sorted(documents, key=lambda key: (-similarities[key], key))
        rankings = {"BM25": lexical, "MiniLM": dense, "Hybrid": fuse(lexical, dense)}
        rows.append((kind, question, set(ids), rankings))
    return rows


def metrics(rows, method, k=2):
    counts = Counter()
    for kind, _, required, rankings in rows:
        found = set(rankings[method][:k])
        if not required:
            counts["unsupported"] += 1
            counts["any_candidate"] += bool(found)
            continue
        counts["answerable"] += 1
        counts["complete"] += required <= found
        counts[kind + "_hits"] += required <= found
        counts[kind + "_total"] += 1
        counts["relevant"] += len(found & required)
        counts["returned"] += len(found)
        counts["required"] += len(required)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Print every top-two selection")
    args = parser.parse_args()
    questions, documents = inputs()
    rows = evaluate(questions, documents, cached(questions, documents))
    print("Retriever | literal | paraphrase | multiple | all complete | relevant/returned | candidates on missing")
    for method in ("BM25", "MiniLM", "Hybrid"):
        c = metrics(rows, method)
        cells = [f"{c[g+'_hits']}/{c[g+'_total']}" for g in ("literal", "paraphrase", "multiple")]
        print(" | ".join([method, *cells, f"{c['complete']}/{c['answerable']}",
                          f"{c['relevant']}/{c['returned']}", f"{c['any_candidate']}/{c['unsupported']}"]))
    if args.details:
        for _, question, ids, rankings in rows:
            print(question, "Expected:", sorted(ids))
            for method, ranking in rankings.items():
                print(" ", method, ranking[:2])


if __name__ == "__main__":
    main()
