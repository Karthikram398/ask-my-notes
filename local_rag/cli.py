"""Command line: python -m local_rag "your question" --notes path/to/notes"""
from __future__ import annotations

import argparse
import json
import sys

from .config import PROFILES, Settings
from .loop import Answer, ask


def render(answer: Answer) -> str:
    lines = [answer.text if answer.answered else f"No answer: {answer.reason}."]
    for citation in answer.citations:
        lines.append(f'  from {citation["chunk"]}: "{citation["quote"]}"')
    lines.append("")
    for step in answer.steps:
        calls = "1 model call" if step.model_calls else "free"
        lines.append(f"  {step.name:<8} {calls:<13} {step.detail}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="local_rag")
    parser.add_argument("question")
    parser.add_argument("--notes", default="notes", help="folder of .md or .txt files")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="quick")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        answer = ask(args.question, Settings(notes=args.notes, profile=args.profile))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(answer.as_dict(), indent=2) if args.json else render(answer))
    return 0 if answer.answered else 2


if __name__ == "__main__":
    sys.exit(main())
