"""Ask a question against the ingested paper library.

Usage:
    python scripts/ask_question.py "What did the 2023 trials find about X?"
    python scripts/ask_question.py            # prompts interactively
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.qa import answer_question


def main() -> int:
    """CLI entry point."""
    question = " ".join(sys.argv[1:]).strip() or input(
        "Ask a question about your papers: "
    ).strip()
    if not question:
        print("No question given.")
        return 1

    result = answer_question(question)
    if result is None:
        print("No relevant documents found. Run scripts/process_new_papers.py first?")
        return 1

    print("\n--- Answer ---\n")
    print(result.answer)
    print("\n--- Sources ---")
    for s in result.sources:
        print(f"[{s.index}] {s.title} — {s.heading}, p.{s.page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
