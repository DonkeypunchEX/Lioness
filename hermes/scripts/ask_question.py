"""Ask a question against the ingested paper library.

Usage:
    python scripts/ask_question.py "What did the 2023 trials find about X?"
    python scripts/ask_question.py            # prompts interactively
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database import ProcessedPaper, init_db, session_scope
from app.providers.factory import get_ai_provider
from app.services.vector_store import VectorStore


def main() -> int:
    question = " ".join(sys.argv[1:]).strip() or input(
        "Ask a question about your papers: "
    ).strip()
    if not question:
        print("No question given.")
        return 1

    init_db()
    store = VectorStore()
    provider = get_ai_provider()

    results = store.query(question)
    if not results:
        print("No relevant documents found. Run scripts/process_new_papers.py first?")
        return 1

    contexts = [
        f"[{i}] ({r['heading']}, p.{r['page']}) {r['text']}"
        for i, r in enumerate(results, start=1)
    ]
    answer = provider.ask(question, contexts)

    with session_scope() as db:
        titles = {
            r["paper_id"]: (db.get(ProcessedPaper, r["paper_id"]) or ProcessedPaper()).title
            or r["paper_id"]
            for r in results
        }

    print("\n--- Answer ---\n")
    print(answer)
    print("\n--- Sources ---")
    for i, r in enumerate(results, start=1):
        print(f"[{i}] {titles[r['paper_id']]} — {r['heading']}, p.{r['page']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
