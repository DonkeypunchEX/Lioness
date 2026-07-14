"""Question answering over the ingested library, shared by CLI and API."""

from dataclasses import dataclass

from app.database import ProcessedPaper, init_db, session_scope
from app.providers.base import AIProvider
from app.providers.factory import get_ai_provider
from app.services.vector_store import VectorStore


@dataclass
class Source:
    """A cited source shown alongside an answer."""
    index: int
    paper_id: str
    title: str
    heading: str
    page: int


@dataclass
class Answer:
    """A generated answer with its cited sources."""
    question: str
    answer: str
    sources: list[Source]


def answer_question(
    question: str,
    store: VectorStore | None = None,
    provider: AIProvider | None = None,
    top_k: int | None = None,
) -> Answer | None:
    """Answer a question with cited excerpts. Returns None if nothing matches."""
    init_db()
    store = store or VectorStore()
    provider = provider or get_ai_provider()

    results = store.query(question, top_k=top_k)
    if not results:
        return None

    contexts = [
        f"[{i}] ({r['heading']}, p.{r['page']}) {r['text']}"
        for i, r in enumerate(results, start=1)
    ]
    answer_text = provider.ask(question, contexts)

    with session_scope() as db:
        sources = []
        for i, r in enumerate(results, start=1):
            row = db.get(ProcessedPaper, r["paper_id"])
            sources.append(
                Source(
                    index=i,
                    paper_id=r["paper_id"],
                    title=(row.title if row and row.title else r["paper_id"]),
                    heading=r["heading"],
                    page=r["page"],
                )
            )

    return Answer(question=question, answer=answer_text, sources=sources)
