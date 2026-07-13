"""Hermes HTTP API.

Run with:
    uvicorn app.api:app --reload
"""

import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.database import ProcessedPaper, init_db, session_scope
from app.providers.factory import get_ai_provider
from app.services.pipeline import sync_library
from app.services.qa import answer_question
from app.services.vector_store import VectorStore


@asynccontextmanager
async def _lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Hermes",
    description="Ask questions about your R Discovery / Zotero paper library.",
    version="0.1.0",
    lifespan=_lifespan,
)


# The embedding model and provider are expensive to construct — build once.
@lru_cache(maxsize=1)
def _store() -> VectorStore:
    return VectorStore()


@lru_cache(maxsize=1)
def _provider():
    return get_ai_provider()


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceOut(BaseModel):
    index: int
    paper_id: str
    title: str
    heading: str
    page: int


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]


class SyncStatus(BaseModel):
    running: bool
    last_report: dict | None = None


_sync_lock = threading.Lock()
_sync_state: dict = {"running": False, "last_report": None}


def _run_sync(rebuild: bool) -> None:
    try:
        report = sync_library(store=_store(), rebuild=rebuild)
        _sync_state["last_report"] = asdict(report)
    except Exception as exc:  # surfaced via /sync/status
        _sync_state["last_report"] = {"error": str(exc)}
    finally:
        _sync_state["running"] = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    result = answer_question(
        request.question, store=_store(), provider=_provider(), top_k=request.top_k
    )
    if result is None:
        raise HTTPException(
            status_code=404,
            detail="No relevant documents found. Run a sync first (POST /sync).",
        )
    return AskResponse(
        question=result.question,
        answer=result.answer,
        sources=[SourceOut(**asdict(s)) for s in result.sources],
    )


@app.post("/sync", status_code=202)
def start_sync(rebuild: bool = False) -> dict:
    with _sync_lock:
        if _sync_state["running"]:
            raise HTTPException(status_code=409, detail="A sync is already running.")
        _sync_state["running"] = True
    threading.Thread(target=_run_sync, args=(rebuild,), daemon=True).start()
    return {"status": "started", "rebuild": rebuild}


@app.get("/sync/status", response_model=SyncStatus)
def sync_status() -> SyncStatus:
    return SyncStatus(**_sync_state)


@app.get("/papers")
def list_papers() -> list[dict]:
    with session_scope() as db:
        rows = db.query(ProcessedPaper).order_by(ProcessedPaper.processed_at.desc()).all()
        return [
            {
                "id": row.id,
                "title": row.title,
                "version": row.version,
                "processed_at": row.processed_at.isoformat()
                if row.processed_at
                else None,
            }
            for row in rows
        ]
