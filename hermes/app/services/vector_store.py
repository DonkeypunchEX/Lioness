import logging

import chromadb
from chromadb.utils import embedding_functions

from app.config import settings
from app.models import Chunk

logger = logging.getLogger("hermes.vector_store")

COLLECTION_NAME = "paper_chunks"


class VectorStore:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=settings.vector_db_path)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        self.collection = self._open_collection()

    def _open_collection(self):
        return self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        """Drop and recreate the collection (used by full rebuilds).

        Deleting the whole collection — rather than per-paper chunks — also
        removes embeddings for papers that no longer exist in Zotero.
        """
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except ValueError:
            pass  # collection didn't exist yet
        except Exception:
            logger.warning("Failed to delete collection during rebuild", exc_info=True)
            raise
        self.collection = self._open_collection()

    def replace_paper(self, paper_id: str, chunks: list[Chunk]) -> None:
        """Replace all chunks for a paper (safe for re-processing updates)."""
        self.delete_paper(paper_id)
        if not chunks:
            return
        self.collection.upsert(
            ids=[f"{paper_id}::{i}" for i in range(len(chunks))],
            documents=[c.text for c in chunks],
            metadatas=[
                {"paper_id": paper_id, "heading": c.heading, "page": c.page}
                for c in chunks
            ],
        )

    def delete_paper(self, paper_id: str) -> None:
        self.collection.delete(where={"paper_id": paper_id})

    def query(self, query_text: str, top_k: int | None = None) -> list[dict]:
        results = self.collection.query(
            query_texts=[query_text],
            n_results=settings.top_k if top_k is None else top_k,
        )
        if not results["documents"] or not results["documents"][0]:
            return []
        return [
            {
                "text": doc,
                "paper_id": meta["paper_id"],
                "heading": meta["heading"],
                "page": meta["page"],
                "distance": dist,
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]
