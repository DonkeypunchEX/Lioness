"""Core ingestion pipeline, shared by the CLI script and the API."""

import logging
import os
from dataclasses import dataclass, field

from app.config import settings
from app.database import (
    ProcessedPaper,
    get_sync_value,
    init_db,
    session_scope,
    set_sync_value,
)
from app.services import pdf_engine
from app.services.chunker import Chunker
from app.services.vector_store import VectorStore
from app.services.zotero import ZoteroConnector

logger = logging.getLogger("hermes.sync")

SYNC_KEY = "zotero_library_version"


@dataclass
class SyncReport:
    """Outcome counts for one sync run."""
    library_version: int = 0
    up_to_date: bool = False
    items_seen: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    failures: list[str] = field(default_factory=list)


def _process_item(
    item: dict,
    zot: ZoteroConnector,
    store: VectorStore,
    chunker: Chunker,
    db,
) -> bool:
    """Ingest one Zotero item. Returns True if chunks were (re)indexed."""
    key = item["key"]
    data = item.get("data", {})
    title = data.get("title") or "(untitled)"
    version = int(data.get("version", 0))

    existing = db.get(ProcessedPaper, key)
    if existing and existing.version >= version:
        logger.info("Skipping %s (unchanged): %s", key, title)
        return False

    attachment_key = zot.find_pdf_attachment_key(key)
    if not attachment_key:
        logger.warning("No stored PDF for %s: %s", key, title)
        return False

    pdf_path = os.path.join(settings.pdf_storage_dir, f"{key}.pdf")
    zot.download_pdf(attachment_key, pdf_path)

    sections = pdf_engine.extract_sections(pdf_path)
    chunks = chunker.chunk_sections(sections)
    if not chunks:
        logger.warning("No text extracted from %s: %s", pdf_path, title)
        return False

    store.replace_paper(key, chunks)

    if existing:
        existing.version = version
        existing.title = title
        existing.pdf_path = pdf_path
    else:
        db.add(ProcessedPaper(id=key, version=version, title=title, pdf_path=pdf_path))
    db.commit()

    logger.info("Processed %s (%d chunks): %s", key, len(chunks), title)
    return True


def sync_library(store: VectorStore | None = None, rebuild: bool = False) -> SyncReport:
    """Sync new/updated papers from Zotero into the vector store.

    If any items fail, the sync cursor is not advanced: already-processed
    items are skipped by their item version on the next run, so only the
    failures get retried.
    """
    init_db()
    zot = ZoteroConnector()
    store = store or VectorStore()
    chunker = Chunker(settings.chunk_size_words, settings.chunk_overlap_words)
    report = SyncReport()

    with session_scope() as db:
        last_version = 0 if rebuild else int(get_sync_value(db, SYNC_KEY, "0"))
        if rebuild:
            store.reset()  # drop orphaned embeddings, not just DB rows
            db.query(ProcessedPaper).delete()
            db.commit()

        report.library_version = zot.library_version()
        if report.library_version == last_version:
            report.up_to_date = True
            logger.info("Library is up to date (version %d).", report.library_version)
            return report

        items = zot.get_items_since(last_version)
        report.items_seen = len(items)
        logger.info(
            "Found %d item(s) modified since library version %d.",
            len(items),
            last_version,
        )

        for item in items:
            try:
                if _process_item(item, zot, store, chunker, db):
                    report.processed += 1
                else:
                    report.skipped += 1
            except Exception:
                db.rollback()  # a failed commit would poison the session
                report.failed += 1
                report.failures.append(item.get("key", "?"))
                logger.exception("Failed to process %s", item.get("key"))

        if report.failed:
            logger.warning(
                "%d item(s) failed; sync cursor not advanced — rerun to retry.",
                report.failed,
            )
        else:
            set_sync_value(db, SYNC_KEY, str(report.library_version))
            logger.info("Sync complete at library version %d.", report.library_version)

    return report
