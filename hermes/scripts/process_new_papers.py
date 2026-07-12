"""Sync new/updated papers from Zotero into the vector store.

Usage:
    python scripts/process_new_papers.py [--rebuild]

--rebuild re-ingests the entire library (e.g. after changing the chunking or
embedding configuration).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("hermes.sync")

SYNC_KEY = "zotero_library_version"


def process_item(item: dict, zot: ZoteroConnector, store: VectorStore, chunker: Chunker, db) -> bool:
    key = item["key"]
    data = item.get("data", {})
    title = data.get("title") or "(untitled)"
    version = int(data.get("version", 0))

    existing = db.get(ProcessedPaper, key)
    if existing and existing.version >= version:
        logger.info("Skipping %s (unchanged): %s", key, title)
        return True

    attachment_key = zot.find_pdf_attachment_key(key)
    if not attachment_key:
        logger.warning("No stored PDF for %s: %s", key, title)
        return True  # nothing to do — not a failure

    pdf_path = os.path.join(settings.pdf_storage_dir, f"{key}.pdf")
    zot.download_pdf(attachment_key, pdf_path)

    sections = pdf_engine.extract_sections(pdf_path)
    chunks = chunker.chunk_sections(sections)
    if not chunks:
        logger.warning("No text extracted from %s: %s", pdf_path, title)
        return True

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="re-ingest the entire library"
    )
    args = parser.parse_args()

    init_db()
    zot = ZoteroConnector()
    store = VectorStore()
    chunker = Chunker(settings.chunk_size_words, settings.chunk_overlap_words)

    with session_scope() as db:
        last_version = 0 if args.rebuild else int(get_sync_value(db, SYNC_KEY, "0"))
        if args.rebuild:
            db.query(ProcessedPaper).delete()
            db.commit()

        current_version = zot.library_version()
        if current_version == last_version:
            logger.info("Library is up to date (version %d).", current_version)
            return 0

        items = zot.get_items_since(last_version)
        logger.info(
            "Found %d item(s) modified since library version %d.",
            len(items),
            last_version,
        )

        failures = 0
        for item in items:
            try:
                process_item(item, zot, store, chunker, db)
            except Exception:
                failures += 1
                logger.exception("Failed to process %s", item.get("key"))

        if failures:
            # Don't advance the cursor: already-processed items are skipped by
            # their item version next run, so only the failures get retried.
            logger.warning(
                "%d item(s) failed; sync cursor not advanced — rerun to retry.",
                failures,
            )
            return 1

        set_sync_value(db, SYNC_KEY, str(current_version))
        logger.info("Sync complete at library version %d.", current_version)
        return 0


if __name__ == "__main__":
    sys.exit(main())
