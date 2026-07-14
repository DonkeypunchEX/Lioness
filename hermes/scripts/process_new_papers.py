"""Sync new/updated papers from Zotero into the vector store.

Usage:
    python scripts/process_new_papers.py [--rebuild]

--rebuild re-ingests the entire library (e.g. after changing the chunking or
embedding configuration).
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.pipeline import sync_library

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="re-ingest the entire library"
    )
    args = parser.parse_args()

    report = sync_library(rebuild=args.rebuild)
    if report.up_to_date:
        return 0
    print(
        f"\nSync report: {report.processed} processed, {report.skipped} skipped, "
        f"{report.failed} failed (library version {report.library_version})"
    )
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
