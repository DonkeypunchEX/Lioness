"""Zotero API connector: incremental sync and PDF download."""

import os

from pyzotero import zotero

from app.config import settings

# Item types that are never "papers" and should not be processed directly.
SKIP_ITEM_TYPES = {"attachment", "note", "annotation"}

# Only these link modes have a file stored on Zotero's servers that the API
# can serve. "linked_file" points at a path on the user's own disk and
# "linked_url" is just a bookmark — neither can be downloaded.
STORED_LINK_MODES = {"imported_file", "imported_url"}


class ZoteroConnector:
    """Thin pyzotero wrapper scoped to the configured library."""
    def __init__(self) -> None:
        """Create the pyzotero client from settings."""
        self.zot = zotero.Zotero(
            settings.zotero_user_id,
            settings.zotero_library_type,
            settings.zotero_api_key,
        )

    def library_version(self) -> int:
        """Current Zotero library version (the correct cursor for syncing)."""
        # Method in current pyzotero; was a property in some older releases.
        version = self.zot.last_modified_version
        if callable(version):
            version = version()
        return int(version)

    def get_items_since(self, version: int) -> list[dict]:
        """All regular items modified after the given library version.

        Zotero's `since` parameter takes a *library version*, not a
        timestamp. `everything()` follows pagination so nothing past the
        default page size is dropped. Attachments and notes come back in the
        same feed and are filtered out here.
        """
        items = self.zot.everything(self.zot.items(since=version))
        return [
            item
            for item in items
            if item.get("data", {}).get("itemType") not in SKIP_ITEM_TYPES
        ]

    def find_pdf_attachment_key(self, item_key: str) -> str | None:
        """Key of the first downloadable PDF attachment, or None."""
        for child in self.zot.children(item_key):
            data = child.get("data", {})
            if (
                data.get("itemType") == "attachment"
                and data.get("contentType") == "application/pdf"
                and data.get("linkMode") in STORED_LINK_MODES
            ):
                return data["key"]
        return None

    def download_pdf(self, attachment_key: str, save_path: str) -> str:
        """Download a stored PDF attachment to save_path.

        pyzotero's file() handles the redirect to Zotero's file storage,
        which a plain HTTP GET on the attachment URL does not follow.
        """
        content = self.zot.file(attachment_key)
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(content)
        return save_path
