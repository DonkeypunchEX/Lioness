import re

import fitz  # PyMuPDF

from app.models import Section

# Exact-match section names (after stripping numbering, case, and colons).
HEADING_KEYWORDS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "materials and methods",
    "methods",
    "methodology",
    "results",
    "results and discussion",
    "discussion",
    "conclusion",
    "conclusions",
    "limitations",
    "future work",
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "supplementary material",
}

# Sections whose body text pollutes retrieval (citation lists, thank-yous).
EXCLUDED_SECTIONS = {
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
}

# Leading "1.", "2.3", "IV." style numbering on headings.
_NUMBER_PREFIX = re.compile(r"^(\d+(\.\d+)*[.)]?|[ivxlc]+[.)])\s+", re.IGNORECASE)

MAX_HEADING_LEN = 80
MIN_BLOCK_LEN = 3


def _normalize(text: str) -> str:
    return _NUMBER_PREFIX.sub("", text.lower()).rstrip(":").strip()


def _is_heading(text: str) -> bool:
    # Headings are short single lines. Without the length/newline guard, any
    # paragraph starting with "Results ..." would be misread as a heading and
    # its content lost.
    if "\n" in text or len(text) > MAX_HEADING_LEN:
        return False
    if _normalize(text) in HEADING_KEYWORDS:
        return True
    return text.isupper() or text.endswith(":")


def extract_text(pdf_path: str) -> str:
    with fitz.open(pdf_path) as doc:
        return "".join(page.get_text() for page in doc)


def extract_sections(pdf_path: str) -> list[Section]:
    """Split a PDF into sections by detecting headings, tracking pages.

    Reference/acknowledgement sections are dropped — their text is noise for
    retrieval. Anything before the first detected heading is kept as
    'Preamble' (usually title + abstract on papers without an explicit
    Abstract heading). Sections spanning pages are split at page boundaries
    (keeping the same heading) so every chunk cites the page its text is on.
    """
    sections: list[Section] = []
    heading, parts, page_start = "Preamble", [], 1

    def flush() -> None:
        text = "\n".join(parts).strip()
        if text and _normalize(heading) not in EXCLUDED_SECTIONS:
            sections.append(Section(heading=heading, text=text, page=page_start))

    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            if parts:
                flush()
                parts = []
            page_start = page_num
            for block in page.get_text("blocks"):
                text = block[4].strip()
                if len(text) < MIN_BLOCK_LEN:
                    continue
                if _is_heading(text):
                    flush()
                    heading = text.rstrip(":").strip()
                    parts, page_start = [], page_num
                else:
                    parts.append(text)
    flush()
    return sections
