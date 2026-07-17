"""PDF text and section extraction with heading detection."""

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

# Paper-specific numbered titles like "3.2 Attention" or "4 Why Self-Attention"
# that aren't in the generic keyword list.
_NUMBERED_TITLE = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][A-Za-z]")

MAX_HEADING_LEN = 80
MIN_LINE_LEN = 3
MAX_COLON_HEADING_WORDS = 6
MAX_NUMBERED_TITLE_WORDS = 8
MAX_TITLECASE_WORDS = 8

# Lowercase words allowed inside a title-case heading ("Applications of
# Attention in our Model").
_TITLE_STOPWORDS = {
    "a", "an", "and", "at", "by", "for", "in", "of", "on",
    "or", "our", "the", "to", "via", "with",
}


def _is_titlecase_heading(line: str) -> bool:
    """Short title-case line with no terminal period, e.g. 'Multi-Head Attention'.

    PDF extractors often strip section numbers into separate spans, so real
    headings arrive as bare title-case lines the keyword list can't know.
    """
    if line.endswith(".") or line.endswith(","):
        return False
    words = line.split()
    if not 1 <= len(words) <= MAX_TITLECASE_WORDS:
        return False
    if not (words[0][0].isupper() or words[0][0].isdigit()):
        return False
    return all(
        w[0].isupper() or w[0].isdigit() or w[0] == "(" or w in _TITLE_STOPWORDS
        for w in words
    )


def _normalize(text: str) -> str:
    """Lowercase and strip numbering/colons for keyword matching."""
    return _NUMBER_PREFIX.sub("", text.lower()).rstrip(":").strip()


def _is_heading(line: str) -> bool:
    """Decide whether a single line of text is a section heading.

    Headings are short. Without the length guard, any paragraph starting
    with "Results ..." would be misread as a heading and its content lost;
    the word cap on the colon rule keeps list-introducing sentences
    ("...in three different ways:") from being misread the same way.
    """
    if len(line) > MAX_HEADING_LEN:
        return False
    if _normalize(line) in HEADING_KEYWORDS:
        return True
    if line.isupper():
        return True
    if (
        _NUMBERED_TITLE.match(line)
        and not line.endswith(".")
        and len(line.split()) <= MAX_NUMBERED_TITLE_WORDS
    ):
        return True
    if line.endswith(":") and len(line.split()) <= MAX_COLON_HEADING_WORDS:
        return True
    return _is_titlecase_heading(line)


def extract_text(pdf_path: str) -> str:
    """Concatenated plain text of every page."""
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
        """Emit the accumulated section if it retained any text."""
        text = "\n".join(parts).strip()
        if text and _normalize(heading) not in EXCLUDED_SECTIONS:
            sections.append(Section(heading=heading, text=text, page=page_start))

    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            if parts:
                flush()
                parts = []
            page_start = page_num
            # Scan line by line: PDF extractors often merge a heading and the
            # paragraph after it into one block, which block-level scanning
            # would miss.
            for block in page.get_text("blocks"):
                for line in block[4].splitlines():
                    line = line.strip()
                    if len(line) < MIN_LINE_LEN:
                        continue
                    if _is_heading(line):
                        flush()
                        heading = line.rstrip(":").strip()
                        parts, page_start = [], page_num
                    else:
                        parts.append(line)
    flush()
    return sections
