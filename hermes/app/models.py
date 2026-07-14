"""Shared dataclasses for sections and retrieval chunks."""

from dataclasses import dataclass


@dataclass
class Section:
    """A logical section of a paper, e.g. 'Introduction' or 'Results'."""

    heading: str
    text: str
    page: int  # 1-indexed page where the section starts


@dataclass
class Chunk:
    """A retrieval unit stored in the vector database."""

    text: str
    heading: str
    page: int
