"""Section-to-chunk splitting sized for the embedding model."""

from app.models import Chunk, Section


class Chunker:
    """Split sections into word-bounded chunks with overlap.

    Chunk size must stay under the embedding model's max sequence length —
    all-MiniLM-L6-v2 silently truncates at 256 tokens. Dense technical text
    tokenizes at ~1.3-1.6 tokens per whitespace word, so the 150-word default
    (set in config) keeps every chunk fully embedded with margin to spare.
    """

    def __init__(self, chunk_size: int = 150, overlap: int = 30) -> None:
        """Configure chunk size and overlap, both in whitespace words."""
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_sections(self, sections: list[Section]) -> list[Chunk]:
        """Split each section into overlapping chunks carrying its metadata."""
        chunks: list[Chunk] = []
        for section in sections:
            words = section.text.split()
            if not words:
                continue
            if len(words) <= self.chunk_size:
                chunks.append(
                    Chunk(text=section.text, heading=section.heading, page=section.page)
                )
                continue
            start = 0
            while start < len(words):
                end = min(start + self.chunk_size, len(words))
                chunks.append(
                    Chunk(
                        text=" ".join(words[start:end]),
                        heading=section.heading,
                        page=section.page,
                    )
                )
                if end == len(words):
                    break
                start = end - self.overlap
        return chunks
