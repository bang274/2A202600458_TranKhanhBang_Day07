from __future__ import annotations

import math
import re

from .models import Document


class FixedSizeChunker:
    """
    Split text into fixed-size chunks with optional overlap.

    Rules:
        - Each chunk is at most chunk_size characters long.
        - Consecutive chunks share overlap characters.
        - The last chunk contains whatever remains.
        - If text is shorter than chunk_size, return [text].
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        
        # Split on sentence boundaries: ". ", "! ", "? ", or ".\n"
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks: list[str] = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            chunk_sentences = sentences[i:i + self.max_sentences_per_chunk]
            chunks.append(" ".join(chunk_sentences))
        
        return chunks


class RecursiveChunker:
    """
    Recursively split text using separators in priority order.

    Default separator priority:
        ["\n\n", "\n", ". ", " ", ""]
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # Fallback to character splitting if no separators left
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        separator = separators[0]
        remaining = separators[1:]
        
        # If the separator is empty, split into characters
        if not separator:
            return self._split(text, [])

        # Split text by the current separator
        splits = text.split(separator)
        
        final_chunks = []
        current_chunk = ""
        
        for i, part in enumerate(splits):
            # Re-add separator except for the last part
            if i < len(splits) - 1:
                part += separator
            
            if not part:
                continue

            if len(part) > self.chunk_size:
                # If a single part is too big, try smaller separators recursively
                if current_chunk:
                    final_chunks.append(current_chunk.strip())
                    current_chunk = ""
                final_chunks.extend(self._split(part, remaining))
            elif len(current_chunk) + len(part) <= self.chunk_size:
                current_chunk += part
            else:
                if current_chunk:
                    final_chunks.append(current_chunk.strip())
                current_chunk = part
        
        if current_chunk:
            final_chunks.append(current_chunk.strip())
            
        return [c for c in final_chunks if c]


class ParentChildChunker:
    """
    Implements Small-to-Big (Parent-Child) chunking.
    
    It splits text into large 'parent' chunks and then splits each parent 
    into smaller 'child' chunks. The children are stored with a reference 
    to their parent's full text.
    """

    def __init__(self, parent_chunker: FixedSizeChunker | RecursiveChunker | SentenceChunker, 
                 child_chunker: FixedSizeChunker | RecursiveChunker | SentenceChunker) -> None:
        self.parent_chunker = parent_chunker
        self.child_chunker = child_chunker

    def chunk(self, text: str) -> list[str]:
        """Returns only the child strings (basic interface)."""
        all_children = []
        parents = self.parent_chunker.chunk(text)
        for parent in parents:
            all_children.extend(self.child_chunker.chunk(parent))
        return all_children

    def chunk_to_docs(self, text: str, doc_id: str) -> list[Document]:
        """Returns a list of Documents where each Document is a child linked to its parent."""
        docs = []
        parents = self.parent_chunker.chunk(text)
        for i, parent_text in enumerate(parents):
            children = self.child_chunker.chunk(parent_text)
            for j, child_text in enumerate(children):
                # Create a unique ID for the child
                child_id = f"{doc_id}_p{i}_c{j}"
                # Store the parent content in metadata for retrieve-parent logic
                metadata = {
                    "parent_id": f"{doc_id}_p{i}",
                    "parent_content": parent_text,
                    "is_child": True
                }
                docs.append(Document(id=child_id, content=child_text, metadata=metadata))
        return docs




def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns 0.0 if either vector has zero magnitude.
    """
    mag_a = math.sqrt(_dot(vec_a, vec_a))
    mag_b = math.sqrt(_dot(vec_b, vec_b))
    
    if mag_a == 0 or mag_b == 0:
        return 0.0
        
    return _dot(vec_a, vec_b) / (mag_a * mag_b)


class ChunkingStrategyComparator:
    """Run all built-in chunking strategies and compare their results."""

    def compare(self, text: str, chunk_size: int = 200) -> dict:
        strategies = {
            "fixed_size": FixedSizeChunker(chunk_size=chunk_size),
            "by_sentences": SentenceChunker(max_sentences_per_chunk=3),
            "recursive": RecursiveChunker(chunk_size=chunk_size)
        }
        
        results = {}
        for name, chunker in strategies.items():
            chunks = chunker.chunk(text)
            results[name] = {
                "count": len(chunks),
                "avg_length": sum(len(c) for c in chunks) / len(chunks) if chunks else 0,
                "chunks": chunks
            }
        return results
