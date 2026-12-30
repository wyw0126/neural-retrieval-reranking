"""Bounded UTF-8 ingestion and deterministic, provenance-preserving chunks.

This module does not write files, create database rows, or use a model.
Offsets are Python Unicode character offsets into the decoded source.
"""
from dataclasses import dataclass
from hashlib import sha256
import re


MAX_UPLOAD_BYTES = 1024 * 1024
MAX_CHUNKS = 4096
SUPPORTED_SUFFIXES = frozenset({".txt", ".md"})
_BOUNDARY = re.compile(r"\n\s*\n|[。！？.!?](?:\s+|(?=[\u3400-\u9fff]))|\n|\s+")


@dataclass(frozen=True)
class ParsedDocument:
    text: str
    source_sha256: str
    source_bytes: int


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    start: int
    end: int
    text: str


def parse_text(data: bytes, suffix: str) -> ParsedDocument:
    """Validate the bounded payload; do not interpret Markdown as executable markup."""
    if suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Only UTF-8 TXT and Markdown are supported")
    if not isinstance(data, bytes) or not 1 <= len(data) <= MAX_UPLOAD_BYTES:
        raise ValueError("Invalid document size")
    try:
        source = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        raise ValueError("Document must be valid UTF-8") from None
    if not source.strip():
        raise ValueError("Empty document")
    if any((ord(ch) < 32 and ch not in "\r\n\t") or 127 <= ord(ch) <= 159
           for ch in source):
        raise ValueError("Unsupported control character")
    return ParsedDocument(source, sha256(data).hexdigest(), len(data))


def chunk_text(source: str, *, max_chars: int = 600, overlap_chars: int = 80) -> tuple[Chunk, ...]:
    """Split near a late text boundary, with bounded overlapping source spans.

    Character limits are deterministic, not tokenizer guarantees; embedding-stage
    input limits need a separate check against the selected model tokenizer.
    """
    if (type(max_chars) is not int or type(overlap_chars) is not int
            or not 16 <= max_chars <= 4096
            or not 0 <= overlap_chars <= max_chars // 3):
        raise ValueError("Invalid chunk size or overlap")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Empty document")
    chunks = []
    start = 0
    while start < len(source):
        hard_end = min(start + max_chars, len(source))
        end = hard_end
        if hard_end < len(source):
            # Prefer natural boundaries only in the latter third; this provides
            # forward progress even with overlap and punctuation-heavy text.
            minimum = start + (2 * max_chars) // 3
            candidates = [start + m.end() for m in _BOUNDARY.finditer(source[start:hard_end])
                          if start + m.end() >= minimum]
            if candidates:
                end = max(candidates)
        span = source[start:end]
        if span.strip():
            if len(chunks) >= MAX_CHUNKS:
                raise ValueError("Document exceeds chunk limit")
            chunks.append(Chunk(len(chunks), start, end, span))
        if end == len(source):
            break
        start = end - overlap_chars
    return tuple(chunks)
