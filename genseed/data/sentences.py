"""Lossless UTF-8 document packing at sentence boundaries."""
import re

from ..train.training import Document

_BOUNDARY = re.compile(r"""[.!?。！？][\"'”’»」』）)]*(?:[ \t]+|\r?\n+|$)|\r?\n+""")


def _pieces(text):
    start = 0
    for match in _BOUNDARY.finditer(text):
        yield text[start:match.end()]
        start = match.end()
    if start < len(text):
        yield text[start:]


def _split_oversize(text, limit):
    """Split an overlong sentence at whitespace, or at a Unicode boundary."""
    while len(text.encode("utf-8")) > limit:
        used = end = 0
        for char in text:
            size = len(char.encode("utf-8"))
            if used + size > limit:
                break
            used += size
            end += 1
        if not end:
            raise ValueError("byte limit cannot hold a Unicode character")
        space = max((i + 1 for i, char in enumerate(text[:end]) if char.isspace()), default=0)
        if space:
            end = space
        yield text[:end]
        text = text[end:]
    if text:
        yield text


def sentence_chunks(text, limit=2048):
    """Yield consecutive chunks, preserving every character and the byte limit."""
    if limit < 4:
        raise ValueError("limit must be at least four bytes")
    pending = ""
    pending_bytes = 0
    for sentence in _pieces(text):
        for piece in _split_oversize(sentence, limit):
            size = len(piece.encode("utf-8"))
            if pending and pending_bytes + size > limit:
                yield pending
                pending, pending_bytes = "", 0
            pending += piece
            pending_bytes += size
    if pending:
        yield pending


def split_document(document, limit=2048):
    if document.completion_start is not None:
        raise ValueError("paired documents require prompt-aware splitting")
    previous = None
    for chunk in sentence_chunks(document.text, limit):
        if len(chunk.encode("utf-8")) == 1 and previous:
            if len(previous.encode("utf-8")) <= 2:
                previous += chunk
            else:
                previous, chunk = previous[:-1], previous[-1] + chunk
                yield Document(previous, document.source)
                previous = chunk
            continue
        if previous is not None:
            yield Document(previous, document.source)
        previous = chunk
    if previous and len(previous.encode("utf-8")) >= 2:
        yield Document(previous, document.source)
