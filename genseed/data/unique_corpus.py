"""Build a single-pass corpus without cycling or duplicate text chunks."""
from collections import Counter
from hashlib import sha256
import unicodedata

from .sentences import sentence_chunks, split_document
from ..train.training import Document


def text_key(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    return sha256(normalized.encode("utf-8")).digest()


def build_unique(pools, evaluation, limit=2048, *, extra_documents=(), minimum_chunks=0):
    heldout = set()
    for group in evaluation.values():
        for document in group:
            heldout.add(text_key(document.text))
            for chunk in sentence_chunks(document.text, limit):
                heldout.add(text_key(chunk))

    documents = []
    seen_documents, seen_chunks = set(), set()
    stats = Counter()
    digest = sha256(f"unique-sentence-v1:{limit}\0".encode())
    def add_document(source, document):
        key = text_key(document.text)
        if key in seen_documents or key in heldout:
            stats[f"{source}_duplicate_documents"] += 1
            return
        seen_documents.add(key)
        for chunk in split_document(document, limit):
            key = text_key(chunk.text)
            if key in heldout or key in seen_chunks:
                stats[f"{source}_duplicate_chunks"] += 1
                continue
            if not chunk.text.strip():
                continue
            seen_chunks.add(key)
            item = Document(chunk.text, source)
            documents.append(item)
            stats[f"{source}_chunks"] += 1
            data = item.data
            digest.update(source.encode() + b"\0" + len(data).to_bytes(8, "big") + data)

    for source in sorted(pools):
        for document in pools[source]:
            add_document(source, document)
    if len(documents) < minimum_chunks:
        for source, document in extra_documents:
            add_document(source, document)
            if len(documents) >= minimum_chunks:
                break
    return documents, digest.hexdigest(), dict(stats)
