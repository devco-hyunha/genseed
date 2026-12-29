"""Deterministic samples from the Rust project's UTF-8 JSONL exports."""
from hashlib import sha256
import json

from ..train.training import Document


def _take(paths, count, source, seen, education=False):
    documents = []
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    doc = Document(row["text"], source)
                    data = doc.data
                    if education and not 3 <= row["score"] <= 4:
                        continue
                except (KeyError, AttributeError, TypeError, UnicodeError, json.JSONDecodeError) as error:
                    raise ValueError(f"invalid corpus row at {path}:{line_number}") from error
                if len(data) < 2048:
                    continue
                # Deduplicate the complete input used by the existing 64-byte run.
                # This also catches identical documents and duplicated longer prefixes.
                key = sha256(data[:65]).digest()
                if key in seen:
                    continue
                seen.add(key)
                documents.append(doc)
                if len(documents) == count:
                    return documents
    raise ValueError(f"{source}: expected {count} eligible documents, found {len(documents)}")


def read_rust_corpus(directory, train_docs=5000, eval_docs=40):
    for count in (train_docs, eval_docs):
        if count < 5 or count % 5:
            raise ValueError("Rust corpus document counts must be positive multiples of five")
    shards = sorted(directory.glob("data-*.jsonl"))
    wiki_path = directory / "kowikitext.jsonl"
    if len(shards) < 3 or not wiki_path.is_file():
        raise ValueError("Rust corpus needs at least three education exports and kowikitext.jsonl")
    wiki_train, wiki_eval = train_docs // 5, eval_docs // 5
    seen = set()
    wiki = _take([wiki_path], wiki_train + 2 * wiki_eval, "kowikitext", seen)
    return {
        "train": _take(shards[:1], 4 * wiki_train, "korean-webtext-edu", seen, education=True)
        + wiki[:wiki_train],
        "validation": _take(shards[1:2], 4 * wiki_eval, "korean-webtext-edu", seen, education=True)
        + wiki[wiki_train:wiki_train + wiki_eval],
        "test": _take(shards[2:3], 4 * wiki_eval, "korean-webtext-edu", seen, education=True)
        + wiki[wiki_train + wiki_eval:],
    }
