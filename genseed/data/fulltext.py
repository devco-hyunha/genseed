"""Full-text adapters for the legacy source selection."""
from hashlib import sha256
import json
from itertools import zip_longest

from ..train.training import Document

from ..train.training import Document


def full_samples(rows):
    return [Document(row["text"], row["genre"]) for row in rows
            if len(row["text"].encode("utf-8")) >= 2]


def full_source(paths, count, source, seen, heldout_texts, *, window, limit, offset):
    """Select with the legacy prefix keys while retaining complete source text."""
    output, fallback = [], {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                row = json.loads(line)
                if source == "edu" and not 3 <= row["score"] <= 4:
                    continue
                text = row["text"]
                if text in heldout_texts:
                    continue
                prefix = window(text, offset).encode("utf-8")
                if len(prefix) <= limit:
                    prefix = window(text, 0).encode("utf-8")
                    if len(prefix) > limit and len(fallback) < count:
                        key = sha256(prefix[:65]).digest()
                        if key not in seen:
                            fallback.setdefault(key, text)
                    continue
                key = sha256(prefix[:65]).digest()
                if key in seen:
                    continue
                seen.add(key)
                output.append(Document(text, source))
                if len(output) == count:
                    return output
    for key, text in fallback.items():
        if key not in seen:
            seen.add(key)
            output.append(Document(text, source))
            if len(output) == count:
                return output
    raise ValueError(f"{source}: requested {count}, found {len(output)}")


def additional_sources(corpus):
    """Stream more eligible local documents without cycling either source."""
    def read(paths, source):
        for path in paths:
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    row = json.loads(line)
                    if source == "edu" and not 3 <= row["score"] <= 4:
                        continue
                    if len(row["text"].encode("utf-8")) >= 2:
                        yield source, Document(row["text"], source)

    edu = read(sorted(corpus.glob("data-*.jsonl")), "edu")
    wiki = read([corpus / "kowikitext.jsonl"], "wiki")
    for education, encyclopedia in zip_longest(edu, wiki):
        if education is not None:
            yield education
        if encyclopedia is not None:
            yield encyclopedia
