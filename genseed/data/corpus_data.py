"""Training document records, split validation and dataset fingerprints."""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256


@dataclass(frozen=True)
class Document:
    text: str
    source: str
    completion_start: int | None = None

    @classmethod
    def from_pair(cls, prompt, completion, source):
        if not prompt or not completion:
            raise ValueError("prompt and completion must be nonempty")
        return cls(prompt + completion, source, len(prompt.encode("utf-8")))

    @property
    def data(self):
        return self.text.encode("utf-8")


def check_splits(splits):
    owners = {}
    prompt_owners = {}
    summary = {}
    for name, documents in splits.items():
        if not documents:
            raise ValueError(f"empty {name} split")
        by_source = {}
        for doc in documents:
            data = doc.data
            if len(data) < 2:
                raise ValueError("a document must contain at least two bytes")
            digest = sha256(data).hexdigest()
            if owners.setdefault(digest, name) != name:
                raise ValueError("duplicate document across splits")
            if doc.completion_start is not None:
                start = doc.completion_start
                if not 0 < start < len(data) or data[start] & 0xC0 == 0x80:
                    raise ValueError("completion must start on a UTF-8 boundary after the prompt")
                prompt_id = sha256(data[:start]).hexdigest()
                if prompt_owners.setdefault(prompt_id, name) != name:
                    raise ValueError("duplicate prompt across splits")
            counts = by_source.setdefault(doc.source, Counter())
            counts.update(documents=1, bytes=len(data))
        summary[name] = by_source
    return summary


def fingerprint(splits):
    import json
    payload = {
        name: [{key: value for key, value in asdict(doc).items() if value is not None}
               for doc in documents]
        for name, documents in splits.items()
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
