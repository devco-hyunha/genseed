"""Build a compact, deduplicated Stage 1 training package (.jsonl.gz) for Colab/Kaggle.

Reads existing local corpora (or explicit JSONL inputs), filters low-quality
fragments, deduplicates against held-out validation splits, and samples sources
according to Stage 1 curriculum ratios (capping translated fairy tales to avoid
translationese bias).

Output directory layout (uploadable directly as a Kaggle Dataset or to Drive):
  <out-dir>/train.jsonl.gz      - UTF-8 JSONL records {"text": ..., "source": ...}
  <out-dir>/validation.jsonl    - Held-out validation splits {"text": ..., "source": ..., "split": ...}
  <out-dir>/manifest.json       - Source counts, byte totals, SHA-256, and dataset fingerprint
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import unicodedata

from genseed.data.corpus_data import Document, fingerprint
from genseed.data.sentences import sentence_chunks


DEFAULT_STAGE1_WEIGHTS = {
    "wiki": 0.40,
    "tiny-ko-stories": 0.25,
    "tinystories-korean-translation": 0.18,
    "literature": 0.10,
    "aihub-derived-story": 0.07,
}


def normalize_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def is_clean_korean_chunk(text: str, min_bytes: int = 96) -> bool:
    encoded = text.encode("utf-8")
    if len(encoded) < min_bytes:
        return False
    stripped = text.strip()
    if not stripped:
        return False
    # Reject chunks dominated by replacement chars or non-printable control bytes.
    if "\ufffd" in stripped:
        return False
    printable = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\t")
    if printable / len(stripped) < 0.95:
        return False
    hangul = sum(1 for ch in stripped if "\uac00" <= ch <= "\ud7a3")
    if hangul / max(1, len(stripped)) < 0.20:
        return False
    return True


def package_documents(
    source_docs: dict[str, list[Document]],
    validation_splits: dict[str, list[Document]],
    out_dir: Path,
    *,
    weights: dict[str, float] = DEFAULT_STAGE1_WEIGHTS,
    target_mb: float = 650.0,
    max_chunk_bytes: int = 2048,
    seed: int = 7,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect normalized keys from validation splits (doc + sentence chunks) to guarantee zero leakage.
    blocked_keys = set()
    val_records = []
    for split_name, docs in sorted(validation_splits.items()):
        for doc in docs:
            blocked_keys.add(normalize_key(doc.text))
            for val_chunk in sentence_chunks(doc.text, max_chunk_bytes):
                blocked_keys.add(normalize_key(val_chunk))
            val_records.append({"text": doc.text, "source": doc.source, "split": split_name})

    # Clean, split at sentence boundaries (<= max_chunk_bytes), deduplicate, and shuffle per source.
    pools = {}
    skipped = Counter()
    for src, docs in sorted(source_docs.items()):
        if weights.get(src, 0.0) <= 0:
            continue
        cleaned = []
        seen_docs = set()
        seen = set()
        for doc in docs:
            text = doc.text.strip()
            if not text:
                skipped[f"{src}:quality"] += 1
                continue
            doc_key = normalize_key(text)
            if doc_key in blocked_keys or doc_key in seen_docs:
                skipped[f"{src}:dup_or_val"] += 1
                continue
            seen_docs.add(doc_key)
            for piece in sentence_chunks(text, max_chunk_bytes):
                chunk = piece.strip()
                if not is_clean_korean_chunk(chunk):
                    skipped[f"{src}:quality"] += 1
                    continue
                key = normalize_key(chunk)
                if key in blocked_keys or key in seen:
                    skipped[f"{src}:dup_or_val"] += 1
                    continue
                seen.add(key)
                cleaned.append(Document(chunk, src))
        if cleaned:
            random.Random(seed + hash(src) % 100003).shuffle(cleaned)
            pools[src] = cleaned

    active_weights = {src: weights[src] for src in pools if weights.get(src, 0.0) > 0}
    if not active_weights:
        raise ValueError("no clean training documents available for any configured source")
    total_w = sum(active_weights.values())
    norm_weights = {src: w / total_w for src, w in active_weights.items()}

    target_bytes = int(target_mb * 1024 * 1024)
    cursors = {src: 0 for src in pools}
    emitted_bytes = Counter()
    emitted_chunks = Counter()
    selected = []
    total_emitted_bytes = 0
    sources = sorted(norm_weights)

    while total_emitted_bytes < target_bytes:
        available = [s for s in sources if cursors[s] < len(pools[s])]
        if not available:
            break
        # Pick source most behind its target byte share.
        denom = max(1, total_emitted_bytes)
        chosen = max(
            available,
            key=lambda s: (norm_weights[s] - emitted_bytes[s] / denom, norm_weights[s], s),
        )
        doc = pools[chosen][cursors[chosen]]
        cursors[chosen] += 1
        doc_bytes = len(doc.data)
        selected.append(doc)
        emitted_bytes[chosen] += doc_bytes
        emitted_chunks[chosen] += 1
        total_emitted_bytes += doc_bytes

    train_path = out_dir / "train.jsonl.gz"
    with gzip.open(train_path, "wt", encoding="utf-8", compresslevel=6) as stream:
        for doc in selected:
            stream.write(json.dumps({"text": doc.text, "source": doc.source}, ensure_ascii=False) + "\n")

    val_path = out_dir / "validation.jsonl"
    with val_path.open("w", encoding="utf-8") as stream:
        for row in val_records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_sha256 = hashlib.sha256(train_path.read_bytes()).hexdigest()
    dataset_fp = fingerprint({"train": selected})
    manifest = {
        "version": 1,
        "stage": "stage1_basic_language",
        "dataset_fingerprint": dataset_fp,
        "train_file": train_path.name,
        "train_sha256": train_sha256,
        "train_compressed_mb": round(train_path.stat().st_size / (1024 * 1024), 2),
        "train_uncompressed_mb": round(total_emitted_bytes / (1024 * 1024), 2),
        "train_chunks": len(selected),
        "validation_file": val_path.name,
        "validation_chunks": len(val_records),
        "target_weights": norm_weights,
        "actual_byte_ratios": {
            s: round(emitted_bytes[s] / max(1, total_emitted_bytes), 4) for s in emitted_bytes
        },
        "source_chunks": dict(emitted_chunks),
        "source_bytes": dict(emitted_bytes),
        "skipped": dict(skipped),
        "seed": seed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _load_local_sources(max_per_source: int | None = None):
    """Load local wiki, literature, and fairy-tale corpora without excluded edu webtext."""
    source_docs = defaultdict(list)
    validation_splits = defaultdict(list)

    # 1. Load validation splits from general-validation if available.
    gen_val = Path(".local/literature/fairy-tale-333273/general-validation/validation.jsonl")
    if gen_val.is_file():
        with gen_val.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    validation_splits["original_validation"].append(
                        Document(row["text"], row.get("source", "wiki"))
                    )

    # 2. Load kowikitext + reserve wiki.
    wiki_files = [
        Path(".local/reconstructed-corpus/jsonl/kowikitext.jsonl"),
        Path(".local/data/reserve-double-edu-wiki-v1/wiki.jsonl.gz"),
    ]
    for path in wiki_files:
        if not path.is_file():
            continue
        opener = gzip.open if path.suffix == ".gz" else Path.open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if max_per_source and len(source_docs["wiki"]) >= max_per_source:
                    break
                if line.strip():
                    row = json.loads(line)
                    source_docs["wiki"].append(Document(row["text"], "wiki"))

    # 3. Load literature reserve.
    story_reserve = Path(".local/data/reserve-bang-stories-v1/stories.jsonl")
    if story_reserve.is_file():
        with story_reserve.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    source_docs["literature"].append(Document(row["text"], "literature"))

    # 4. Load story-only fairy sqlite corpus.
    fairy_db = Path(".local/literature/fairy-tale-333273/story-only/corpus.sqlite3")
    if fairy_db.is_file():
        with closing(sqlite3.connect(fairy_db)) as db:
            for src in ("tiny-ko-stories", "tinystories-korean-translation", "aihub-derived-story"):
                limit_sql = f" limit {int(max_per_source)}" if max_per_source else ""
                for (blob,) in db.execute(
                    f"select data from train where source=? order by rowid{limit_sql}", (src,)
                ):
                    source_docs[src].append(Document(bytes(blob).decode("utf-8"), src))

    return source_docs, validation_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(".local/stage1-package"))
    parser.add_argument("--target-mb", type=float, default=650.0,
                        help="Target uncompressed UTF-8 size in MiB (default: 650 MiB for 30M Stage 1).")
    parser.add_argument("--max-per-source", type=int, default=350000,
                        help="Cap raw rows loaded per source to keep RAM bounded.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    source_docs, validation_splits = _load_local_sources(max_per_source=args.max_per_source)
    manifest = package_documents(
        source_docs, validation_splits, args.out_dir,
        target_mb=args.target_mb, seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
