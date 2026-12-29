import json

import pytest

from genseed.data.corpus import read_rust_corpus
from genseed.train.training import Document, check_splits


DOC = Document("abcabcabcabcabcabcabcabc", "test")


def test_cross_split_duplicate():
    with pytest.raises(ValueError, match="duplicate"):
        check_splits({"train": [DOC], "test": [DOC]})


def test_rust_corpus_source_counts_and_prefix_deduplication(tmp_path):
    def write(name, rows):
        (tmp_path / name).write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    def document(label, score=3):
        return dict(text=label + "a" * 2048, score=score)

    write("kowikitext.jsonl", [dict(text=document(f"wiki-{index}")["text"]) for index in range(3)])
    for shard in range(3):
        rows = [document("too-high", 5), dict(text="too short", score=3),
                document("wiki-0"), *(document(f"edu-{shard}-{index}", 3 + index % 2)
                                      for index in range(4))]
        write(f"data-{shard:05}.jsonl", rows)
    splits = read_rust_corpus(tmp_path, train_docs=5, eval_docs=5)
    assert splits == read_rust_corpus(tmp_path, train_docs=5, eval_docs=5)
    summary = check_splits(splits)
    assert all(counts["korean-webtext-edu"]["documents"] == 4 and
               counts["kowikitext"]["documents"] == 1 for counts in summary.values())
    for index, documents in enumerate(splits.values()):
        assert documents[0].text.startswith(f"edu-{index}-0")
        assert documents[-1].text.startswith(f"wiki-{index}")
