import json

from genseed.data.fulltext import full_samples, full_source
from genseed.data.sentences import sentence_chunks, split_document
from genseed.train.training import Document


def test_korean_sentences_are_packed_without_loss():
    text = "첫 문장입니다. 두 번째 문장입니다.\n마지막 문장입니다."
    chunks = list(sentence_chunks(text, 32))
    assert "".join(chunks) == text
    assert all(len(chunk.encode("utf8")) <= 32 for chunk in chunks)
    assert chunks[0].rstrip().endswith(".")


def test_oversized_sentence_keeps_unicode_and_tail():
    text = "가나다라마바사" * 30 + ". 끝."
    chunks = list(sentence_chunks(text, 23))
    assert "".join(chunks) == text
    assert all(len(chunk.encode("utf8")) <= 23 for chunk in chunks)
    assert "".join(doc.text for doc in split_document(Document(text, "edu"), 23)) == text


def test_sources_keep_original_text(tmp_path):
    text = "가" * 3000 + "끝."
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"text": text, "score": 3}) + "\n", encoding="utf8")
    def window(value, offset):
        return value.encode("utf8")[offset:offset + 2052].decode("utf8", errors="ignore")
    docs = full_source([path], 1, "edu", set(), set(), window=window, limit=2048, offset=2048)
    assert docs[0].text == text
    assert full_samples([{"text": text, "genre": "story"}])[0].text == text
