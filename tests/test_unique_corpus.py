from genseed.data.unique_corpus import build_unique, text_key
from genseed.train.training import Document, Trainer
from genseed.model.blt import BLT, Config
from genseed.model.sequence import default_sequence


def test_unique_text_and_heldout_are_excluded():
    pools = {
        "edu": [Document("가 나. 다 라.", "edu"), Document("가  나. 다 라.", "edu")],
        "literature": [Document("가 나. 다 라.", "story"), Document("검증 문장.", "story")],
        "wiki": [Document("새로운 문장.", "wiki")],
    }
    heldout = {"validation": [Document("검증 문장.", "validation")]}
    docs, fingerprint, stats = build_unique(pools, heldout)
    assert len(docs) == 2
    assert len({text_key(doc.text) for doc in docs}) == 2
    assert all(doc.text != "검증 문장." for doc in docs)
    assert fingerprint == build_unique(pools, heldout)[1]
    assert sum(v for k, v in stats.items() if "duplicate" in k) >= 2


def test_last_batch_does_not_wrap():
    model = BLT(default_sequence(), Config(width=16))
    trainer = Trainer(model, batch_size=2, limit=16)
    docs = [Document(f"document {i}.", "test") for i in range(3)]
    losses = trainer.train(docs, 2, stop_at_documents=len(docs))
    assert len(losses) == 2
    assert trainer.documents_seen == 3
    assert trainer.train(docs, 1, stop_at_documents=len(docs)) == []
