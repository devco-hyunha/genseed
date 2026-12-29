import math

import pytest
import torch

from genseed.inference.checkpoint import load, save
from genseed.train.training import Document, Trainer, check_splits, objective, training_window


DOC = Document("abcabcabcabcabcabcabcabc", "test")


def test_step_callback_records_training_metrics(model):
    trainer = Trainer(model(), batch_size=2)
    rows = []
    losses = trainer.train([DOC], 2, step_callback=rows.append)
    assert [row["step"] for row in rows] == [1, 2]
    for row, loss in zip(rows, losses):
        assert row["loss_nats"] == loss
        assert row["bpb"] == pytest.approx(loss / math.log(2))
        assert sum(row["source_bytes"].values()) == row["target_bytes"]
        assert math.isfinite(row["grad_norm_before_clip"])


def test_training_updates_router_block_and_hash(model):
    network = model(memory="hash", route_threshold=0)
    trainer = Trainer(network)
    before = {key: item.detach().clone() for key, item in network.named_parameters()}
    losses = trainer.train([DOC], 12)
    assert losses[-1] < losses[0]
    for prefix in ("routers.assist", "blocks.assist", "hash_tables"):
        assert any(not torch.equal(before[key], param)
                   for key, param in network.named_parameters() if key.startswith(prefix))


def test_rotating_training_window_reaches_document_body_and_resumes(tmp_path, model):
    data = "안녕하세요. 반갑습니다. 오늘은 맑아요.".encode()
    windows = [training_window(data, 10, epoch, "rotate") for epoch in range(4)]
    assert windows[0] == training_window(data, 10, 6, "prefix")
    assert len(set(windows)) == 4
    assert all(len(window) == 11 and window[0] & 0xC0 != 0x80 for window in windows)
    trainer = Trainer(model(), limit=10, batch_size=2, window_mode="rotate")
    docs = [Document(data.decode(), "test")]
    trainer.train(docs, 2)
    path = tmp_path / "rotating.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.window_mode == "rotate"
    assert trainer.train(docs, 2) == restored.train(docs, 2)


def test_prompt_completion_uses_only_answer_targets(model):
    prompt = "질문: 서울은 어느 나라에 있나요?\n답변: "
    completion = "대한민국."
    doc = Document.from_pair(prompt, completion, "test")
    network = model()
    loss, size, output = objective(network, doc, len(doc.data) - 1)
    assert size == len(completion.encode())
    labels = torch.tensor(list(completion.encode()))
    expected = torch.nn.functional.cross_entropy(output.logits[0, -size:], labels, reduction="sum")
    torch.testing.assert_close(loss, expected)
    with pytest.raises(ValueError, match="past the prompt"):
        objective(network, doc, len(prompt.encode()) - 1)
    with pytest.raises(ValueError, match="duplicate prompt"):
        check_splits({"train": [doc], "test": [Document.from_pair(prompt, "한국.", "test")]})
