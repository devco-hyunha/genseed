import torch

from genseed.model.blt import BLT, Config
from genseed.inference.checkpoint import load, save
from genseed.model.sequence import block_sequence
from genseed.train.training import Document, Trainer


DOC = Document("abcabcabcabcabcabcabcabc", "test")


def test_hash_table_expansion_preserves_predictions_and_adam_moments(tmp_path, model):
    trainer = Trainer(model())
    trainer.train([DOC], 2)
    row = torch.tensor([list(DOC.data)])
    expected = trainer.model.eval()(row).logits.detach()
    old_weight = trainer.model.hash_tables["3"].weight
    moments = trainer.optimizer.state[old_weight]["exp_avg"].clone()
    trainer.expand_hash_tables(512)
    torch.testing.assert_close(trainer.model(row).logits, expected, atol=0, rtol=0)
    new_weight = trainer.model.hash_tables["3"].weight
    assert old_weight not in trainer.optimizer.state
    assert torch.equal(trainer.optimizer.state[new_weight]["exp_avg"], moments.repeat(4, 1))
    trainer.train([DOC], 1)
    assert trainer.optimizer.state[new_weight]["step"].item() == 3
    path = tmp_path / "expanded.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.config.hash_buckets == 512
    assert restored.train([DOC], 1) == trainer.train([DOC], 1)


def test_local_decoder_upgrade_preserves_initial_logits_and_resumes(tmp_path, model):
    trainer = Trainer(model(memory="both"))
    trainer.train([DOC], 1)
    row = torch.tensor([list(DOC.data)])
    network = trainer.model.eval()
    expected = network(row).logits.detach()
    trainer.enable_decoder_window(4)
    torch.testing.assert_close(network(row).logits, expected, atol=0, rtol=0)
    trainer.train([DOC], 2)
    assert network.local_decoder.attention.in_proj_weight.grad.abs().sum().item() > 0
    network.eval()
    edited = row.clone()
    edited[:, 10:] = 75
    torch.testing.assert_close(network(row).logits[:, :10], network(edited).logits[:, :10])
    states = torch.rand(16, network.config.width)
    changed = states.clone()
    changed[:4] = 4
    torch.testing.assert_close(network.local_decoder(states)[7:],
                               network.local_decoder(changed)[7:])
    path = tmp_path / "decoder-window.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.config.decoder_window == 4
    assert restored.train([DOC], 1) == trainer.train([DOC], 1)


def test_block_layout_and_expansion_resume(tmp_path):
    import torch
    from genseed.model.blt import BLT, Config
    from genseed.inference.checkpoint import load, save
    from genseed.model.sequence import block_sequence
    from genseed.train.training import Document, Trainer

    model = BLT(block_sequence(5, 23), Config(width=16, heads=4, stage_routing=True,
                                              memory="both", patching="entropy"))
    trainer = Trainer(model, limit=32, ranger=True)
    docs = [Document("토끼는 숲에서 길을 찾았다.", "story")]
    trainer.train(docs, 1)
    model.eval()
    tokens = torch.tensor([list(docs[0].data)], dtype=torch.long)
    with torch.no_grad():
        expected = model(tokens).logits
    trainer.expand_blocks(26)
    trainer.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(expected, trainer.model(tokens).logits)
    trainer.train(docs, 1)
    path = tmp_path / "expanded.pt"
    save(path, trainer, "test")
    restored, _ = load(path, "test")
    assert sum(map(len, restored.model.layout.stages)) == 26
    assert restored.step == 2
    assert len(restored.optimizer.state) == len(trainer.optimizer.state)
    assert restored.train(docs, 1) == trainer.train(docs, 1)
