from copy import deepcopy
from dataclasses import asdict
import random

import pytest
import torch

from genseed.model.blt import BLT, Config
from genseed.inference.checkpoint import load, load_for_generation, save, snapshot
from genseed.train.lr_ranger import LEGACY_MIN_LR
from genseed.model.sequence import default_sequence
from genseed.train.training import Document, Trainer

torch.set_num_threads(1)
DOC = Document("abcabcabcabcabcabcabcabc", "test")

SNAPSHOT_KEYS = [
    "version", "dataset", "sequence", "config", "model", "optimizer", "lr", "seed",
    "optimizer_parameter_names", "limit", "step", "history", "batch_size",
    "documents_seen", "window_mode", "loop_loss_aggregation", "optimizer_name",
    "wsd_schedule", "ranger", "torch_rng", "python_rng", "cuda_rng",
]


def test_checkpoint_save_restore_resume_and_rollback_contract(tmp_path, model):
    network = model()
    trainer = Trainer(network, batch_size=2, limit=24, ranger=True, ranger_min_lr=0.0001)
    tokens = torch.tensor([list(DOC.data)])
    first_losses = trainer.train([DOC], 1)
    assert first_losses == [pytest.approx(5.432811260223389, rel=1e-5, abs=1e-6)]
    previous = deepcopy(snapshot(trainer, "demo"))
    network.eval()
    with torch.no_grad():
        previous_output = network(tokens).logits.detach()
    network.train()
    second_losses = trainer.train([DOC], 1)
    assert second_losses == [pytest.approx(5.417876720428467, rel=1e-5, abs=1e-6)]
    network.eval()
    with torch.no_grad():
        active_output = network(tokens).logits.detach()
    network.train()
    path = tmp_path / "checkpoint.pt"
    save(path, trainer, "demo", previous)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert list(raw) == ["active", "previous"]
    assert list(raw["active"]) == SNAPSHOT_KEYS
    assert list(raw["previous"]) == SNAPSHOT_KEYS
    active = raw["active"]
    assert active["version"] == 1
    assert active["dataset"] == "demo"
    assert active["step"] == 2
    assert raw["previous"]["step"] == 1
    assert active["documents_seen"] == 4
    assert active["batch_size"] == 2
    assert active["limit"] == 24
    assert active["lr"] == 0.003
    assert active["history"] == []
    assert active["window_mode"] == "prefix"
    assert active["ranger"] == {"algorithm": "radam-lookahead", "min_lr": 0.0001}
    assert active["cuda_rng"] == []
    assert active["config"] == asdict(network.config)
    assert len(active["config"]) == 42
    assert active["sequence"] == network.sequence.to_dict()
    assert list(active["model"]) == list(network.state_dict())
    assert len(active["model"]) == 67
    assert active["optimizer_parameter_names"] == [list(dict(network.named_parameters()))]
    assert active["optimizer"]["param_groups"][0]["lr"] == 0.003
    assert len(active["optimizer"]["state"]) == 67

    generated = load_for_generation(path)
    assert not generated.training
    assert list(generated.state_dict()) == list(network.state_dict())
    assert all(torch.equal(value, network.state_dict()[name])
               for name, value in generated.state_dict().items())
    with torch.no_grad():
        torch.testing.assert_close(generated(tokens).logits, active_output, rtol=0, atol=0)

    restored, returned_previous = load(path, "demo")
    assert returned_previous["step"] == 1
    assert restored.step == 2
    assert restored.documents_seen == 4
    assert restored.batch_size == 2
    assert restored.limit == 24
    assert restored.current_lr == pytest.approx(0.003)
    assert restored.ranger.min_lr == 0.0001
    restored.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored.model(tokens).logits, active_output, rtol=0, atol=0)

    documents = [DOC, Document("abcabcabcxyz", "other")]
    saved_torch_rng = active["torch_rng"].clone()
    saved_python_rng = active["python_rng"]
    restored_losses = restored.train(documents, 2)
    torch.set_rng_state(saved_torch_rng)
    random.setstate(saved_python_rng)
    original_losses = trainer.train(documents, 2)
    assert restored_losses == original_losses
    assert list(restored.model.state_dict()) == list(trainer.model.state_dict())
    for expected, actual in zip(restored.model.parameters(), trainer.model.parameters()):
        assert torch.equal(expected, actual)

    rollback, no_previous = load(path, "demo", rollback=True)
    assert no_previous is None
    assert rollback.step == 1
    assert rollback.documents_seen == 2
    assert rollback.history == []
    assert rollback.current_lr == pytest.approx(0.003)
    assert rollback.ranger.min_lr == 0.0001
    assert list(rollback.model.state_dict()) == list(previous["model"])
    assert all(torch.equal(value, previous["model"][name])
               for name, value in rollback.model.state_dict().items())
    rollback.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(rollback.model(tokens).logits, previous_output, rtol=0, atol=0)
    with pytest.raises(ValueError, match="dataset"):
        load(path, "other-dataset")


def test_legacy_ranger_checkpoint_loads_as_fresh_ranger(tmp_path):
    torch.manual_seed(7)
    network = BLT(default_sequence(), Config(width=16))
    trainer = Trainer(network, batch_size=2, limit=24, ranger=True, ranger_min_lr=0.0001)
    trainer.train([DOC], 1)
    path = tmp_path / "ranger.pt"
    save(path, trainer, "demo")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    legacy = raw["active"]
    assert len(legacy["optimizer"]["state"]) == 67
    legacy["ranger"] = {"algorithm": "legacy-loss-ranger"}
    legacy["optimizer"]["param_groups"][0]["lr"] = 0.001
    legacy.pop("optimizer_parameter_names")
    legacy_path = tmp_path / "legacy-ranger.pt"
    torch.save(raw, legacy_path)

    restored, returned_previous = load(legacy_path, "demo")
    assert returned_previous is None
    assert restored.ranger is not None
    assert restored.ranger.min_lr == LEGACY_MIN_LR
    assert restored.current_lr == pytest.approx(0.001)
    assert restored.step == 1
    assert restored.documents_seen == 2
    assert restored.batch_size == 2
    assert restored.limit == 24
    assert len(restored.optimizer.state) == 0
    assert list(restored.model.state_dict()) == list(network.state_dict())
    for expected, actual in zip(restored.model.parameters(), network.parameters()):
        assert torch.equal(expected, actual)

    legacy_torch_rng = legacy["torch_rng"].clone()
    legacy_python_rng = legacy["python_rng"]
    restored_losses = restored.train([DOC], 1)
    reference_network = BLT(default_sequence(), Config(width=16))
    reference_network.load_state_dict(legacy["model"])
    reference = Trainer(reference_network, lr=0.001, seed=7, limit=24, batch_size=2,
                        ranger=True, ranger_min_lr=LEGACY_MIN_LR)
    reference.step = legacy["step"]
    reference.documents_seen = legacy["documents_seen"]
    reference.history = list(legacy["history"])
    torch.set_rng_state(legacy_torch_rng)
    random.setstate(legacy_python_rng)
    reference_losses = reference.train([DOC], 1)
    assert restored_losses == reference_losses
    assert restored.current_lr == pytest.approx(0.001)
    for expected, actual in zip(restored.model.parameters(), reference.model.parameters()):
        assert torch.equal(expected, actual)


def test_checkpoint_rejects_unsupported_version_and_missing_previous(tmp_path, model):
    trainer = Trainer(model())
    path = tmp_path / "single.pt"
    save(path, trainer, "demo")
    with pytest.raises(ValueError, match="previous"):
        load(path, "demo", rollback=True)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    raw["active"]["version"] = 2
    invalid = tmp_path / "invalid-version.pt"
    torch.save(raw, invalid)
    with pytest.raises(ValueError, match="version"):
        load_for_generation(invalid)
