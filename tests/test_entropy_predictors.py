from dataclasses import asdict

import pytest
import torch

from genseed.model.blt import BLT, Config, patch_ends
from genseed.inference.checkpoint import load_for_generation, save
from genseed.patching.entropy_predictors import NeuralEntropyPredictor, PredictorSpec, train_predictor
from genseed.patching.predictive_patching import calibrate_threshold, fit_model_patching
from genseed.model.sequence import default_sequence
from genseed.train.training import Document, Trainer


torch.set_num_threads(1)


@pytest.mark.parametrize("kind", ["transformer", "mlgru", "rg_lru", "gated_delta", "selective_ssm"])
@pytest.mark.parametrize("quantization", ["none", "ternary_mean", "ternary_median", "int8"])
def test_predictor_is_causal_and_differentiable(kind, quantization):
    spec = PredictorSpec(kind=kind, width=8, heads=2, context=4, state_size=2,
                         quantization=quantization, activation_bits=8, sparsity="2:4")
    predictor = NeuralEntropyPredictor(spec)
    tokens = torch.tensor([11, 23, 41, 55, 63, 71, 82, 93])
    full = predictor.next_entropies(tokens)
    for end in range(1, len(tokens) + 1):
        torch.testing.assert_close(full[:end], predictor.next_entropies(tokens[:end]), atol=1e-5, rtol=1e-5)
    loss = predictor(tokens[:4][None]).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in predictor.parameters() if p.grad is not None)


def test_relative_patch_rule_and_minimum():
    config = Config(patching="predicted", patch_size=4, min_patch_size=2,
                    predictive_rule="relative", relative_threshold=1)
    assert patch_ends(b"abcdefg", config, next_entropies=[1, 1.5, 3, 3, 3, 3, 3]) == [2, 6]


def test_unicode_boundary_defers_without_losing_bytes():
    config = Config(patching="predicted", patch_size=2, min_patch_size=2, patch_boundary="unicode")
    data = "가😀나".encode("utf8")
    ends = patch_ends(data, config, next_entropies=[0] * len(data))
    assert ends == [2, 6, 9]
    for end in ends:
        data[:end + 1].decode("utf8")
    assert patch_ends(data[:5], config, next_entropies=[0] * 5) == [2]
    with pytest.raises(UnicodeDecodeError):
        patch_ends(b"\xff", config, next_entropies=[0])


def test_neural_predictor_checkpoint_and_frozen_model(tmp_path):
    spec = PredictorSpec(kind="rg_lru", width=8, heads=2, context=4)
    predictor = train_predictor([Document("abcabcabcabc", "test")], spec, steps=2, batch_size=2)
    network = BLT(default_sequence(), Config(width=16, patching="predicted", predictor_spec=asdict(spec)))
    network.entropy_predictor.load_state_dict(predictor.state_dict())
    network.predictive_ready.fill_(True)
    assert not any(p.requires_grad for p in network.entropy_predictor.parameters())
    path = tmp_path / "neural.pt"
    save(path, Trainer(network), "test")
    restored = load_for_generation(path)
    tokens = torch.tensor([list(b"abcabcabc")])
    torch.testing.assert_close(network.eval()(tokens).logits, restored(tokens).logits)


def test_threshold_calibration_uses_training_samples():
    network = BLT(default_sequence(), Config(width=16, patching="predicted"))
    docs = [Document("abcabcabcabcabcabc", "test"), Document("abababababababab", "test")]
    fit_model_patching(network, docs)
    report = calibrate_threshold(network, docs, target_bytes=3, sample_documents=2)
    assert report["documents"] == 2
    assert network.config.predictive_threshold == report["threshold"]
    assert 1 <= report["measured_bytes"] <= network.config.patch_size
