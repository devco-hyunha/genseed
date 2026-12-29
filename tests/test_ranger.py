from copy import deepcopy
import math

import pytest
import torch

from genseed.inference.checkpoint import load, save
from genseed.train.lr_ranger import LOOKAHEAD_STEPS, Ranger
from genseed.train.training import Document, Trainer


DOC = Document("abcabcabcabcabcabcabcabc", "test")


@pytest.mark.parametrize("alternating", [False, True])
def test_ranger_cosine_decay_survives_optimizer_reload(alternating):
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = Ranger([parameter], lr=0.003)
    optimizer.configure_cosine_decay(11)
    rates = []
    for _ in range(5):
        rates.append(optimizer.param_groups[0]["lr"])
        parameter.grad = torch.ones_like(parameter) * (-1 if alternating and len(rates) % 2 else 1)
        optimizer.step()
    saved = deepcopy(optimizer.state_dict())
    other = torch.nn.Parameter(parameter.detach().clone())
    restored = Ranger([other], lr=0.003)
    restored.load_state_dict(saved)
    for _ in range(6):
        rates.append(restored.param_groups[0]["lr"])
        other.grad = torch.ones_like(other) * (-1 if alternating and len(rates) % 2 else 1)
        restored.step()
    assert rates == sorted(rates, reverse=True)
    assert rates[-1] == pytest.approx(restored.min_lr)
    for step, rate in enumerate(rates):
        expected = restored.min_lr + (0.003 - restored.min_lr) * (1 + math.cos(math.pi * step / 10)) / 2
        assert rate == pytest.approx(expected)


def test_legacy_ranger_resume_decays_from_current_rate():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = Ranger([parameter], lr=0.001)
    optimizer.configure_cosine_decay(total_steps=20, completed_steps=10)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    rates = []
    for _ in range(10):
        rates.append(optimizer.param_groups[0]["lr"])
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    assert rates == sorted(rates, reverse=True)
    assert rates[-1] == pytest.approx(optimizer.min_lr)


@pytest.mark.parametrize("min_lr", [0.0001, 0.00001])
def test_ranger_lookahead_and_bounds(min_lr):
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    reference = torch.nn.Parameter(parameter.detach().clone())
    ranger = Ranger([parameter], lr=0.01, min_lr=min_lr)
    assert ranger.param_groups[0]["lr"] == 0.003
    assert ranger.clamp(1e-7) == min_lr
    radam = torch.optim.RAdam([reference], lr=0.003, betas=(0.95, 0.999), eps=1e-5)
    for step in range(1, LOOKAHEAD_STEPS + 1):
        parameter.grad = reference.grad = torch.tensor([100.0 if step == 3 else 1.0])
        ranger.step()
        radam.step()
        expected = reference if step < LOOKAHEAD_STEPS else (1 + reference) / 2
        torch.testing.assert_close(parameter, expected)
        assert ranger.param_groups[0]["lr"] == 0.003


def test_ranger_adapts_learning_rate_for_the_next_step():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    ranger = Ranger([parameter], lr=0.0003)
    rate = ranger.param_groups[0]
    observed = []
    for gradient in (1.0, 1.0, -1.0):
        parameter.grad = torch.tensor([gradient])
        ranger.step()
        observed.append(rate["lr"])
    assert observed[0] == 0.0003
    assert observed[1] > observed[0]
    assert observed[2] < observed[1]
    assert rate["lr_alignment"] < 0
    assert rate["lr"] >= ranger.min_lr


def test_batch_accumulation_and_ranger_resume(tmp_path, model):
    single = Trainer(model(), ranger=True, ranger_min_lr=0.00001)
    batch = Trainer(model(), batch_size=2, ranger=True, ranger_min_lr=0.00001)
    trace = []
    assert batch.train([DOC], 1, lr_trace=trace) == single.train([DOC], 1)
    for expected, actual in zip(single.model.parameters(), batch.model.parameters()):
        torch.testing.assert_close(expected, actual)
    assert batch.documents_seen == 2
    assert trace == [dict(step=1, used=0.003, next=0.003)]
    path = tmp_path / "ranger.pt"
    save(path, batch, "demo")
    restored, _ = load(path, "demo")
    assert restored.batch_size == 2
    assert restored.documents_seen == 2
    assert restored.ranger.min_lr == batch.ranger.min_lr
    assert restored.current_lr == batch.current_lr
    documents = [DOC, Document("fedc", "test")]
    original_trace, restored_trace = [], []
    losses = batch.train(documents, LOOKAHEAD_STEPS, lr_trace=original_trace)
    assert restored.train(documents, LOOKAHEAD_STEPS, lr_trace=restored_trace) == losses
    assert restored_trace == original_trace
    assert all(a["next"] == b["used"] for a, b in zip(original_trace, original_trace[1:]))
    for expected, actual in zip(batch.model.parameters(), restored.model.parameters()):
        torch.testing.assert_close(expected, actual)
