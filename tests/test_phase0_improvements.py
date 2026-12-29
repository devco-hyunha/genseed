"""Tests for Phase 0 improvements: device/DML safety, Muon, WSD, load balancing, BPB, decoding."""
import math
from pathlib import Path

import pytest
import torch

from genseed.model.blt import BLT, Config
from genseed.inference.checkpoint import load, save
from genseed.inference.decoding import ByteSelector, DecodeOptions
from genseed.device import (
    autocast_context,
    default_batch_workers,
    device_label,
    is_cuda,
    is_dml,
    resolve_amp_dtype,
    resolve_device,
    safe_sdpa,
)
from genseed.eval.evaluation import evaluate
from genseed.train.lr_ranger import Ranger
from genseed.train.muon import is_muon_parameter, split_muon_parameters
from genseed.train.schedules import WSDSchedule
from genseed.model.sequence import block_sequence, default_sequence
from genseed.train.training import Document, Trainer


DOC = Document("토끼는 숲 속에서 친구들과 함께 재미있게 놀았습니다. " * 4, "test")


def test_device_helpers_and_dml_branching():
    cpu = resolve_device("cpu")
    assert cpu.type == "cpu"
    assert not is_dml(cpu)
    assert not is_cuda(cpu)
    assert device_label(cpu) == "cpu"
    assert is_dml("dml")
    assert is_dml("privateuseone:0")
    assert device_label("dml") == "dml"
    assert resolve_amp_dtype("none", cpu) is None
    assert resolve_amp_dtype("bf16", "dml") is None
    assert resolve_amp_dtype("fp16", "dml") is None
    assert resolve_amp_dtype("auto", "dml") is None
    assert resolve_amp_dtype("bf16", cpu) == torch.bfloat16
    assert default_batch_workers("cpu", 4) == 4
    assert default_batch_workers("cuda", 4) == 1
    assert default_batch_workers("dml", 4) == 1
    with autocast_context("dml", torch.bfloat16):
        x = torch.randn(2, 4, 6, 8)
    k = torch.randn(2, 2, 6, 8)
    v = torch.randn(2, 2, 6, 8)
    out = safe_sdpa(x, k, v, is_causal=True, enable_gqa=True)
    ref = torch.nn.functional.scaled_dot_product_attention(
        x, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), is_causal=True
    )
    torch.testing.assert_close(out, ref)


def test_ranger_cosine_does_not_store_previous_gradient():
    param = torch.nn.Parameter(torch.ones(4, 4))
    opt = Ranger([param], lr=0.003)
    opt.configure_cosine_decay(10)
    for _ in range(3):
        param.grad = torch.ones_like(param)
        opt.step()
    assert "previous_gradient" not in opt.state[param]


def test_wsd_schedule_phases():
    sched = WSDSchedule(total_steps=10, peak_lr=0.003, min_lr=0.0003, warmup_steps=2, decay_steps=3)
    assert sched.lr_at(0) == pytest.approx(0.00165)
    assert sched.lr_at(1) == pytest.approx(0.003)
    assert sched.lr_at(4) == pytest.approx(0.003)
    assert sched.lr_at(7) == pytest.approx(0.003)
    assert sched.lr_at(9) == pytest.approx(0.0003)
    restored = WSDSchedule.from_dict(sched.to_dict())
    assert restored == sched


def test_muon_with_wsd_training_and_checkpoint_resume(tmp_path):
    torch.manual_seed(7)
    model = BLT(default_sequence(4), Config(width=16, heads=4, kv_heads=2, memory="hash"))
    groups = split_muon_parameters(model)
    assert len(groups) == 2
    assert groups[0]["use_muon"] is True
    assert groups[1]["use_muon"] is False
    assert not is_muon_parameter("embedding.weight", model.embedding.weight)
    assert not is_muon_parameter("output.1.weight", model.output[1].weight)

    sched = WSDSchedule(total_steps=10, peak_lr=0.003, min_lr=0.0003, warmup_steps=2, decay_steps=3)
    trainer = Trainer(model, lr=0.003, limit=64, optimizer_name="muon", wsd_schedule=sched)
    losses = trainer.train([DOC], 3)
    assert all(math.isfinite(x) for x in losses)
    path = tmp_path / "muon.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.optimizer_name == "muon"
    assert restored.wsd_schedule == sched
    assert restored.step == 3
    next_a = trainer.train([DOC], 2)
    next_b = restored.train([DOC], 2)
    assert next_b == pytest.approx(next_a, rel=1e-5, abs=1e-6)


def test_loss_free_stage_routing_balance_updates_bias():
    torch.manual_seed(7)
    seq = block_sequence(4, 6)
    cfg = Config(width=16, heads=4, memory="hash", stage_routing=True, routing_balance_rate=0.05)
    model = BLT(seq, cfg)
    assert len(model._routing_bias_names) >= 1
    trainer = Trainer(model, lr=0.001, limit=64, optimizer_name="adamw")
    trainer.train([DOC], 2)
    for buf_name in model._routing_bias_names.values():
        bias = getattr(model, buf_name)
        assert bias.abs().sum().item() > 0
        assert bias.mean().item() == pytest.approx(0.0, abs=1e-6)


def test_evaluate_reports_final_bits_per_byte_for_looped_model():
    torch.manual_seed(7)
    seq = block_sequence(8, 12)
    cfg = Config(
        width=16, heads=4, kv_heads=2, memory="hash", stage_routing=True,
        layer_loop_start=2, layer_loop_layers=3, layer_loop_count=2,
    )
    model = BLT(seq, cfg)
    res = evaluate(model, [DOC], 64, loop_loss_aggregation="geometric")
    assert "final_bits_per_byte" in res
    assert math.isfinite(res["final_bits_per_byte"])
    assert res["final_bits_per_byte"] > 0
    assert res["final_bits_per_byte"] != pytest.approx(res["bits_per_byte"])


def test_decoding_top_p_and_repetition_penalty():
    prompt = "토끼는 숲 ".encode("utf-8")
    opts = DecodeOptions(utf8=True, temperature=0.8, top_p=0.9, repetition_penalty=1.2, seed=7)
    selector = ByteSelector(prompt, opts)
    logits = torch.zeros(256)
    logits[ord("a")] = 2.0
    logits[ord("b")] = 1.9
    # Repeat 'a' into history, then verify greedy with repetition penalty prefers 'b'
    greedy_opts = DecodeOptions(utf8=True, temperature=0.0, repetition_penalty=1.5, seed=7)
    greedy_sel = ByteSelector(b"aaa", greedy_opts)
    chosen = greedy_sel.select(logits, remaining=4)
    assert chosen == ord("b")
    # Ensure top-p sampling produces valid bytes
    sampled = bytearray()
    for rem in range(12, 0, -1):
        sampled.append(selector.select(torch.randn(256), remaining=rem))
    sampled.decode("utf-8", errors="strict")

