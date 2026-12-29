import pytest
import torch
from types import SimpleNamespace

from genseed.model.block_options import (QUANTIZATIONS, RECURRENCES, BlockMemory, BlockPrecision,
                                   block_config_options)
from genseed.model.blt import BLT, Config, GlobalBlock
from genseed.model.blocks import GlobalBlock as GlobalBlockImpl
from genseed.inference.checkpoint import load_for_generation, save
from genseed.model.sequence import default_sequence
from genseed.train.training import Trainer

torch.set_num_threads(1)


def test_blt_block_compatibility_import():
    assert GlobalBlock is GlobalBlockImpl


def test_new_run_recurrence_default_is_selective_ssm_without_changing_resume_checks():
    args = SimpleNamespace(block_quantization=None, block_activation_bits=None,
                           block_recurrence=None, block_state_size=None, kv_heads=None)
    assert block_config_options(args, default_recurrence="selective_ssm") == {
        "block_recurrence": "selective_ssm"
    }
    assert block_config_options(args) == {}
    assert block_config_options(args, default_kv_heads=2) == {"kv_heads": 2}
    args.block_recurrence = "rg_lru"
    assert block_config_options(args, default_recurrence="selective_ssm")["block_recurrence"] == "rg_lru"


@pytest.mark.parametrize("recurrence", RECURRENCES)
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
@pytest.mark.parametrize("kind", ["context", "local"])
def test_main_block_causal_and_differentiable(recurrence, quantization, kind):
    torch.manual_seed(42)
    block = GlobalBlock(8, 2, kind, quantization=quantization, recurrence=recurrence, state_size=2)
    x = torch.randn(5, 8, requires_grad=True)
    full = block(x)
    torch.testing.assert_close(full[:3], block(x[:3]), atol=1e-5, rtol=1e-5)
    full.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in block.parameters() if p.grad is not None)
    if recurrence != "none":
        assert block.recurrent.out.weight.grad.abs().sum() > 0


def test_main_block_checkpoint_roundtrip(tmp_path):
    config = Config(width=8, heads=2, block_quantization="ternary_mean",
                    block_recurrence="mlgru", block_activation_bits=8)
    model = BLT(default_sequence(), config).eval()
    tokens = torch.tensor([list(b"abcabcabc")])
    path = tmp_path / "model.pt"
    save(path, Trainer(model), "test")
    restored = load_for_generation(path)
    assert restored.config == config
    torch.testing.assert_close(model(tokens).logits, restored(tokens).logits)
    assert any(isinstance(m, BlockMemory) for m in restored.modules())


def test_sdpa_gqa_is_causal_differentiable_and_checkpointable(tmp_path):
    from genseed.model.block_options import GroupedQueryCausalAttention, _apply_rope, _rms_norm_last

    torch.manual_seed(6)
    block = GlobalBlock(16, 4, "context", recurrence="selective_ssm", state_size=2,
                        kv_heads=2)
    assert isinstance(block.attention, GroupedQueryCausalAttention)
    x = torch.randn(6, 16, requires_grad=True)
    y = block(x)
    torch.testing.assert_close(y[:4], block(x[:4]), atol=1e-5, rtol=1e-5)
    attention = block.attention
    qkv = attention.qkv(block.norm(x))
    q, k, v = torch.split(qkv, (16, 8, 8), dim=-1)
    q = _apply_rope(_rms_norm_last(q.reshape(6, 4, 4).permute(1, 0, 2).unsqueeze(0)))
    k = _apply_rope(_rms_norm_last(k.reshape(6, 2, 4).permute(1, 0, 2).unsqueeze(0))).repeat_interleave(2, dim=1)
    v = v.reshape(6, 2, 4).permute(1, 0, 2).unsqueeze(0).repeat_interleave(2, dim=1)
    reference = attention.out(torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True).squeeze(0).transpose(0, 1).reshape(6, 16))
    torch.testing.assert_close(attention(block.norm(x)), reference, atol=1e-6, rtol=1e-5)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    model = BLT(default_sequence(), Config(width=16, heads=4, kv_heads=2,
                                          block_recurrence="selective_ssm", block_state_size=2))
    path = tmp_path / "gqa.pt"
    save(path, Trainer(model), "test")
    assert load_for_generation(path).config.kv_heads == 2


def test_four_pass_three_layer_loop_has_causal_auxiliary_losses_and_roundtrips(tmp_path):
    from genseed.train.objectives import byte_objective

    config = Config(width=8, heads=2, memory="none", stage_routing=True,
                    block_recurrence="selective_ssm", kv_heads=1,
                    layer_loop_start=2, layer_loop_layers=3, layer_loop_count=4)
    model = BLT(default_sequence(8), config)
    tokens = torch.tensor([list(b"abcdefgh")])
    result = model(tokens)
    assert len(result.loop_logits) == 4
    assert result.logits.shape == (1, 8, 256)
    torch.testing.assert_close(result.logits[:, :5], model(tokens[:, :5]).logits,
                               atol=1e-5, rtol=1e-5)
    loss, _, output = byte_objective(model, b"abcdefghi")
    assert len(output.loop_logits) == 4
    loss.backward()
    assert model.embedding.weight.grad is not None
    path = tmp_path / "loop.pt"
    save(path, Trainer(model), "test")
    restored = load_for_generation(path)
    assert restored.config.layer_loop_count == 4
    assert restored.config.layer_loop_layers == 3
    torch.testing.assert_close(model(tokens).logits, restored(tokens).logits)


def test_invalid_main_block_options():
    with pytest.raises(ValueError):
        BLT(default_sequence(), Config(block_recurrence="unknown"))
    with pytest.raises(ValueError):
        BlockPrecision("unknown")
    with pytest.raises(ValueError):
        BLT(default_sequence(), Config(block_state_size=0))
    with pytest.raises(ValueError):
        BLT(default_sequence(), Config(width=16, heads=4, kv_heads=3))
