from dataclasses import replace

import pytest
import torch

from genseed.model.blt import BLT, Config, quota_routes
from genseed.model.routing import quota_routes as quota_routes_impl
from genseed.inference.checkpoint import load, save
from genseed.model.memory import RequestMemory
from genseed.model.sequence import Rule, default_sequence
from genseed.train.training import Document, Trainer


DOC = Document("abcabcabcabcabcabcabcabc", "test")


def test_blt_quota_routes_compatibility_import():
    assert quota_routes is quota_routes_impl


def test_disallowed_block_and_request_cleanup():
    sequence = default_sequence()
    sequence = replace(sequence, rules=tuple(replace(rule, min_bytes=5) if rule.optional else rule
                                            for rule in sequence.rules))
    network = BLT(sequence, Config(width=16, memory="temporary", route_threshold=0))
    handle = network.blocks["assist"].register_forward_hook(
        lambda *_: pytest.fail("disallowed block executed"))
    try:
        data = torch.tensor([list(DOC.data), list(DOC.data)])
        output = network(data)
        assert output.uses["assist"] == 0
        assert output.memory[0] == output.memory[1]
        assert output.memory[0]["reclaimed"] == output.memory[0]["reclaim_target"] > 0
    finally:
        handle.remove()
    request = RequestMemory(32, 0.08, 0.015)
    request.step(["assist"], b"abc")
    request.step([], b"abca")
    assert request.stats["reclaimed"] == 1 and not request.tables


def test_group_routing_preserves_depth_constraints_and_causality(model):
    base = model(memory="temporary")
    sequence = replace(base.sequence, rules=tuple(replace(rule, optional=False)
                                                   for rule in base.sequence.rules))
    network = BLT(sequence, replace(base.config, route_groups=2))
    tokens = torch.tensor([list(DOC.data)])
    output = network(tokens)
    assert sum(output.uses.values()) == output.patches * 2
    network.eval()
    torch.testing.assert_close(network(tokens).logits, output.logits)
    Trainer(network).train([DOC], 1)
    assert network.group_router.weight.grad.abs().sum().item() > 0
    edited = tokens.clone()
    edited[:, 12:] = 110
    network.eval()
    torch.testing.assert_close(network(tokens).logits[:, :12], network(edited).logits[:, :12])
    with pytest.raises(ValueError, match="must divide"):
        BLT(sequence, replace(base.config, route_groups=3))


def test_quota_routes_use_all_alternatives_without_future_dependencies(tmp_path):
    base = default_sequence()
    extras = tuple(Rule(f"assist_{i}", start=2, stop=3, optional=True) for i in (1, 2))
    sequence = replace(base, rules=base.rules + extras)
    network = BLT(sequence, Config(width=16, decoder_window=0, patch_size=2, router_quota=2))
    with torch.no_grad():
        for index, router in enumerate(network.routers.values()):
            router.weight.zero_()
            router.bias.fill_(-100 - index)
    tokens = torch.tensor([list(DOC.data)])
    network.eval()
    result = network(tokens)
    assert result.patches == 12
    assert all(result.uses[name] == 4 for name in ("assist", "assist_1", "assist_2"))
    changed = tokens.clone()
    changed[:, 11:] = 100
    torch.testing.assert_close(result.logits[:, :11], network(changed).logits[:, :11])
    torch.testing.assert_close(result.logits[:, :11], network(tokens[:, :11]).logits)
    with torch.no_grad():
        for router in network.routers.values():
            router.bias.zero_()
    trainer = Trainer(network)
    trainer.train([DOC], 1)
    for name in ("assist", "assist_1", "assist_2"):
        assert network.blocks[name].ff[1].weight.grad.abs().sum().item() > 0
        assert network.routers[name].weight.grad.abs().sum().item() > 0
    path = tmp_path / "quota.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.config.router_quota == 2
    assert restored.train([DOC], 1) == trainer.train([DOC], 1)
