import pytest
import torch

from genseed.model.blt import BLT, Config
from genseed.model.blt import connect_dna
from genseed.model.dna import connect_dna as connect_dna_impl
from genseed.inference.checkpoint import load, save
from genseed.train.training import Document, Trainer


DOC = Document("abcabcabcabcabcabcabcabc", "test")


def test_blt_dna_compatibility_import():
    assert connect_dna is connect_dna_impl


@pytest.mark.parametrize("order", ["fixed", "variable"])
def test_dna_chain_preserves_causal_outputs_and_per_unit_quota(order, tmp_path):
    from genseed.model.blt import connect_dna
    from genseed.model.sequence import dna_sequence

    base = BLT(dna_sequence(), Config(width=16, patch_size=2, router_quota=2,
                                      memory="both"))
    network = connect_dna(base, 2, order, progressive=False)
    value = torch.tensor([list(DOC.data)])
    prefix = value[:, :11]
    result = network(value)
    assert len(result.uses) == 12 and sum(result.dna_routes) == result.patches
    for prefix_id in ("", "dna1_"):
        assert sum(count for key, count in result.uses.items()
                   if key.startswith(prefix_id + "assist")) == result.patches
    torch.testing.assert_close(network(prefix).logits, result.logits[:, :11])
    trainer = Trainer(network)
    trainer.train([DOC], 1)
    path = tmp_path / "chain.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.config.dna_order == order
    assert trainer.train([DOC], 1) == restored.train([DOC], 1)


def test_single_dna_order_is_identical():
    from genseed.model.blt import connect_dna
    from genseed.model.sequence import dna_sequence

    base = BLT(dna_sequence(), Config(width=16, router_quota=2))
    variable = connect_dna(base, 1, "variable")
    value = torch.tensor([list(DOC.data)])
    torch.testing.assert_close(base(value).logits, variable(value).logits, rtol=0, atol=0)


@pytest.mark.parametrize("order", ["fixed", "variable"])
def test_progressive_dna_expansion_preserves_predictions_and_trains_only_new_segment(order, tmp_path):
    from genseed.model.blt import connect_dna
    from genseed.model.sequence import dna_sequence

    source = BLT(dna_sequence(), Config(width=16, patch_size=2, router_quota=2,
                                        memory="both"))
    core = connect_dna(source, 2, order, progressive=False).eval()
    expanded = connect_dna(core, 4, "variable").eval()
    tokens = torch.tensor([list(DOC.data)])
    with torch.no_grad():
        before, after = core(tokens).logits, expanded(tokens).logits
        torch.testing.assert_close(before, after, atol=2e-6, rtol=1e-6)
        assert torch.equal(before.argmax(-1), after.argmax(-1))
    frozen = {name: param.detach().clone() for name, param in expanded.named_parameters()
              if not param.requires_grad}
    trainer = Trainer(expanded)
    trainer.train([DOC], 3)
    assert any(gain.item() != 0 for gain in expanded.dna_growth_gains.values())
    assert expanded.blocks["dna2_context:0"].ff[1].weight.grad.abs().sum().item() > 0
    for name, value in frozen.items():
        torch.testing.assert_close(value, dict(expanded.named_parameters())[name], atol=0, rtol=0)
    expanded.eval()
    grown = connect_dna(expanded, 8, "fixed").eval()
    with torch.no_grad():
        before, after = expanded(tokens).logits, grown(tokens).logits
        torch.testing.assert_close(before, after, atol=2e-6, rtol=1e-6)
        assert torch.equal(before.argmax(-1), after.argmax(-1))
    assert not grown.dna_growth_gains["2"].requires_grad
    assert grown.dna_growth_gains["4"].requires_grad
    path = tmp_path / "progressive.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.dna_segments == ((2, order), (2, "variable"))
    assert trainer.train([DOC], 1) == restored.train([DOC], 1)
