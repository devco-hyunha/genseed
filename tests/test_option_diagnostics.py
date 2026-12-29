import torch

from genseed.model.blt import BLT, Config
from genseed.eval.diagnostics import capture_diagnostics, gradient_report
from genseed.model.sequence import block_sequence
from genseed.train.training import Document, evaluate


def test_option_diagnostics_and_gradient_groups():
    torch.set_num_threads(1)
    model = BLT(block_sequence(4, 6), Config(width=8, heads=2, max_blocks=6,
                stage_routing=True, block_quantization="ternary_median",
                block_recurrence="rg_lru", memory="none"))
    tokens = torch.tensor([list(b"abcabcabcabc")])
    model.eval()
    with torch.no_grad():
        expected = model(tokens).logits
    with capture_diagnostics(model) as diag:
        actual = model(tokens).logits
        report = diag.report()
    torch.testing.assert_close(expected, actual)
    assert report["patches"]["documents"] == 1
    assert report["recurrent_calls"]
    assert any("retention" in name for name in report["moments"])
    assert any("zero" in row for row in report["weights"].values())
    assert model.diagnostics is None
    model.train()
    model(tokens).logits.square().mean().backward()
    assert any(k.startswith("blocks.") and v["norm_after_clip"] > 0
               for k, v in gradient_report(model).items())
