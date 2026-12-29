import pytest
import torch

torch.set_num_threads(1)

MODEL_STATE = (
    ("embedding.weight", (256, 16)),
    ("encoder.weight", (16, 16, 3)),
    ("encoder.bias", (16,)),
    ("hash_tables.3.weight", (128, 16)),
    ("hash_tables.4.weight", (128, 16)),
    ("hash_tables.5.weight", (128, 16)),
    ("hash_tables.6.weight", (128, 16)),
    ("hash_tables.7.weight", (128, 16)),
    ("hash_tables.8.weight", (128, 16)),
    ("blocks.context:0.attention.in_proj_weight", (48, 16)),
    ("blocks.context:0.attention.in_proj_bias", (48,)),
    ("blocks.context:0.attention.out_proj.weight", (16, 16)),
    ("blocks.context:0.attention.out_proj.bias", (16,)),
    ("blocks.context:0.norm.weight", (16,)),
    ("blocks.context:0.norm.bias", (16,)),
    ("blocks.context:0.ff.0.weight", (16,)),
    ("blocks.context:0.ff.0.bias", (16,)),
    ("blocks.context:0.ff.1.weight", (32, 16)),
    ("blocks.context:0.ff.1.bias", (32,)),
    ("blocks.context:0.ff.3.weight", (16, 32)),
    ("blocks.context:0.ff.3.bias", (16,)),
    ("blocks.context:1.attention.in_proj_weight", (48, 16)),
    ("blocks.context:1.attention.in_proj_bias", (48,)),
    ("blocks.context:1.attention.out_proj.weight", (16, 16)),
    ("blocks.context:1.attention.out_proj.bias", (16,)),
    ("blocks.context:1.norm.weight", (16,)),
    ("blocks.context:1.norm.bias", (16,)),
    ("blocks.context:1.ff.0.weight", (16,)),
    ("blocks.context:1.ff.0.bias", (16,)),
    ("blocks.context:1.ff.1.weight", (32, 16)),
    ("blocks.context:1.ff.1.bias", (32,)),
    ("blocks.context:1.ff.3.weight", (16, 32)),
    ("blocks.context:1.ff.3.bias", (16,)),
    ("blocks.assist.attention.in_proj_weight", (48, 16)),
    ("blocks.assist.attention.in_proj_bias", (48,)),
    ("blocks.assist.attention.out_proj.weight", (16, 16)),
    ("blocks.assist.attention.out_proj.bias", (16,)),
    ("blocks.assist.norm.weight", (16,)),
    ("blocks.assist.norm.bias", (16,)),
    ("blocks.assist.ff.0.weight", (16,)),
    ("blocks.assist.ff.0.bias", (16,)),
    ("blocks.assist.ff.1.weight", (32, 16)),
    ("blocks.assist.ff.1.bias", (32,)),
    ("blocks.assist.ff.3.weight", (16, 32)),
    ("blocks.assist.ff.3.bias", (16,)),
    ("blocks.finish.attention.in_proj_weight", (48, 16)),
    ("blocks.finish.attention.in_proj_bias", (48,)),
    ("blocks.finish.attention.out_proj.weight", (16, 16)),
    ("blocks.finish.attention.out_proj.bias", (16,)),
    ("blocks.finish.norm.weight", (16,)),
    ("blocks.finish.norm.bias", (16,)),
    ("blocks.finish.ff.0.weight", (16,)),
    ("blocks.finish.ff.0.bias", (16,)),
    ("blocks.finish.ff.1.weight", (32, 16)),
    ("blocks.finish.ff.1.bias", (32,)),
    ("blocks.finish.ff.3.weight", (16, 32)),
    ("blocks.finish.ff.3.bias", (16,)),
    ("routers.assist.weight", (1, 16)),
    ("routers.assist.bias", (1,)),
    ("decoder.in_proj_weight", (48, 16)),
    ("decoder.in_proj_bias", (48,)),
    ("decoder.out_proj.weight", (16, 16)),
    ("decoder.out_proj.bias", (16,)),
    ("output.0.weight", (16,)),
    ("output.0.bias", (16,)),
    ("output.1.weight", (256, 16)),
    ("output.1.bias", (256,)),
)


def test_representative_state_dict_keys_shapes_and_order(model):
    network = model()
    state = network.state_dict()
    assert tuple((name, tuple(value.shape)) for name, value in state.items()) == MODEL_STATE
    assert all(value.dtype == torch.float32 for value in state.values())
    assert sum(parameter.numel() for parameter in network.parameters()) == 31553
    assert sum(value.numel() * value.element_size() for value in state.values()) == 126212


def test_fixed_seed_forward_logits(model):
    network = model().eval()
    tokens = torch.tensor([list(b"abcabcabcabc")])
    with torch.no_grad():
        result = network(tokens)
    logits = result.logits
    assert logits.shape == (1, 12, 256)
    assert logits.sum().item() == pytest.approx(-64.40325164794922, rel=1e-5, abs=1e-6)
    assert logits.mean().item() == pytest.approx(-0.020964600145816803, rel=1e-5, abs=1e-6)
    assert logits.std().item() == pytest.approx(0.5835453867912292, rel=1e-5, abs=1e-6)
    assert logits.norm().item() == pytest.approx(32.35897445678711, rel=1e-5, abs=1e-6)
    assert logits.argmax(-1).tolist() == [[97, 163, 196, 7, 199, 117, 172, 117, 152, 41, 117, 152]]
    rows = torch.tensor([0, 1, 2, 5, 11])
    columns = torch.tensor([0, 1, 2, 100, 255])
    expected = torch.tensor([
        [0.21877479553222656, 0.06070766970515251, -0.6710795164108276,
         -1.2479000091552734, -1.05222749710083],
        [0.5941770076751709, 0.5427964925765991, 1.0116057395935059,
         -0.02941019833087921, 0.03562349081039429],
        [0.2557166814804077, 0.8759472370147705, 0.7404175400733948,
         -0.19587188959121704, -0.05109561234712601],
        [-0.06144595146179199, 0.12053665518760681, 0.1785700023174286,
         -0.2591615915298462, -0.6812481880187988],
        [-0.07874125242233276, 0.44617190957069397, 0.03451652079820633,
         0.4150415360927582, 0.22041606903076172],
    ])
    torch.testing.assert_close(logits[0].index_select(0, rows)[:, columns], expected,
                               rtol=1e-5, atol=1e-6)
    assert result.uses == {"context:0": 3, "context:1": 3, "assist": 3, "finish": 3}
    assert result.patches == 3
    assert result.memory == []
    assert result.dna_routes == (3,)
    with torch.no_grad():
        prefix = network(tokens[:, :7]).logits
    torch.testing.assert_close(prefix, logits[:, :7], rtol=1e-5, atol=2e-6)
