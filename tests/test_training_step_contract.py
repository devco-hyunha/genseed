from collections import defaultdict

import pytest
import torch

from genseed.train.training import Document, Trainer

torch.set_num_threads(1)
DOC = Document("abcabcabcabcabcabcabcabc", "test")

EXPECTED_GRAD_NORMS = {
    "embedding": 0.039035264402627945,
    "encoder": 0.9443430155515671,
    "hash_tables.3": 0.04333952069282532,
    "hash_tables.4": 0.031226465478539467,
    "hash_tables.5": 0.029898663982748985,
    "hash_tables.6": 0.03487149253487587,
    "hash_tables.7": 0.026308827102184296,
    "hash_tables.8": 0.024917123839259148,
    "blocks.context:0": 0.33046899642795324,
    "blocks.context:1": 0.23983066389337182,
    "blocks.assist": 0.18261871743015945,
    "blocks.finish": 0.1857412001118064,
    "routers.assist": 0.012545396108180285,
    "decoder": 0.4047814607620239,
    "output": 0.6028226986527443,
}

EXPECTED_DELTA_NORMS = {
    "embedding": 0.020872661843895912,
    "encoder": 0.09513809345662594,
    "hash_tables.3": 0.012060128152370453,
    "hash_tables.4": 0.02083100751042366,
    "hash_tables.5": 0.02082214131951332,
    "hash_tables.6": 0.01203228160738945,
    "hash_tables.7": 0.020823726430535316,
    "hash_tables.8": 0.020819544792175293,
    "blocks.context:0": 0.3726814854890108,
    "blocks.context:1": 0.3724089749157429,
    "blocks.assist": 0.37262253649532795,
    "blocks.finish": 0.37266239058226347,
    "routers.assist": 0.01502279657870531,
    "decoder": 0.16008690372109413,
    "output": 0.26400281116366386,
}

EXPECTED_SAMPLES = {
    "embedding.weight": (
        [-0.007015113718807697, 0.007573713548481464, 0.00685799028724432, 0.00108420685864985],
        [0.0029750466346740723, -0.0029976963996887207, -0.0030280351638793945, -0.0029856860637664795],
    ),
    "encoder.weight": (
        [0.04680083692073822, 0.04097439721226692, -0.020514728501439095, -0.021881505846977234],
        [-0.003003232181072235, -0.0029961764812469482, 0.0030038803815841675, 0.003002256155014038],
    ),
    "blocks.assist.ff.1.weight": (
        [-0.001306549645960331, 0.0006336197257041931, 0.0014128575567156076, -0.002253230195492506],
        [0.0029969215393066406, -0.0029939264059066772, -0.0029929429292678833, 0.0030009355396032333],
    ),
    "output.1.bias": (
        [0.000794554187450558, 0.0007354402332566679, 0.0008373825694434345, 0.0008687006775289774],
        [-0.003001689910888672, -0.003002248704433441, -0.0030042678117752075, -0.0029949545860290527],
    ),
}


def group_name(name):
    if name.startswith(("blocks.", "hash_tables.", "routers.")):
        return ".".join(name.split(".")[:2])
    return name.split(".")[0]


def test_fixed_seed_training_step_contract(model):
    network = model()
    trainer = Trainer(network)
    before = {name: parameter.detach().clone() for name, parameter in network.named_parameters()}
    rows = []
    losses = trainer.train([DOC], 1, step_callback=rows.append)
    assert losses == [pytest.approx(5.432811260223389, rel=1e-5, abs=1e-6)]
    assert len(rows) == 1
    assert rows[0]["step"] == 1
    assert rows[0]["documents_seen"] == 1
    assert rows[0]["target_bytes"] == 23
    assert rows[0]["lr_used"] == 0.003
    assert rows[0]["grad_norm_before_clip"] == pytest.approx(4.973718643188477, rel=1e-5, abs=1e-6)
    assert trainer.step == 1
    assert trainer.documents_seen == 1
    assert trainer.current_lr == pytest.approx(0.003)
    grad_norms = defaultdict(float)
    delta_norms = defaultdict(float)
    parameters = dict(network.named_parameters())
    for name, parameter in parameters.items():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        delta = parameter.detach() - before[name]
        assert torch.isfinite(delta).all()
        group = group_name(name)
        grad_norms[group] += parameter.grad.norm().item()
        delta_norms[group] += delta.norm().item()
    assert set(grad_norms) == set(EXPECTED_GRAD_NORMS)
    assert set(delta_norms) == set(EXPECTED_DELTA_NORMS)
    for group, value in EXPECTED_GRAD_NORMS.items():
        assert grad_norms[group] == pytest.approx(value, rel=1e-5, abs=1e-7)
    for group, value in EXPECTED_DELTA_NORMS.items():
        assert delta_norms[group] == pytest.approx(value, rel=1e-5, abs=1e-7)
    assert sum(grad_norms.values()) == pytest.approx(3.1327495069708675, rel=1e-5, abs=1e-7)
    assert sum(delta_norms.values()) == pytest.approx(2.1528874840587378, rel=1e-5, abs=1e-7)
    for name, (expected_grad, expected_delta) in EXPECTED_SAMPLES.items():
        parameter = parameters[name]
        delta = parameter.detach() - before[name]
        if name == "embedding.weight":
            actual_grad = parameter.grad[97, :4]
            actual_delta = delta[97, :4]
        else:
            actual_grad = parameter.grad.flatten()[:4]
            actual_delta = delta.flatten()[:4]
        torch.testing.assert_close(actual_grad, torch.tensor(expected_grad), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_delta, torch.tensor(expected_delta), rtol=1e-5, atol=1e-6)
