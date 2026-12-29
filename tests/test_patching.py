from dataclasses import replace

import pytest
import torch

from genseed.model.blt import BLT, patch_ends
from genseed.patching.patching import patch_ends as patch_ends_impl
from genseed.inference.checkpoint import load_for_generation, save
from genseed.patching.predictive_patching import fit_model_patching
from genseed.train.training import Document, Trainer


DOC = Document("abcabcabcabcabcabcabcabc", "test")


def test_blt_patch_compatibility_import():
    assert patch_ends is patch_ends_impl


def test_predictive_patching_is_causal_and_checkpointed(tmp_path, model):
    network = model(patching="predicted", predictive_threshold=2.0).eval()
    fit_model_patching(network, [DOC, Document("abcabcabxyzxyz", "test")])
    prefix = torch.tensor([list(b"abcabcabcabc")])
    extended = torch.tensor([list(b"abcabcabcabcXYZXYZ")])
    torch.testing.assert_close(network(prefix).logits, network(extended).logits[:, :12],
                               atol=1e-6, rtol=1e-5)
    path = tmp_path / "predicted.pt"
    save(path, Trainer(network), "test")
    restored = load_for_generation(path)
    torch.testing.assert_close(network.predictive_entropy, restored.predictive_entropy)
    torch.testing.assert_close(network(prefix).logits, restored(prefix).logits)


@pytest.mark.parametrize("patching", ["fixed", "entropy"])
def test_causal_and_independent_rows(patching, model):
    network = model(memory="both", patching=patching).eval()
    source = torch.tensor([list(b"abcabcabcabc!!"), list(b"xxxxxxxxxxxxxx")])
    altered = source.clone()
    altered[0, 9:] = 200
    altered[1] = 15
    logits = network(source).logits
    torch.testing.assert_close(logits[0, :9], network(altered).logits[0, :9], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logits[0, :9], network(source[:1, :9]).logits[0], atol=1e-6, rtol=1e-5)


def test_patch_position_encoding_starts_unchanged_and_stays_causal(model):
    original = model(memory="hash")
    positioned = BLT(original.sequence, replace(original.config, patch_positions=True))
    assert positioned.load_state_dict(original.state_dict(), strict=False).missing_keys == [
        "patch_position_gain"
    ]
    row = torch.tensor([list(DOC.data)])
    torch.testing.assert_close(positioned(row).logits, original(row).logits, rtol=0, atol=0)
    Trainer(positioned).train([DOC], 1)
    assert positioned.patch_position_gain.item() != 0
    changed = row.clone()
    changed[:, 12:] = 120
    positioned.eval()
    torch.testing.assert_close(positioned(row).logits[:, :12], positioned(changed).logits[:, :12])
