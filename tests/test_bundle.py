import pytest
import torch

from genseed.model.blt import BLT, Config
from genseed.inference.checkpoint import save
from genseed.train.training import Document, Trainer


DOC = Document("abcabcabcabcabcabcabcabc", "test")


def test_bundle_selects_only_needed_weights_and_preserves_outputs(tmp_path):
    from genseed.model.blt import connect_dna
    from genseed.bundle import export_bundle, load_bundle
    from genseed.model.sequence import dna_sequence

    base = BLT(dna_sequence(), Config(width=16, patch_size=2, router_quota=2, memory="both")).eval()
    expanded = connect_dna(base, 2, "fixed").eval()
    with torch.no_grad():
        expanded.dna_growth_gains["1"].fill_(0.1)
    checkpoint = tmp_path / "grown.pt"
    save(checkpoint, Trainer(expanded), "demo")
    directory = tmp_path / "bundle"
    manifest = export_bundle(checkpoint, directory)
    core, full = (level["weight_bytes"] for level in manifest["levels"])
    assert full > core
    addon = directory / "dna-2.pt"
    hidden = addon.rename(tmp_path / "detached.pt")
    smaller, stats = load_bundle(directory, max_weight_bytes=core)
    assert stats["loaded_files"] == ["core.pt"]
    with pytest.raises(ValueError, match="core alone"):
        load_bundle(directory, max_weight_bytes=core - 1)
    with pytest.raises(ValueError, match="exceeds"):
        load_bundle(directory, dna_count=2, max_weight_bytes=core)
    hidden.rename(addon)
    larger, stats = load_bundle(directory, max_weight_bytes=full)
    assert stats["loaded_files"] == ["core.pt", "dna-2.pt"]
    value = torch.tensor([list(DOC.data)])
    with torch.no_grad():
        torch.testing.assert_close(base(value).logits, smaller(value).logits)
        torch.testing.assert_close(expanded(value).logits, larger(value).logits)
    addon.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="integrity"):
        load_bundle(directory, dna_count=2)


def test_bundle_manifest_bytes_and_partial_load_outputs(tmp_path):
    from genseed.model.blt import connect_dna
    from genseed.bundle import export_bundle, file_digest, load_bundle
    from genseed.model.sequence import dna_sequence

    torch.manual_seed(7)
    base = BLT(dna_sequence(), Config(width=16, patch_size=2, router_quota=2, memory="both")).eval()
    expanded = connect_dna(base, 2, "fixed").eval()
    with torch.no_grad():
        expanded.dna_growth_gains["1"].fill_(0.1)
    checkpoint = tmp_path / "grown.pt"
    save(checkpoint, Trainer(expanded), "demo")
    directory = tmp_path / "bundle"
    manifest = export_bundle(checkpoint, directory)
    assert list(manifest) == ["version", "sequence", "levels"]
    assert manifest["version"] == 1
    assert manifest["sequence"] == expanded.sequence.to_dict()
    assert [sorted(path.name for path in directory.iterdir())] == [
        ["bundle.json", "core.pt", "dna-2.pt"]
    ]
    levels = manifest["levels"]
    assert len(levels) == 2
    for level in levels:
        assert list(level) == ["dna_count", "config", "file", "sha256", "shard_bytes", "weight_bytes"]
        assert len(level["config"]) == 42
        assert len(level["sha256"]) == 64
        assert level["sha256"] == file_digest(directory / level["file"])
    assert [(level["dna_count"], level["file"], level["shard_bytes"], level["weight_bytes"])
            for level in levels] == [
        (1, "core.pt", 144548, 144548),
        (2, "dna-2.pt", 53992, 198540),
    ]
    assert levels[0]["config"]["dna_segments"] == ()
    assert levels[1]["config"]["dna_segments"] == ((1, "fixed"), (1, "fixed"))
    for kwargs, expected_stats, expected_file_count in [
        ({}, {"dna_count": 1, "weight_bytes": 144548, "loaded_files": ["core.pt"]}, 107),
        ({"dna_count": 1}, {"dna_count": 1, "weight_bytes": 144548,
                            "loaded_files": ["core.pt"]}, 107),
        ({"max_weight_bytes": 144548}, {"dna_count": 1, "weight_bytes": 144548,
                                        "loaded_files": ["core.pt"]}, 107),
        ({"dna_count": 2}, {"dna_count": 2, "weight_bytes": 198540,
                            "loaded_files": ["core.pt", "dna-2.pt"]}, 198),
        ({"max_weight_bytes": 198540}, {"dna_count": 2, "weight_bytes": 198540,
                                        "loaded_files": ["core.pt", "dna-2.pt"]}, 198),
    ]:
        loaded, stats = load_bundle(directory, **kwargs)
        assert stats == expected_stats
        assert len(loaded.state_dict()) == expected_file_count
    core, core_stats = load_bundle(directory, dna_count=1)
    full, full_stats = load_bundle(directory, dna_count=2)
    assert core_stats["loaded_files"] == ["core.pt"]
    assert full_stats["loaded_files"] == ["core.pt", "dna-2.pt"]
    value = torch.tensor([list(DOC.data)])
    with torch.no_grad():
        core_output = core(value).logits
        full_output = full(value).logits
        assert torch.equal(core_output, base(value).logits)
        assert torch.equal(full_output, expanded(value).logits)
    assert core_output.sum().item() == pytest.approx(5.072265625, rel=1e-5, abs=1e-6)
    assert full_output.sum().item() == pytest.approx(13.544570922851562, rel=1e-5, abs=1e-6)
    core_raw = torch.load(directory / "core.pt", map_location="cpu", weights_only=True)
    addon_raw = torch.load(directory / "dna-2.pt", map_location="cpu", weights_only=True)
    assert len(core_raw) == 107
    assert next(iter(core_raw)) == "embedding.weight"
    assert list(core_raw)[-1] == "output.1.bias"
    assert len(addon_raw) == 91
    assert next(iter(addon_raw)) == "blocks.dna1_context:0.attention.in_proj_weight"
    assert list(addon_raw)[-1] == "dna_growth_gains.1"
