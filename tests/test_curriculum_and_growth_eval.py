"""Tests for declarative curriculum sampling and Korean growth evaluation suite."""
from pathlib import Path

import pytest
import torch

from genseed.model.blt import BLT, Config
from genseed.data.curriculum import (
    apply_curriculum_stage,
    check_regression_gate,
    load_curriculum,
)
from genseed.eval.growth_eval import DEFAULT_SUITE_PATH, load_eval_suite, run_growth_eval
from genseed.model.sequence import default_sequence
from genseed.train.training import Document


def test_curriculum_manifest_sampling_and_regression_gate():
    manifest_path = Path("scripts/curriculum.default.json")
    manifest = load_curriculum(manifest_path)
    stage1 = manifest.stage("stage1_basic_language")
    docs = (
        [Document(f"동화 이야기 {i} 토끼가 뛰었다.", "tiny-ko-stories") for i in range(10)]
        + [Document(f"번역 동화 {i} 여우가 웃었다.", "tinystories-korean-translation") for i in range(10)]
        + [Document(f"백과 문서 {i} 지구는 태양 주위를 돈다.", "wiki") for i in range(10)]
        + [Document(f"문학 작품 {i} 밤하늘에 별이 빛났다.", "literature") for i in range(5)]
    )
    selected, stats = apply_curriculum_stage(docs, stage1, total_chunks=100, seed=7)
    assert len(selected) == 100
    assert stats["stage"] == "stage1_basic_language"
    # aihub-derived-story is absent, so remaining weights (0.35, 0.35, 0.20, 0.05 = 0.95) renormalize
    assert stats["source_ratios"]["wiki"] == pytest.approx(0.20 / 0.95, abs=0.02)
    assert stats["source_ratios"]["tiny-ko-stories"] == pytest.approx(0.35 / 0.95, abs=0.02)
    # Deterministic across repeated calls
    selected2, _ = apply_curriculum_stage(docs, stage1, total_chunks=100, seed=7)
    assert [d.text for d in selected] == [d.text for d in selected2]

    assert check_regression_gate(2.00, 2.04, 0.05) is True
    assert check_regression_gate(2.00, 2.06, 0.05) is False
    assert check_regression_gate(2.00, 2.50, None) is True


def test_korean_growth_eval_suite_runs_and_returns_all_categories():
    items = load_eval_suite(DEFAULT_SUITE_PATH)
    assert len(items) == 20
    categories = {item.category for item in items}
    assert categories == {
        "narrative_consistency",
        "fact_recall",
        "grounded_qa",
        "abstention",
        "fluency_repetition",
    }
    torch.manual_seed(7)
    model = BLT(default_sequence(4), Config(width=16, heads=4, kv_heads=2, memory="hash"))
    report = run_growth_eval(model, items[:5], generate_bytes=16)
    assert report["overall_expected_bpb"] > 0
    assert len(report["items"]) == 5
    for entry in report["items"]:
        assert entry["valid_utf8"] is True
        assert entry["expected_bpb"] > 0


def test_stage1_package_splits_long_documents_at_sentence_boundaries(tmp_path):
    import gzip
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location(
        "build_stage1_package", Path(__file__).resolve().parents[1] / "scripts" / "build_stage1_package.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sentence = "작은 마을의 토끼는 맑은 아침마다 숲속 길을 따라 걸으며 친구들과 이야기를 나누었습니다. "
    long_doc = sentence * 40  # > 4000 bytes
    assert len(long_doc.encode("utf-8")) > 2048
    manifest = mod.package_documents(
        {"wiki": [Document(long_doc, "wiki")]},
        {"original_validation": [Document("검증용 짧은 한국어 문장입니다. " * 6, "wiki")]},
        tmp_path / "pkg_sent",
        weights={"wiki": 1.0},
        target_mb=1.0,
        max_chunk_bytes=2048,
        seed=7,
    )
    assert manifest["train_chunks"] >= 2
    with gzip.open(tmp_path / "pkg_sent" / "train.jsonl.gz", "rt", encoding="utf-8") as stream:
        chunks = [json.loads(line)["text"] for line in stream if line.strip()]
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk.encode("utf-8")) <= 2048
        assert chunk.endswith(".")

