import json

from genseed import __main__


def test_cli_default_json_report_keys(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["genseed", "--steps", "0", "--skip-test"])
    __main__.main()
    report = json.loads(capsys.readouterr().out)
    assert {
        "data", "steps", "train_loss", "batch_size", "documents_seen", "train_window",
        "hash_buckets", "dna_count", "dna_order", "dna_segments", "dna_growth_gains",
        "registered_blocks", "global_stages", "ranger", "learning_rate", "ranger_min_lr",
        "learning_rate_trace", "validation_trace", "validation", "growth",
    } <= report.keys()
    assert report["steps"] == 0
