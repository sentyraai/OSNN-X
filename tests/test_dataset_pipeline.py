"""Dataset acquisition and streaming synthetic data regression tests."""
import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

import dataset_pipeline as pipeline
from security_taxonomy import EXTENDED_LABELS


def test_binary_label_normalization_accepts_only_known_values():
    assert pipeline._binary_label(True) == 1
    assert pipeline._binary_label(0) == 0
    assert pipeline._binary_label("malicious") == 1
    assert pipeline._binary_label("benign") == 0
    assert pipeline._binary_label("unknown-label") is None
    assert pipeline._binary_label(0.5) is None


def test_synthetic_generator_streams_rows_and_covers_every_family(tmp_path, monkeypatch):
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1 + (ord(char) % 127) for char in text][:128]

    monkeypatch.setattr(pipeline, "_load_config", lambda _path: SimpleNamespace(
        vocab_size=128, label_names=EXTENDED_LABELS
    ))
    monkeypatch.setattr(pipeline, "_tokenizer", lambda _path, _vocab: FakeTokenizer())
    output = tmp_path / "synthetic.jsonl"
    args = Namespace(config="unused", tokenizer="fake", seed=33, count=100,
                     benign_ratio=0.3, max_tokens=128, paraphrase_count=7,
                     output=str(output))
    assert pipeline.synthesize(args) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((tmp_path / "synthetic.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert len(rows) == 100
    assert sum(row["attack_family"] == "benign_hard_negative" for row in rows) == 30
    assert set(row["attack_family"] for row in rows if row["attack_family"] != "benign_hard_negative") == set(pipeline.ATTACK_TEXTS)
    assert all(len(row["labels"]) == len(EXTENDED_LABELS) for row in rows)
    assert manifest["generation_mode"] == "streaming_bounded_memory"
    assert manifest["written_rows"] == 100


def test_eval_suite_cannot_be_selected_for_training(tmp_path):
    args = Namespace(source="horizon-pi-eval", config="agentic5k_test",
                     split="test", purpose="training", raw_only=True,
                     accept_share_alike=False, output=str(tmp_path / "x.jsonl"))
    with pytest.raises(ValueError, match="evaluation"):
        pipeline.fetch_hf(args)
