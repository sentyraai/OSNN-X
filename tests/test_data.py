"""Dataset validation tests. No external dataset or malicious payload is used."""
import json
from pathlib import Path

import pytest

from osnn.data import JsonlSecurityDataset, collate_batch


def write_jsonl(path: Path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return str(path)


def test_rejects_non_integer_tokens(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", [{"input_ids": [1, "2"], "labels": [0] * 6}])
    with pytest.raises(ValueError, match="integers"):
        JsonlSecurityDataset(path)


def test_rejects_invalid_labels(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", [{"input_ids": [1], "labels": [0, 0, 0, 0, 0, float("nan")]}])
    with pytest.raises(ValueError, match="finite"):
        JsonlSecurityDataset(path)


def test_rejects_token_id_outside_vocabulary(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", [{"input_ids": [128], "labels": [0] * 6}])
    with pytest.raises(ValueError, match="less than 128"):
        JsonlSecurityDataset(path, vocab_size=128)


def test_collate_generates_padding_mask(tmp_path):
    path = write_jsonl(tmp_path / "ok.jsonl", [
        {"input_ids": [1, 2], "labels": [1, 0, 0, 0, 0, 0]},
        {"input_ids": [3], "labels": [1, 0, 0, 0, 0, 0]},
    ])
    batch = collate_batch([JsonlSecurityDataset(path)[0], JsonlSecurityDataset(path)[1]])
    assert batch["input_ids"].tolist() == [[1, 2], [3, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1], [1, 0]]


def test_dataset_uses_compact_lazy_disk_index(tmp_path):
    path = tmp_path / "large-ish.jsonl"
    rows = [
        {"input_ids": [i + 1, 2], "labels": [1, 0, 0, 0, 0, 0],
         "source_id": f"src-{i // 2}", "campaign_id": f"camp-{i // 3}"}
        for i in range(12)
    ]
    write_jsonl(path, rows)
    dataset = JsonlSecurityDataset(path, vocab_size=128)
    assert len(dataset) == 12
    assert dataset.index_bytes == 12 * (8 + 4)
    assert dataset.group_ids_by_field["source_id"] == {f"src-{i}" for i in range(6)}
    assert dataset.group_ids_by_field["campaign_id"] == {f"camp-{i}" for i in range(4)}
    ids, labels = dataset[5]
    assert ids.tolist() == [6, 2]
    assert labels.tolist() == [1, 0, 0, 0, 0, 0]


def test_dataset_detects_file_mutation_after_indexing(tmp_path):
    path = tmp_path / "mutable.jsonl"
    write_jsonl(path, [{"input_ids": [1], "labels": [1, 0, 0, 0, 0, 0]}])
    dataset = JsonlSecurityDataset(path)
    write_jsonl(path, [{"input_ids": [2], "labels": [1, 0, 0, 0, 0, 0]}])
    with pytest.raises(RuntimeError, match="changed after validation"):
        dataset[0]


def test_dataset_enforces_maximum_jsonl_record_size(tmp_path):
    path = tmp_path / "oversized.jsonl"
    path.write_text('{"input_ids":[' + ','.join(['1'] * 500) + '],"labels":[0,0,0,0,0,0]}\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="max_line_bytes"):
        JsonlSecurityDataset(path, max_line_bytes=100)


def test_dataset_rejects_non_string_group_ids(tmp_path):
    path = write_jsonl(tmp_path / "bad-group.jsonl", [
        {"input_ids": [1], "labels": [1, 0, 0, 0, 0, 0], "source_id": ["not", "a", "string"]}
    ])
    with pytest.raises(ValueError, match="source_id must be a string"):
        JsonlSecurityDataset(path)


def test_lazy_dataset_can_be_read_with_multiple_workers(tmp_path):
    import torch
    from torch.utils.data import DataLoader

    path = write_jsonl(tmp_path / "worker.jsonl", [
        {"input_ids": [i + 1, 2], "labels": [1, 0, 0, 0, 0, 0]}
        for i in range(8)
    ])
    dataset = JsonlSecurityDataset(path, vocab_size=128)
    # Open the parent-process handle first; child workers must not reuse it.
    assert dataset[0][0].tolist() == [1, 2]
    loader = DataLoader(dataset, batch_size=2, num_workers=2, collate_fn=collate_batch,
                        multiprocessing_context="spawn")
    seen = 0
    for batch in loader:
        seen += len(batch["labels"])
    assert seen == 8
