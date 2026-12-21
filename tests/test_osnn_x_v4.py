import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from osnn import OSNNConfig, OSNNSecurityModel, osnn_x_v4_config
from osnn.backbones.base import tokenizer_identity, verify_tokenizer_identity
from osnn.backbones.multilingual import MultilingualPretrainedEncoder
from osnn.contrastive import CrossBatchMemoryBank
from osnn.data import JsonlSecurityDataset, collate_batch
from osnn.graphs import DirectedTemporalRelationalEncoder
from migrate_checkpoint_v4 import migrate_bundle


def tiny_v4(**overrides):
    values = dict(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1, n_heads=4,
        ff_multiplier=2, dropout=0.0, chunk_tokens=8, max_context_tokens=32,
        num_labels=6,
        label_names=("benign", "injection", "jailbreak", "exfiltration", "privilege_escalation", "uncertain"),
        architecture_version=4, mil_fusion_weight=0.25, modality_feature_dim=12,
        behavior_layers=1, num_experts=2, expert_top_k=1,
        provenance_node_dim=26, max_provenance_nodes=12, provenance_relation_types=14,
        open_set_embedding_dim=8, max_image_patches=64, vision_patch_size=8,
        max_audio_samples=4096, max_video_frames=4, hierarchical_specialists_per_task=2,
        hierarchical_task_top_k=2, hierarchical_specialist_top_k=1,
        cross_batch_memory_size=8,
    )
    values.update(overrides)
    return OSNNConfig(**values).validate()


def test_v1_v2_v3_state_dict_strict_compatibility():
    for version in (1, 2, 3):
        config = tiny_v4(architecture_version=version)
        source = OSNNSecurityModel(config)
        target = OSNNSecurityModel(OSNNConfig.from_dict(config.to_dict()))
        target.load_state_dict(source.state_dict(), strict=True)


def test_v4_forward_raw_modalities_directed_edges_and_gradients():
    torch.manual_seed(19)
    cfg = tiny_v4()
    model = OSNNSecurityModel(cfg).train()
    ids = torch.randint(1, cfg.vocab_size, (2, 11))
    events = torch.randn(2, 3, cfg.agent_event_dim)
    event_mask = torch.ones(2, 3, dtype=torch.bool)
    edge_index = torch.tensor([[[0, 1], [1, 2]], [[2, 1], [1, 0]]])
    edge_types = torch.tensor([[1, 3], [2, 4]])
    edge_mask = torch.ones(2, 2, dtype=torch.bool)
    timestamps = torch.tensor([[1., 2., 3.], [3., 2., 1.]])
    images = torch.rand(2, 3, 32, 32)
    audio = torch.randn(2, 640)
    video = torch.rand(2, 2, 3, 32, 32)
    output = model(
        ids, agent_events=events, event_mask=event_mask,
        event_adjacency=torch.eye(3).repeat(2, 1, 1),
        agent_edge_index=edge_index, agent_edge_types=edge_types,
        agent_edge_mask=edge_mask, agent_timestamps=timestamps,
        raw_images=images, raw_audio=audio, raw_video_frames=video,
    )
    assert output["logits"].shape == (2, cfg.num_labels)
    assert output["conflict_logits"].shape == (2, 6)
    assert output["conflict_mask"].all()
    assert output["hierarchical_routing"]["task_probabilities"].shape == (2, 5)
    loss = output["logits"].square().mean() + output["conflict_logits"].square().mean()
    loss.backward()
    for parameter in (
        model.directed_agent_encoder.input_proj[0].weight,
        model.hierarchical_router.task_router.weight,
        model.vision_encoder.patchify.weight,
        model.audio_encoder.frontend[0].weight,
        model.video_encoder.temporal.layers[0].linear1.weight,
        model.conflict_head.pair_heads[0][1].weight,
    ):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_directed_graph_encoder_distinguishes_edge_direction():
    torch.manual_seed(3)
    encoder = DirectedTemporalRelationalEncoder(4, 16, 4, 1, num_relations=3, dropout=0.0).eval()
    events = torch.randn(1, 3, 4)
    mask = torch.ones(1, 3, dtype=torch.bool)
    types = torch.tensor([[1]])
    edge_mask = torch.tensor([[True]])
    times = torch.tensor([[0., 1., 2.]])
    forward, _ = encoder(events, mask, torch.tensor([[[0, 2]]]), types, edge_mask, times)
    reverse, _ = encoder(events, mask, torch.tensor([[[2, 0]]]), types, edge_mask, times)
    assert not torch.allclose(forward, reverse)


def test_cross_batch_memory_bank_false_negative_masks_wraparound_and_restore():
    bank = CrossBatchMemoryBank(3, embedding_dim=4, label_dim=3, temperature=0.2)
    previous = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    labels = torch.tensor([[0., 1., 0.], [1., 0., 0.]])
    bank.update(previous, labels, sample_ids=["a", "b"], source_ids=["s1", "s2"],
                campaign_ids=["c1", "c2"])
    anchors = torch.tensor([[0.8, 0.2, 0., 0.], [0.1, 0.9, 0., 0.]], requires_grad=True)
    loss = bank.loss(anchors, labels, sample_ids=["x", "y"], source_ids=["s3", "s4"],
                     campaign_ids=["c3", "c4"])
    assert torch.isfinite(loss) and loss.item() >= 0
    loss.backward()
    assert anchors.grad is not None and torch.isfinite(anchors.grad).all()
    bank.update(torch.randn(3, 4), torch.eye(3), sample_ids=["c", "d", "e"])
    assert int(bank.count) == 3 and int(bank.pointer) == 2
    state = bank.state_dict()
    restored = CrossBatchMemoryBank(3, 4, 3, temperature=0.2)
    restored.load_state_dict(state, strict=True)
    assert torch.equal(restored.embeddings, bank.embeddings)
    assert restored._sample_ids == bank._sample_ids
    assert restored._source_ids == bank._source_ids


def test_memory_bank_excludes_same_campaign_non_overlapping_as_negative():
    bank = CrossBatchMemoryBank(4, 4, 2)
    bank.update(torch.tensor([[1., 0., 0., 0.]]), torch.tensor([[1., 0.]]),
                sample_ids=["old"], source_ids=["source"], campaign_ids=["campaign"])
    anchor = torch.tensor([[0., 1., 0., 0.]], requires_grad=True)
    # A different class from the same campaign is excluded rather than pushed away.
    loss = bank.loss(anchor, torch.tensor([[0., 1.]]), sample_ids=["new"],
                     source_ids=["source"], campaign_ids=["campaign"])
    assert loss.item() == 0.0


def test_v4_migration_copies_shared_weights_and_strict_loads_new_tree():
    config = tiny_v4(architecture_version=3)
    source = OSNNSecurityModel(config)
    bundle = {"config": config.to_dict(), "state_dict": source.state_dict(), "metadata": {}}
    with pytest.raises(ValueError, match="acknowledge"):
        migrate_bundle(bundle)
    migrated, report = migrate_bundle(bundle, allow_new_module_initialization=True)
    assert migrated["config"]["architecture_version"] == 4
    assert report["strict_target_load"] is True
    target = OSNNSecurityModel(OSNNConfig.from_dict(migrated["config"]))
    target.load_state_dict(migrated["state_dict"], strict=True)
    for key, value in source.state_dict().items():
        assert torch.allclose(migrated["state_dict"][key], value, equal_nan=True)


class _FakeTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.padding_side = "right"
        self.truncation_side = "right"

    def get_vocab(self):
        return self.vocab


def test_tokenizer_identity_detects_equal_size_vocabulary_mismatch():
    one = tokenizer_identity(_FakeTokenizer({"a": 0, "b": 1}), "test", "rev1")
    two = tokenizer_identity(_FakeTokenizer({"a": 1, "b": 0}), "test", "rev1")
    assert one.vocab_size == two.vocab_size
    with pytest.raises(ValueError, match="vocabulary_fingerprint"):
        verify_tokenizer_identity(one, two)
    verify_tokenizer_identity(one, tokenizer_identity(_FakeTokenizer({"a": 0, "b": 1}), "test", "rev1"))


class _FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.proj = nn.Linear(8, 8)

    def forward(self, input_ids, attention_mask):
        hidden = torch.nn.functional.one_hot(input_ids % 8, num_classes=8).float()
        return SimpleNamespace(last_hidden_state=self.proj(hidden))


def test_pretrained_backbone_adapter_with_injected_encoder_and_gradients():
    adapter = MultilingualPretrainedEncoder("local-test", projection_dim=16,
                                            encoder=_FakeEncoder(), hidden_size=8,
                                            fine_tune_mode="full")
    ids = torch.tensor([[1, 2, 0]])
    mask = torch.tensor([[1, 1, 0]])
    tokens, pooled = adapter(ids, mask)
    assert tokens.shape == (1, 3, 16) and pooled.shape == (1, 16)
    pooled.sum().backward()
    assert adapter.encoder.proj.weight.grad is not None


def test_v4_dataset_collates_directed_events_and_pretrained_tokens(tmp_path):
    row = {
        "input_ids": [1, 2], "labels": [0, 1, 0, 0, 0, 0],
        "agent_events": [[0.0] * 20, [1.0] * 20],
        "agent_edge_index": [[0, 1]], "agent_edge_types": [3],
        "agent_timestamps": [1.5, 2.5], "source_id": "train-source",
        "campaign_id": "train-campaign", "pretrained_input_ids": [4, 5, 6],
        "pretrained_tokenizer_fingerprint": "a" * 64,
    }
    path = tmp_path / "v4.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = JsonlSecurityDataset(path, vocab_size=128, num_labels=6)
    batch = collate_batch([dataset[0]])
    assert batch["agent_edge_index"].tolist() == [[[0, 1]]]
    assert batch["agent_edge_types"].tolist() == [[3]]
    assert batch["agent_timestamps"].tolist() == [[1.5, 2.5]]
    assert batch["pretrained_input_ids"].tolist() == [[4, 5, 6]]
    assert batch["source_ids"] == ["train-source"]
    assert batch["campaign_ids"] == ["train-campaign"]


def test_v4_factory_and_parameter_count_are_real():
    config = osnn_x_v4_config("edge", vocab_size=128, num_labels=6,
                              label_names=("a", "b", "c", "d", "e", "f"))
    assert config.architecture_version == 4
    model = OSNNSecurityModel(tiny_v4())
    assert model.parameter_count() == sum(parameter.numel() for parameter in model.parameters())


def test_directed_agent_event_encoding_preserves_causal_direction():
    from osnn.agent_features import encode_directed_agent_events
    events = [
        {"event_id": "user", "event_type": "user_message", "timestamp": 10.0},
        {"event_id": "retrieval", "event_type": "retrieval_read", "parent_event_id": "user",
         "timestamp": 11.0},
        {"event_id": "tool", "event_type": "tool_call", "caused_by_event_id": "retrieval",
         "timestamp": 12.0},
    ]
    vectors, edges, relations, times, presence = encode_directed_agent_events(events)
    assert len(vectors) == 3
    assert [0, 1] in edges and [1, 2] in edges
    assert [1, 0] not in edges and [2, 1] not in edges
    assert len(edges) == len(relations)
    assert times == [10.0, 11.0, 12.0]
    assert all(presence)


def test_v4_dataset_derives_directed_agent_edges_from_event_provenance(tmp_path):
    row = {
        "input_ids": [1, 2], "labels": [0, 1, 0, 0, 0, 0],
        "agent_event_records": [
            {"event_id": "a", "event_type": "user_message", "timestamp": 1.0},
            {"event_id": "b", "event_type": "tool_call", "caused_by_event_id": "a", "timestamp": 2.0},
        ], "source_id": "s", "campaign_id": "c",
    }
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = JsonlSecurityDataset(path, vocab_size=128, num_labels=6, architecture_version=4)
    batch = collate_batch([dataset[0]])
    assert batch["agent_edge_index"].tolist() == [[[0, 1]]]
    assert batch["agent_edge_types"].tolist() == [[2]]
    assert batch["agent_timestamps"].tolist() == [[1.0, 2.0]]
    assert batch["source_ids"] == ["s"] and batch["campaign_ids"] == ["c"]


def test_v4_scorer_runs_raw_image_through_scanner_inference(tmp_path):
    from osnn_scan.scorers import OSNNScorer, ByteTokenizer
    cfg = tiny_v4()
    model = OSNNSecurityModel(cfg)
    checkpoint = tmp_path / "v4.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(),
                "metadata": {"architecture_version": 4}}, checkpoint)
    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(cfg.vocab_size), overlap=2,
                        max_windows=2, device="cpu")
    results = scorer.score_many_with_media(
        ["[raw image attachment]"],
        [{"raw_image": torch.rand(3, 32, 32)}],
    )
    assert len(results) == 1 and len(results[0]) == 3
    assert set(results[0][0]) == set(cfg.label_names)
    assert "text-image" in results[0][2]["cross_modal_conflicts"]


def test_v4_memory_bank_distributed_update_falls_back_to_local_without_process_group():
    bank = CrossBatchMemoryBank(4, 3, 2)
    bank.update_distributed(torch.tensor([[1., 0., 0.]]), torch.tensor([[1., 0.]]),
                            sample_ids=["s1"])
    assert int(bank.count) == 1


def test_v4_export_rejects_incomplete_onnx_wrapper_but_keeps_pytorch_package(tmp_path):
    from model_manager import export_package
    cfg = tiny_v4()
    model = OSNNSecurityModel(cfg)
    checkpoint = tmp_path / "v4.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(),
                "metadata": {"architecture_version": 4}}, checkpoint)
    with pytest.raises(ValueError, match="input-complete wrapper"):
        export_package(str(checkpoint), str(tmp_path / "blocked"), ["onnx"], None, 16)
    outputs = export_package(str(checkpoint), str(tmp_path / "package"), ["pt", "safetensors"], None, 16)
    assert {p.suffix for p in outputs} == {".pt", ".safetensors"}
    manifest = json.loads((tmp_path / "package" / "package-manifest.json").read_text())
    assert "directed_temporal_agent_graph" in manifest["v4_modules"]
    assert manifest["v4_export_note"]


@pytest.mark.parametrize("version", [1, 2, 3])
def test_v4_migration_preserves_shared_tensors_for_every_legacy_version(version):
    source_config = tiny_v4(architecture_version=version)
    source_model = OSNNSecurityModel(source_config)
    migrated, report = migrate_bundle(
        {"config": source_config.to_dict(), "state_dict": source_model.state_dict(),
         "metadata": {"architecture_version": version}},
        allow_new_module_initialization=True,
    )
    target = OSNNSecurityModel(OSNNConfig.from_dict(migrated["config"]))
    result = target.load_state_dict(migrated["state_dict"], strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []
    assert report["from_architecture_version"] == version
    assert report["to_architecture_version"] == 4
    assert report["shared_tensors_copied"] > 0 and report["new_tensors_initialized"] > 0


def test_cross_batch_memory_replaces_duplicate_sample_identity():
    bank = CrossBatchMemoryBank(4, embedding_dim=3, label_dim=2)
    bank.update(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0]]),
                sample_ids=["same"])
    bank.update(torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                torch.tensor([[1.0, 0.0], [0.0, 1.0]]), sample_ids=["same", "other"])
    active = torch.where(bank.valid)[0].tolist()
    assert int(bank.count) == 2 and len(active) == 2
    assert sum(identity == "same" for identity in bank._sample_ids) == 1
    same_slot = bank._sample_ids.index("same")
    assert torch.equal(bank.embeddings[same_slot], torch.tensor([0.0, 1.0, 0.0]))


def test_pretrained_dataset_requires_tokenizer_fingerprint(tmp_path):
    row = {"input_ids": [1, 2], "labels": [0, 1, 0, 0, 0, 0],
           "pretrained_input_ids": [4, 5]}
    path = tmp_path / "missing-fingerprint.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer fingerprint"):
        JsonlSecurityDataset(path, vocab_size=128, num_labels=6, architecture_version=4)


def test_missing_agent_timestamps_are_explicitly_masked_not_treated_as_real_time(tmp_path):
    row = {
        "input_ids": [1, 2], "labels": [0, 1, 0, 0, 0, 0],
        "agent_event_records": [
            {"event_id": "a", "event_type": "user_message"},
            {"event_id": "b", "event_type": "tool_call", "caused_by_event_id": "a"},
        ], "source_id": "s1", "campaign_id": "c1",
    }
    path = tmp_path / "missing-time.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = JsonlSecurityDataset(path, vocab_size=128, num_labels=6, architecture_version=4)
    batch = collate_batch([dataset[0]])
    assert batch["agent_timestamps"].tolist() == [[0.0, 1.0]]
    assert batch["agent_timestamp_mask"].tolist() == [[False, False]]
    cfg = tiny_v4()
    model = OSNNSecurityModel(cfg)
    output = model(
        batch["input_ids"], batch["attention_mask"],
        agent_events=batch["agent_events"], event_mask=batch["event_mask"],
        event_adjacency=batch["event_adjacency"],
        agent_edge_index=batch["agent_edge_index"],
        agent_edge_types=batch["agent_edge_types"],
        agent_edge_mask=batch["agent_edge_mask"],
        agent_timestamps=batch["agent_timestamps"],
        agent_timestamp_mask=batch["agent_timestamp_mask"],
    )
    assert torch.isfinite(output["logits"]).all()


def test_v4_dataset_rejects_malformed_legacy_agent_events_cleanly(tmp_path):
    row = {
        "input_ids": [1, 2], "labels": [0, 1, 0, 0, 0, 0],
        "agent_events": 17,
        "agent_event_records": [{"event_id": "a", "event_type": "user_message"}],
    }
    path = tmp_path / "malformed-agent-events.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="agent_events must be a list"):
        JsonlSecurityDataset(path, vocab_size=128, num_labels=6, architecture_version=4)
