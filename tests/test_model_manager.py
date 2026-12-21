"""Portable model package regression tests."""
import json
from pathlib import Path

import torch

from model_manager import _load_bundle, export_package
from osnn.config import OSNNConfig
from osnn.model import OSNNSecurityModel


def test_pt_export_is_model_only_and_preserves_original_checkpoint(tmp_path):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "tiny-test.json"
    cfg = OSNNConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
    model = OSNNSecurityModel(cfg).eval()
    source = tmp_path / "training-checkpoint.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(),
                "metadata": {"training_seed": 123, "history": [1, 2, 3]}}, source)
    source_before = source.read_bytes()

    written = export_package(str(source), str(tmp_path / "package"), ["pt"], None, 32)
    assert [path.name for path in written] == ["osnn-model.pt"]
    assert source.read_bytes() == source_before
    exported_bundle, exported_config, exported_model = _load_bundle(str(written[0]))
    assert exported_config.label_names == cfg.label_names
    assert set(exported_bundle["state_dict"]) == set(model.state_dict())
    assert "metadata" not in exported_bundle
    manifest = json.loads((tmp_path / "package" / "package-manifest.json").read_text(encoding="utf-8"))
    assert manifest["formats"] == ["pt"]
    assert manifest["gguf_supported"] is False
    assert manifest["exports"][0]["sha256"]


def test_advanced_torchscript_export_keeps_agent_and_modality_inputs(tmp_path):
    cfg = OSNNConfig(
        vocab_size=64, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, ff_multiplier=2, dropout=0.0, chunk_tokens=8,
        max_context_tokens=16, num_labels=6, architecture_version=2,
        agent_event_dim=20, modality_feature_dim=12, behavior_layers=1,
        num_experts=4, expert_top_k=2,
    )
    model = OSNNSecurityModel(cfg).eval()
    source = tmp_path / "advanced-checkpoint.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, source)
    written = export_package(str(source), str(tmp_path / "advanced-package"),
                             ["torchscript"], None, 8)
    traced = torch.jit.load(str(written[0]))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]])
    mask = torch.ones_like(ids)
    events = torch.randn(2, 3, cfg.agent_event_dim)
    event_mask = torch.tensor([[1, 1, 1], [0, 0, 0]], dtype=torch.bool)
    adjacency = torch.eye(3).repeat(2, 1, 1)
    modalities = torch.randn(2, 2, cfg.modality_feature_dim)
    modality_mask = torch.tensor([[1, 1], [0, 0]], dtype=torch.bool)
    with torch.no_grad():
        eager = model(ids, mask, agent_events=events, event_mask=event_mask,
                      event_adjacency=adjacency, modality_features=modalities,
                      modality_mask=modality_mask)
        exported = traced(ids, mask, events, event_mask, adjacency, modalities, modality_mask)
    assert len(exported) == 3
    assert torch.allclose(eager["logits"], exported[0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(eager["ood_logits"], exported[1], atol=1e-5, rtol=1e-5)
    manifest = json.loads((tmp_path / "advanced-package" / "package-manifest.json").read_text())
    assert manifest["architecture_version"] == 2
    assert "sparse_moe" in manifest["advanced_modules"]


def test_v3_package_manifest_exposes_typed_provenance_and_open_set_state(tmp_path):
    cfg = OSNNConfig(
        vocab_size=64, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, ff_multiplier=2, dropout=0.0, chunk_tokens=8,
        max_context_tokens=16, num_labels=6, architecture_version=3,
        agent_event_dim=20, modality_feature_dim=12, behavior_layers=1,
        num_experts=2, expert_top_k=1, provenance_node_dim=26,
        max_provenance_nodes=8, provenance_relation_types=14,
        open_set_embedding_dim=8,
    )
    model = OSNNSecurityModel(cfg).eval()
    source = tmp_path / "v3-checkpoint.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, source)
    written = export_package(str(source), str(tmp_path / "v3-package"), ["pt"], None, 8)
    assert [path.name for path in written] == ["osnn-model.pt"]
    manifest = json.loads((tmp_path / "v3-package" / "package-manifest.json").read_text())
    assert manifest["architecture_version"] == 3
    assert manifest["open_set_ready"] is False
    assert manifest["output_contract"][-1] == "open_set_logits"
    assert manifest["v3_provenance_input_contract"]["schema_version"] == 1
    assert manifest["v3_provenance_input_contract"]["edge_types"] == "int64 [batch, edges] values in [0, 13]"
    _, restored_cfg, restored = _load_bundle(str(written[0]))
    assert restored_cfg.architecture_version == 3
    assert hasattr(restored, "provenance_encoder")
