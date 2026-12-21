"""Pretrained-canonical text mode with v6. NO pretrained weights are used or claimed: the encoder is a RANDOMLY INITIALISED Hugging Face XLM-R architecture, which verifies plumbing, shapes,
masks and gradient routing only. Real-weight compatibility must be verified where the weights are available (see backbone_compatibility_report)."""
import pytest
import torch

pytest.importorskip("transformers")

from osnn.backbones import MultilingualPretrainedEncoder  # noqa: E402
from osnn.config import OSNNConfig  # noqa: E402
from osnn.v6.model import OSNNSecurityModelV6  # noqa: E402
from osnn.v6.multilingual import backbone_compatibility_report  # noqa: E402
from v6_helpers import TINY_V6  # noqa: E402


def _canonical():
    from transformers import XLMRobertaConfig, XLMRobertaModel
    torch.manual_seed(0)
    enc = XLMRobertaModel(XLMRobertaConfig(vocab_size=300, hidden_size=48, num_hidden_layers=2, num_attention_heads=4, intermediate_size=96, max_position_embeddings=130,
                                           pad_token_id=1, type_vocab_size=1))
    cfg = OSNNConfig(vocab_size=300, d_model=32, n_local_layers=2, n_global_layers=4, n_heads=4, chunk_tokens=64, max_context_tokens=4096, num_labels=3, label_names=("a", "b", "c"),
                     architecture_version=6, hierarchical_specialists_per_task=2, num_experts=3, expert_top_k=2, pretrained_backbone_name="local/random-xlmr",
                     pretrained_backbone_hidden_size=48, pretrained_backbone_pad_token_id=1, pretrained_backbone_max_length=128,
                     v6=dict(TINY_V6, text_input_mode="pretrained_canonical", modalities=[], flag_bits=8)).validate()
    return OSNNSecurityModelV6(cfg, backbone=MultilingualPretrainedEncoder("local/random-xlmr", 32, encoder=enc, hidden_size=48)), cfg


def test_v6_runs_in_pretrained_canonical_mode_with_flags_hints_and_padding_invariance():
    m, _ = _canonical()
    m.eval()
    ids = torch.randint(5, 300, (2, 100))
    out = m(ids, flag_ids=torch.randint(0, 256, (2, 100)), boundary_hints=(torch.rand(2, 100) < 0.1).long() * 2)
    assert out["logits"].shape == (2, 3) and torch.isfinite(out["logits"]).all()
    pad, mask = torch.cat([ids[:1], torch.full((1, 30), 1)], 1), torch.cat([torch.ones(1, 100), torch.zeros(1, 30)], 1).long()
    assert torch.allclose(m(ids[:1])["logits"], m(pad, mask)["logits"], atol=1e-4)


def test_backbone_is_frozen_by_default_and_projection_trains():
    m, _ = _canonical()
    m.train()
    m(torch.randint(5, 300, (2, 100)))["logits"].sum().backward()
    assert all(p.grad is None for p in m.pretrained_backbone.encoder.parameters()) and all(p.grad is not None for p in m.pretrained_backbone.projection.parameters())


def test_hidden_size_mismatch_is_refused_and_real_weights_are_not_assumed_available_offline():
    from transformers import XLMRobertaConfig, XLMRobertaModel
    enc = XLMRobertaModel(XLMRobertaConfig(vocab_size=100, hidden_size=48, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, max_position_embeddings=70,
                                           pad_token_id=1, type_vocab_size=1))
    with pytest.raises(ValueError, match="hidden size mismatch"):
        MultilingualPretrainedEncoder("x", 32, encoder=enc, hidden_size=64)
    with pytest.raises(Exception):
        MultilingualPretrainedEncoder("intfloat/multilingual-e5-small", 32, local_files_only=True)
    assert {c["check"]: c["status"] for c in backbone_compatibility_report(_canonical()[1])}["model"] == "unverified"
