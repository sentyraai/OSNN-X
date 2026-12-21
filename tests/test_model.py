import torch
from osnn.config import OSNNConfig
from osnn.model import OSNNSecurityModel

def test_forward_shapes():
    cfg = OSNNConfig(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, ff_multiplier=2, chunk_tokens=8,
        max_context_tokens=32, num_labels=6, dropout=0.0
    )
    model = OSNNSecurityModel(cfg)
    ids = torch.randint(1, 128, (2, 13))
    mask = torch.ones_like(ids)
    out = model(ids, mask)
    assert out["logits"].shape == (2, 6)
    assert out["chunk_logits"].shape == (2, 2, 6)
    assert out["chunk_mask"].shape == (2, 2)

def test_context_limit():
    cfg = OSNNConfig(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, ff_multiplier=2, chunk_tokens=8,
        max_context_tokens=8, num_labels=6, dropout=0.0
    )
    model = OSNNSecurityModel(cfg)
    try:
        model(torch.ones((1, 9), dtype=torch.long))
    except ValueError:
        return
    assert False, "Expected context limit ValueError"


def test_invalid_token_id_is_rejected():
    cfg = OSNNConfig(vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
                     n_heads=4, ff_multiplier=2, chunk_tokens=8, max_context_tokens=32,
                     num_labels=6, dropout=0.0)
    model = OSNNSecurityModel(cfg)
    import pytest
    with pytest.raises(ValueError, match="token IDs"):
        model(torch.tensor([[1, 128]], dtype=torch.long))


def test_attention_mask_shape_is_validated():
    cfg = OSNNConfig(vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
                     n_heads=4, ff_multiplier=2, chunk_tokens=8, max_context_tokens=32,
                     num_labels=6, dropout=0.0)
    model = OSNNSecurityModel(cfg)
    import pytest
    with pytest.raises(ValueError, match="same shape"):
        model(torch.ones((1, 8), dtype=torch.long), torch.ones((1, 7), dtype=torch.long))


def test_mil_chunk_head_receives_document_level_gradient():
    cfg = OSNNConfig(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, ff_multiplier=2, chunk_tokens=8,
        max_context_tokens=32, num_labels=6, dropout=0.0,
        mil_fusion_weight=0.25,
    )
    model = OSNNSecurityModel(cfg)
    ids = torch.randint(1, 128, (2, 16))
    mask = torch.ones_like(ids)
    labels = torch.zeros((2, 6))
    labels[:, 1] = 1.0
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(ids, mask)["logits"], labels)
    loss.backward()
    assert model.chunk_classifier.weight.grad is not None
    assert torch.isfinite(model.chunk_classifier.weight.grad).all()
    assert model.chunk_classifier.weight.grad.abs().sum().item() > 0.0


def test_old_config_defaults_to_document_head_only():
    old_config = {
        "vocab_size": 128, "d_model": 32, "n_local_layers": 1,
        "n_global_layers": 1, "n_heads": 4, "ff_multiplier": 2,
        "chunk_tokens": 8, "max_context_tokens": 32, "num_labels": 6,
        "label_names": ["benign", "injection", "jailbreak", "exfiltration",
                        "privilege_escalation", "uncertain"],
    }
    loaded = OSNNConfig.from_dict(old_config)
    assert loaded.mil_fusion_weight == 0.0


def test_attention_mask_rejects_non_binary_values_and_nan():
    import pytest
    cfg = OSNNConfig(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, ff_multiplier=2, chunk_tokens=8,
        max_context_tokens=32, num_labels=6, dropout=0.0,
    )
    model = OSNNSecurityModel(cfg)
    ids = torch.ones((1, 8), dtype=torch.long)
    with pytest.raises(ValueError, match="0/1"):
        model(ids, torch.full((1, 8), 0.5))
    invalid = torch.ones((1, 8))
    invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model(ids, invalid)


def test_gradient_checkpointing_preserves_training_gradients():
    cfg = OSNNConfig(
        vocab_size=128, d_model=32, n_local_layers=2, n_global_layers=1,
        n_heads=4, ff_multiplier=2, chunk_tokens=8,
        max_context_tokens=32, num_labels=6, dropout=0.0,
        mil_fusion_weight=0.25, gradient_checkpointing=True,
    )
    model = OSNNSecurityModel(cfg).train()
    ids = torch.randint(1, 128, (2, 16))
    out = model(ids, torch.ones_like(ids))
    out["logits"].square().mean().backward()
    assert model.classifier[-1].weight.grad is not None
    assert torch.isfinite(model.classifier[-1].weight.grad).all()
    assert model.chunk_classifier.weight.grad is not None
    assert torch.isfinite(model.chunk_classifier.weight.grad).all()
