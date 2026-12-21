"""v5 text pipeline: long-context geometry, chunk permutation, padding invariance, masks, gradients."""
import json
import time

import pytest
import torch

from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.v5.config import OSNNV5Options
from osnn.v5.text import make_chunks

V5_BASE = {"evidence_tokens": 2, "scale_windows": [4, 16], "latent_tokens": 4, "global_top_chunks": 0}


def cfg_v5(chunk=64, context=40000, global_layers=4, local_layers=2, **v5):
    options = dict(V5_BASE)
    options.update(v5)
    return OSNNConfig(vocab_size=500, d_model=32, n_local_layers=local_layers, n_global_layers=global_layers,
                      n_heads=4, chunk_tokens=chunk, max_context_tokens=context, num_labels=3,
                      label_names=("a", "b", "c"), architecture_version=5, v5=options)


def model_for(**kw):
    torch.manual_seed(0)
    return build_model(cfg_v5(**kw)).eval()


def test_config_accepts_v5_and_keeps_older_versions_isolated():
    cfg = cfg_v5()
    assert OSNNConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))).validate().v5 == cfg.v5
    with pytest.raises(ValueError):
        OSNNConfig(vocab_size=500, d_model=32, n_local_layers=1, n_global_layers=1, n_heads=4, chunk_tokens=64,
                   num_labels=3, label_names=("a", "b", "c"), architecture_version=4, v5={}).validate()
    with pytest.raises(ValueError, match="unknown v5 option"):
        cfg_v5(bogus=1).validate()
    with pytest.raises(ValueError, match="multiple"):
        cfg_v5(scale_windows=[4, 10]).validate()
    with pytest.raises(ValueError, match="never mixes two tokenizations"):
        OSNNConfig(vocab_size=500, d_model=32, n_local_layers=1, n_global_layers=1, n_heads=4, chunk_tokens=64,
                   num_labels=3, label_names=("a", "b", "c"), architecture_version=5, v5=dict(V5_BASE),
                   pretrained_backbone_name="some/model").validate()
    assert OSNNV5Options.from_dict(None).text_input_mode == "learned"


def _prechunked(chunks=6, T=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 500, (1, chunks, T), generator=g)
    offsets = (torch.arange(chunks) * T).unsqueeze(0)
    return ids, offsets


def test_chunk_permutation_with_travelling_offsets_vs_moved_positions():
    model = model_for()
    ids, offsets = _prechunked()
    with torch.no_grad():
        base = model(ids, chunk_offsets=offsets)
        perm = torch.tensor([3, 0, 5, 1, 4, 2])
        same_geometry = model(ids[:, perm], chunk_offsets=offsets[:, perm])
        moved = model(ids[:, perm], chunk_offsets=offsets)
    # content reordered but original positions preserved -> identical document, permuted chunks
    assert torch.allclose(base["document_embedding"], same_geometry["document_embedding"], atol=1e-4)
    assert torch.allclose(base["chunk_embeddings"][:, perm], same_geometry["chunk_embeddings"], atol=1e-4)
    assert torch.allclose(base["logits"], same_geometry["logits"], atol=1e-4)
    # content genuinely moved to other positions -> different representation
    gap = (base["document_embedding"] - moved["document_embedding"]).norm() / base["document_embedding"].norm()
    assert gap > 1e-2, float(gap)
    assert not torch.allclose(base["chunk_embeddings"][:, perm], moved["chunk_embeddings"], atol=1e-3)


def test_padding_invariance_of_text_pipeline_including_batch_padding():
    model = model_for()
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(1, 500, (2, 200), generator=g)
    lengths = [100, 170]
    mask = torch.zeros(2, 200, dtype=torch.long)
    for i, n in enumerate(lengths):
        mask[i, :n] = 1
    with torch.no_grad():
        batched = model(ids, mask)
        for i, n in enumerate(lengths):
            single = model(ids[i:i + 1, :n])
            assert torch.allclose(batched["document_embedding"][i], single["document_embedding"][0], atol=1e-4)
            assert torch.allclose(batched["logits"][i], single["logits"][0], atol=1e-4)
        longer = torch.cat([ids[:1, :100], torch.randint(1, 500, (1, 150), generator=g)], dim=1)
        padded = model(longer, torch.cat([torch.ones(1, 100), torch.zeros(1, 150)], 1).long())
        plain = model(ids[:1, :100])
        assert torch.allclose(padded["document_embedding"], plain["document_embedding"], atol=1e-4)


def test_long_range_attention_and_window_mask_correctness():
    ids = torch.randint(1, 500, (1, 8 * 64))
    perturbed = ids.clone()
    perturbed[0, :64] = torch.randint(1, 500, (64,))
    # explicit per-layer kinds are set through the config (n_global_layers=2)
    def build(kinds):
        c = cfg_v5(global_layers=2, global_window=1.0)
        c.v5["global_layers"] = kinds
        torch.manual_seed(0)
        return build_model(c.validate()).eval()
    with torch.no_grad():
        m_full, m_win = build(["full", "full"]), build(["window", "window"])
        a, b = m_full(ids), m_full(perturbed)
        far = (a["chunk_embeddings"][:, 7] - b["chunk_embeddings"][:, 7]).abs().max()
        assert far > 1e-5, float(far)                      # first section influences the last one
        a, b = m_win(ids), m_win(perturbed)
        # 2 layers x window 1 chunk => receptive field of 2 chunks; chunks >= 3 are untouched
        assert (a["chunk_embeddings"][:, 3:] - b["chunk_embeddings"][:, 3:]).abs().max() < 1e-6
        assert (a["chunk_embeddings"][:, 1] - b["chunk_embeddings"][:, 1]).abs().max() > 1e-6


@pytest.mark.parametrize("tokens", [4096, 8192, 16384, 32768])
def test_context_lengths_4k_to_32k_forward(tokens):
    model = model_for(chunk=256, global_layers=2, local_layers=1, scale_windows=[8, 32, 128])
    ids = torch.randint(1, 500, (1, tokens))
    start = time.perf_counter()
    with torch.no_grad():
        out = model(ids)
    assert out["chunk_logits"].shape == (1, tokens // 256, 3)
    assert out["chunk_offsets"][0, -1] == tokens - 256
    assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["chunk_embeddings"]).all()
    assert time.perf_counter() - start < 120


def test_overlap_variable_lengths_and_flat_vs_prechunked_agree():
    model = model_for(chunk_stride=32)
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(1, 500, (1, 150), generator=g)
    ch = make_chunks(ids, None, 64, 32)
    assert ch.offsets[0].tolist() == [0, 32, 64, 96]
    assert torch.equal(ch.ids[0, 0, 32:], ch.ids[0, 1, :32])
    assert torch.equal(ch.token_index[0, 2, :4], torch.tensor([64, 65, 66, 67]))
    with torch.no_grad():
        flat = model(ids)
        pre = model(ch.ids, ch.valid, chunk_offsets=ch.offsets)
        assert torch.allclose(flat["document_embedding"], pre["document_embedding"], atol=1e-5)
        ragged = torch.randint(1, 500, (1, 4, 64), generator=g)
        lengths, offsets = [64, 20, 50, 7], torch.tensor([[0, 64, 100, 160]])
        mask = torch.zeros(1, 4, 64, dtype=torch.long)
        for i, n in enumerate(lengths):
            mask[0, i, :n] = 1
        out = model(ragged, mask, chunk_offsets=offsets)
    assert torch.isfinite(out["logits"]).all() and out["chunk_mask"].all()
    for i, n in enumerate(lengths):
        assert out["token_valid"][0, i].sum() == n


def test_metadata_streams_are_used_validated_and_gated():
    model = model_for()
    ids = torch.randint(1, 500, (1, 128))
    with torch.no_grad():
        plain = model(ids)["document_embedding"]
        tagged = model(ids, trust_ids=torch.full((1, 128), 2), provenance_ids=torch.full((1, 128), 3),
                       language_ids=torch.full((1, 128), 5), segment_ids=torch.ones(1, 128, dtype=torch.long),
                       source_ids=torch.full((1, 128), 4), token_type_ids=torch.full((1, 128), 1))["document_embedding"]
    assert not torch.allclose(plain, tagged, atol=1e-6)
    assert (plain - tagged).norm() / plain.norm() < 1.5  # metadata modulates, it does not replace content
    with pytest.raises(ValueError, match="trust ids"):
        model(ids, trust_ids=torch.full((1, 128), 9))
    with pytest.raises(ValueError, match="token IDs"):
        model(torch.full((1, 8), 999))
    with pytest.raises(ValueError, match="max_context_tokens"):
        build_model(cfg_v5(context=128)).eval()(torch.randint(1, 500, (1, 200)))


def test_every_text_parameter_receives_gradient_and_checkpoint_roundtrip():
    torch.manual_seed(0)
    model = build_model(cfg_v5(global_top_chunks=1, relative_bias=False))
    ids = torch.randint(1, 500, (2, 200))
    mask = torch.ones(2, 200, dtype=torch.long)
    mask[1, 150:] = 0
    full = {k: torch.randint(0, 2, ids.shape) for k in
            ("token_type_ids", "segment_ids", "source_ids", "language_ids", "trust_ids", "provenance_ids")}
    out = model(ids, mask, **full)
    loss = sum(out[k].float().sum() for k in ("logits", "chunk_logits", "chunk_risk", "token_evidence_scores",
                                              "level0_logits", "level1_logits"))
    loss.backward()
    text_path = ("embeddings.", "local_encoder.", "levels.", "evidence.", "global_encoder.", "chunk_classifier.",
                 "level_heads.")
    dead = [n for n, p in model.named_parameters() if n.startswith(text_path) and (
        p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0)]
    assert not dead, dead
    clone = build_model(cfg_v5(global_top_chunks=1))
    clone.load_state_dict(model.state_dict(), strict=True)
    model.eval(); clone.eval()
    with torch.no_grad():
        assert torch.equal(model(ids, mask)["logits"], clone(ids, mask)["logits"])


def test_dynamic_shapes_and_mixed_precision_parity():
    model = model_for()
    with torch.no_grad():
        for n in (1, 63, 64, 65, 129, 400):
            out = model(torch.randint(1, 500, (2, n)))
            assert torch.isfinite(out["logits"]).all()
        ids = torch.randint(1, 500, (2, 300))
        ref = model(ids)["document_embedding"]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = model(ids)["document_embedding"].float()
    cosine = torch.nn.functional.cosine_similarity(ref, low, dim=-1)
    assert cosine.min() > 0.98, cosine
