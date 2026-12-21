"""Unit, gradient-flow, mask-correctness and stability tests for osnn.layers (architecture v5)."""
import math

import pytest
import torch

from osnn.layers import (
    Attention, BlockConfig, DropPath, FeedForward, LatentBottleneck, MultiScaleChunkAggregator,
    RMSNorm, RotaryEmbedding, TransformerStack, apply_rotary, available, build_pattern_mask,
    drop_path_rates, local_positions, make_norm, sinusoidal_features,
)
from osnn.layers.masks import dilated_window_mask, global_local_mask, sliding_window_mask, strided_sparse_mask
from osnn.layers.residual import ResidualBranch, depth_residual_scale


def _seed(n=0):
    torch.manual_seed(n)


def test_rmsnorm_matches_reference_and_norms_are_interchangeable():
    _seed()
    x = torch.randn(3, 5, 32) * 7
    norm = RMSNorm(32)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(norm(x), ref, atol=1e-6)
    assert norm(x.bfloat16()).dtype == torch.bfloat16
    for kind in ("layernorm", "rmsnorm"):
        assert make_norm(kind, 32)(x).shape == x.shape
    with pytest.raises(ValueError):
        make_norm("batchnorm", 32)


@pytest.mark.parametrize("kind", ["gelu", "swiglu", "geglu", "gated_mlp"])
def test_ffn_variants_shape_gradients_and_parameter_parity(kind):
    _seed()
    d = 96
    ffn = FeedForward(d, 4.0, kind)
    x = torch.randn(2, 7, d, requires_grad=True)
    ffn(x).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in ffn.parameters())
    baseline = sum(p.numel() for p in FeedForward(d, 4.0, "gelu").parameters())
    count = sum(p.numel() for p in ffn.parameters())
    assert abs(count - baseline) / baseline < 0.02  # GLU hidden width is 2/3-scaled


def test_rope_scores_depend_only_on_relative_position_even_at_large_offsets():
    _seed()
    D, T = 32, 6
    rope = RotaryEmbedding(D)
    q, k = torch.randn(1, 1, T, D), torch.randn(1, 1, T, D)

    def scores(base):
        pos = (torch.arange(T) + base).unsqueeze(0)
        cos, sin = rope(pos)
        return apply_rotary(q, cos, sin) @ apply_rotary(k, cos, sin).transpose(-1, -2)

    reference = scores(0)
    assert torch.allclose(reference, scores(100), atol=2e-4)
    assert torch.allclose(reference, scores(32768), atol=2e-2)  # float32 angle precision at 32K
    cos, sin = rope(torch.arange(T).unsqueeze(0))
    assert torch.allclose(apply_rotary(q, cos, sin).norm(dim=-1), q.norm(dim=-1), atol=1e-5)  # rotation
    with pytest.raises(ValueError):
        RotaryEmbedding(7)


def _pair(**kw):
    a = Attention(64, 4, **kw, backend="sdpa").eval()
    b = Attention(64, 4, **kw, backend="math").eval()
    b.load_state_dict(a.state_dict())
    return a, b


@pytest.mark.parametrize("kv", [4, 2, 1])
def test_sdpa_matches_manual_math_backend_with_mask_rope_and_qknorm(kv):
    _seed()
    a, b = _pair(num_kv_heads=kv, rope=True, qk_norm=True)
    x = torch.randn(2, 9, 64)
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[1, 6:] = False
    pos = local_positions(valid)
    allowed = build_pattern_mask("sliding", pos, pos, valid, valid, window=3)
    assert torch.allclose(a(x, allowed=allowed, q_pos=pos), b(x, allowed=allowed, q_pos=pos), atol=1e-5)


def test_gqa_equals_mha_with_repeated_kv_heads_and_mqa_runs():
    _seed()
    gqa = Attention(64, 4, 2, rope=True).eval()
    mha = Attention(64, 4, 4, rope=True).eval()
    D, rep = gqa.head_dim, 2
    with torch.no_grad():
        mha.q_proj.weight.copy_(gqa.q_proj.weight)
        mha.o_proj.weight.copy_(gqa.o_proj.weight)
        for name in ("k_proj", "v_proj"):
            w = getattr(gqa, name).weight.view(2, D, 64).repeat_interleave(rep, dim=0).reshape(4 * D, 64)
            getattr(mha, name).weight.copy_(w)
    x = torch.randn(2, 8, 64)
    pos = torch.arange(8).unsqueeze(0).expand(2, -1)
    assert torch.allclose(gqa(x, q_pos=pos), mha(x, q_pos=pos), atol=1e-5)
    mqa = Attention(64, 4, 1, rope=True)
    mqa(x, q_pos=pos).sum().backward()
    assert mqa.k_proj.weight.grad.abs().sum() > 0


def test_fully_masked_rows_are_finite_zero_and_padded_keys_do_not_leak():
    _seed()
    attn = Attention(64, 4, rope=True).eval()
    x = torch.randn(1, 6, 64)
    allowed = torch.zeros(1, 1, 6, 6, dtype=torch.bool)
    allowed[0, 0, :3, :3] = True  # rows 3..5 have no allowed key
    out = attn(x, allowed=allowed, q_pos=torch.arange(6).unsqueeze(0))
    assert torch.isfinite(out).all() and out[0, 3:].abs().sum() == 0
    x2 = x.clone()
    x2[0, 3:] = torch.randn(3, 64) * 100  # perturb masked-out keys
    out2 = attn(x2, allowed=allowed, q_pos=torch.arange(6).unsqueeze(0))
    assert torch.allclose(out[0, :3], out2[0, :3], atol=1e-6)


def test_pattern_masks_have_expected_geometry():
    pos = torch.arange(12).unsqueeze(0)
    ones = torch.ones(1, 12, dtype=torch.bool)
    sw = sliding_window_mask(pos, pos, 2)[0, 0]
    assert sw[5, 3] and sw[5, 7] and not sw[5, 8] and not sw[5, 2]
    dl = dilated_window_mask(pos, pos, 2, 3)[0, 0]
    assert dl[6, 3] and dl[6, 9] and dl[6, 6] and not dl[6, 5] and not dl[6, 10]
    gflag = torch.zeros(1, 12, dtype=torch.bool)
    gflag[0, 0] = True
    gl = global_local_mask(pos, pos, 1, gflag, gflag)[0, 0]
    assert gl[9, 0] and gl[0, 9] and not gl[9, 5]
    st = strided_sparse_mask(pos, pos, 1, 4)[0, 0]
    assert st[10, 8] and st[10, 4] and not st[10, 5]
    padded = ones.clone()
    padded[0, 8:] = False
    full = build_pattern_mask("full", pos, pos, padded, padded)[0, 0]
    assert full[:8, :8].all() and not full[:, 8:].any() and not full[8:, :].any()
    with pytest.raises(ValueError):
        build_pattern_mask("nope", pos, pos, ones, ones)


@pytest.mark.parametrize("side", ["right", "left"])
def test_stack_is_padding_invariant_for_real_tokens(side):
    _seed()
    cfg = BlockConfig(64, 4, num_kv_heads=2, layerscale_init=0.5)
    stack = TransformerStack(cfg, 3).eval()
    n, extra = 7, 5
    x = torch.randn(1, n, 64)
    valid = torch.ones(1, n, dtype=torch.bool)
    pos = local_positions(valid)
    ref = stack(x, pos, build_pattern_mask("full", pos, pos, valid, valid), valid)
    pad = torch.randn(1, extra, 64) * 50
    if side == "right":
        xp, vp = torch.cat([x, pad], 1), torch.cat([valid, torch.zeros(1, extra, dtype=torch.bool)], 1)
        sl = slice(0, n)
    else:
        xp, vp = torch.cat([pad, x], 1), torch.cat([torch.zeros(1, extra, dtype=torch.bool), valid], 1)
        sl = slice(extra, extra + n)
    pp = local_positions(vp)
    out = stack(xp, pp, build_pattern_mask("full", pp, pp, vp, vp), vp)
    assert torch.allclose(out[:, sl], ref, atol=1e-5)
    assert out[:, ~vp[0]].abs().sum() == 0


def test_stack_gradient_reaches_every_parameter_and_checkpointing_matches():
    _seed()
    cfg = BlockConfig(32, 4, num_kv_heads=2, layerscale_init=0.5, gated_residual="dynamic", relative_bias=True)
    stack = TransformerStack(cfg, 3)
    # relative-bias tables start at zero (identity bias); give them structure so they affect outputs
    for m in stack.modules():
        if hasattr(m, "embedding") and m.__class__.__name__ == "RelativePositionBias":
            torch.nn.init.normal_(m.embedding.weight)
    x = torch.randn(2, 6, 32)
    valid = torch.ones(2, 6, dtype=torch.bool)
    pos = local_positions(valid)
    allowed = build_pattern_mask("full", pos, pos, valid, valid)
    stack(x, pos, allowed, valid).square().sum().backward()
    missing = [n for n, p in stack.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
               or p.grad.abs().sum() == 0]
    # dynamic-gate projection weights start at zero, so only their bias path must be live at init
    missing = [n for n in missing if "gate_proj.weight" not in n]
    assert not missing, missing
    base = {n: p.grad.clone() for n, p in stack.named_parameters() if p.grad is not None}
    stack.zero_grad()
    stack.gradient_checkpointing = True
    stack.train()
    stack(x, pos, allowed, valid).square().sum().backward()
    for n, p in stack.named_parameters():
        if n in base:
            assert torch.allclose(p.grad, base[n], atol=1e-5, rtol=1e-4), n


def test_drop_path_and_residual_controls():
    dp = DropPath(0.5)
    x = torch.ones(2000, 4)
    dp.train()
    y = dp(x)
    assert abs(float(y.mean()) - 1.0) < 0.1 and set(y[:, 0].unique().tolist()) <= {0.0, 2.0}
    dp.eval()
    assert torch.equal(dp(x), x)
    rates = drop_path_rates(5, 0.2)
    assert rates[0] == 0.0 and abs(rates[-1] - 0.2) < 1e-9 and rates == sorted(rates)
    assert depth_residual_scale("depth", 8) == pytest.approx(1 / 4)
    res = ResidualBranch(16, layerscale_init=1e-4)
    base, branch = torch.randn(2, 3, 16), torch.randn(2, 3, 16)
    assert (res(base, branch) - base).abs().max() < 1e-3  # near-identity at init
    with pytest.raises(ValueError):
        ResidualBranch(16, gated="bad")


def test_deep_stack_residual_stream_stays_bounded_at_24_layers():
    _seed()
    cfg = BlockConfig(64, 4, num_kv_heads=2)
    stack = TransformerStack(cfg, 24, residual_scale_mode="depth")
    x = torch.randn(2, 16, 64)
    valid = torch.ones(2, 16, dtype=torch.bool)
    pos = local_positions(valid)
    allowed = build_pattern_mask("full", pos, pos, valid, valid)
    stats = stack.layer_diagnostics(x, pos, allowed, valid)
    rms = [s["activation_rms"] for s in stats]
    assert max(rms) < 10 * rms[0] + 5 and all(math.isfinite(v) for v in rms)
    assert all(0.0 <= s["attention_entropy"] <= 1.0001 for s in stats)
    x.requires_grad_(True)
    stack(x, pos, allowed, valid).square().sum().backward()
    norms = [layer.attn.q_proj.weight.grad.norm().item() for layer in stack.layers]
    assert min(norms) > 0 and max(norms) / min(norms) < 1e3  # no vanishing / exploding layer


def test_latent_bottleneck_and_multiscale_aggregator_ignore_tensor_order():
    _seed()
    cfg = BlockConfig(32, 4)
    lb = LatentBottleneck(cfg, num_latents=4).eval()
    x = torch.randn(1, 6, 32)
    valid = torch.ones(1, 6, dtype=torch.bool)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    y, _ = lb(x, valid)
    yp, _ = lb(x[:, perm], valid)
    assert torch.allclose(y[:, perm], yp, atol=1e-5)
    agg = MultiScaleChunkAggregator(32).eval()
    offsets = torch.tensor([[0.0, 512.0, 1024.0, 1536.0, 2048.0, 2560.0]])
    out = agg(x, offsets, valid)
    outp = agg(x[:, perm], offsets[:, perm], valid)
    assert torch.allclose(out[:, perm], outp, atol=1e-5)  # same offsets travel with content
    moved = agg(x[:, perm], offsets, valid)  # content moved to different positions
    assert not torch.allclose(out[:, perm], moved, atol=1e-3)


def test_registry_sinusoidal_and_state_dict_roundtrip():
    assert {"layernorm", "rmsnorm"} <= set(available("norm"))
    assert {"gelu", "swiglu", "geglu", "gated_mlp"} <= set(available("ffn"))
    assert {"full", "sliding", "dilated", "global_local", "strided"} <= set(available("attention_pattern"))
    assert sinusoidal_features(torch.tensor([0.0, 1000.5]), 15).shape == (2, 15)
    cfg = BlockConfig(32, 4, num_kv_heads=2, layerscale_init=0.1)
    a, b = TransformerStack(cfg, 2), TransformerStack(cfg, 2)
    b.load_state_dict(a.state_dict(), strict=True)
    assert not any("inv_freq" in k for k in a.state_dict())  # non-persistent RoPE buffer
