"""Numerical validation of the v6 layer library (norm, GLU, RoPE variants, fused attention, linear attention)."""
import math

import pytest
import torch

from osnn.layers.attention import Attention
from osnn.layers.feed_forward import FeedForward
from osnn.layers.normalization import RMSNorm
from osnn.v6.attention import (V6Attention, favor_feature_map, linear_attention, linear_attention_reference, make_favor_projection, softmax_attention_reference)
from osnn.v6.layers import FusedRMSNorm, GLUFeedForward, RotaryV6, V6Block, V6BlockSpec, V6Stack, rope_inverse_frequencies


def test_fused_rmsnorm_matches_reference_in_fp32_and_float64_truth_in_bf16():
    torch.manual_seed(0)
    x = torch.randn(4, 17, 64)
    ref, fused = RMSNorm(64), FusedRMSNorm(64)
    w = torch.randn(64)
    ref.weight.data, fused.weight.data = w.clone(), w.clone()
    assert torch.allclose(ref(x), fused(x), atol=1e-6)
    truth = (x.double() * torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + 1e-6)) * w.double()
    assert (fused(x.bfloat16()).double() - truth).abs().max() <= (ref(x.bfloat16()).double() - truth).abs().max() * 1.5 + 1e-3 and fused(x.bfloat16()).dtype == torch.bfloat16


@pytest.mark.parametrize("kind", ["swiglu", "geglu", "gated_mlp"])
def test_fused_glu_equals_unfused_v5_feed_forward(kind):
    torch.manual_seed(0)
    x = torch.randn(3, 11, 48)
    v5, v6 = FeedForward(48, 4.0, kind), GLUFeedForward(48, 4.0, kind, fused=True)
    v6.w_gateup.weight.data = torch.cat([v5.w_gate.weight, v5.w_up.weight], 0).clone()
    v6.w_down.weight.data = v5.w_down.weight.clone()
    assert v5.hidden == v6.hidden and torch.allclose(v5(x), v6(x), atol=1e-6)
    assert sum(p.numel() for p in GLUFeedForward(48, 4.0, kind, fused=False).parameters()) == sum(p.numel() for p in v6.parameters())


def test_reglu_matches_its_definition_and_is_new_in_v6():
    torch.manual_seed(0)
    ffn, x = GLUFeedForward(16, 2.0, "reglu"), torch.randn(2, 5, 16)
    gate, up = ffn.w_gateup(x).chunk(2, dim=-1)
    assert torch.allclose(ffn(x), ffn.w_down(torch.relu(gate) * up), atol=1e-6)
    with pytest.raises(ValueError, match="unknown ffn kind"):
        FeedForward(16, 2.0, "reglu")


def test_low_rank_down_projection_reduces_parameters_and_keeps_shape():
    full, low = GLUFeedForward(64, 4.0, "swiglu"), GLUFeedForward(64, 4.0, "swiglu", down_rank=16)
    assert sum(p.numel() for p in low.parameters()) < sum(p.numel() for p in full.parameters()) and low(torch.randn(2, 5, 64)).shape == (2, 5, 64)


@pytest.mark.parametrize("variant,scale", [("standard", 1.0), ("linear", 4.0), ("ntk", 4.0), ("yarn", 4.0)])
def test_rope_scores_depend_only_on_relative_position(variant, scale):
    rope = RotaryV6(16, 10000.0, variant, scale, train_length=64)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(i, j):
        (ci, si), (cj, sj) = rope(torch.tensor([[float(i)]])), rope(torch.tensor([[float(j)]]))
        return float((rope.apply(q, ci, si) * rope.apply(k, cj, sj)).sum())
    assert abs(score(3, 10) - score(103, 110)) < 1e-3 * (1 + abs(score(3, 10))) and abs(score(0, 7) - score(500, 507)) < 1e-3 * (1 + abs(score(0, 7)))


def test_rope_variant_formulas():
    std, _ = rope_inverse_frequencies(16, 10000.0, "standard")
    lin, _ = rope_inverse_frequencies(16, 10000.0, "linear", 4.0)
    ntk, _ = rope_inverse_frequencies(16, 10000.0, "ntk", 4.0)
    yarn, mscale = rope_inverse_frequencies(16, 10000.0, "yarn", 4.0, train_length=4096)
    assert torch.allclose(lin, std / 4.0)
    assert torch.allclose(ntk, (10000.0 * 4.0 ** (16 / 14)) ** (-torch.arange(0, 16, 2).float() / 16), rtol=1e-5)
    assert math.isclose(mscale, 0.1 * math.log(4.0) + 1.0, rel_tol=1e-6)
    assert torch.isclose(yarn[0], std[0]) and torch.isclose(yarn[-1], std[-1] / 4.0, rtol=1e-4)      # fastest dimension kept, slowest interpolated
    assert (ntk <= std + 1e-9).all() and (lin <= std).all()


def test_partial_rope_leaves_unrotated_channels_untouched():
    rope = RotaryV6(16, fraction=0.5)
    x = torch.randn(1, 2, 5, 16)
    y = rope.apply(x, *rope(torch.arange(5).float().unsqueeze(0)))
    assert rope.rotary_dim == 8 and torch.equal(y[..., 8:], x[..., 8:]) and not torch.allclose(y[..., :8], x[..., :8])


def _qkv(B=2, H=4, Hkv=2, S=37, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, H, S, D, generator=g), torch.randn(B, Hkv, S, D, generator=g), torch.randn(B, Hkv, S, D, generator=g)


@pytest.mark.parametrize("feature", ["elu", "favor"])
@pytest.mark.parametrize("use_rope", [False, True])
def test_linear_attention_equals_its_explicit_quadratic_definition(feature, use_rope):
    q, k, v = _qkv()
    valid = torch.ones(2, 37, dtype=torch.bool)
    valid[1, 25:] = False
    rope = RotaryV6(16) if use_rope else None
    cs = rope(torch.arange(37).float().expand(2, 37)) if use_rope else None
    proj = make_favor_projection(16, 32) if feature == "favor" else None
    assert torch.allclose(linear_attention(q, k, v, valid, feature, proj, rope, cs, cs), linear_attention_reference(q, k, v, valid, feature, proj, rope, cs, cs), atol=2e-6)


def test_linear_attention_ignores_padding_values_and_empty_rows_are_zero():
    q, k, v = _qkv()
    valid = torch.ones(2, 37, dtype=torch.bool)
    valid[1, 20:] = False
    k2, v2 = k.clone(), v.clone()
    k2[1, :, 20:], v2[1, :, 20:] = 99.0, -99.0
    assert torch.allclose(linear_attention(q, k, v, valid), linear_attention(q, k2, v2, valid), atol=1e-6)
    none = linear_attention(q, k, v, torch.zeros(2, 37, dtype=torch.bool))
    assert torch.isfinite(none).all() and float(none.abs().max()) == 0.0


def test_favor_error_to_softmax_decreases_with_feature_count_and_elu_is_a_different_kernel():
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(1, 4, 96, 32, generator=g) * 0.5, torch.randn(1, 4, 96, 32, generator=g) * 0.5, torch.randn(1, 4, 96, 32, generator=g))
    ref = softmax_attention_reference(q, k, v)
    errs = [float((linear_attention(q, k, v, None, "favor", make_favor_projection(32, m, seed=2)).double() - ref).norm() / ref.norm()) for m in (16, 128, 1024)]
    assert errs[0] > errs[1] > errs[2] and float((linear_attention(q, k, v).double() - ref).norm() / ref.norm()) > 0.05


def test_favor_features_are_positive_and_finite_for_large_inputs():
    x, proj = torch.randn(1, 2, 8, 16) * 30.0, make_favor_projection(16, 32)
    for is_query in (True, False):
        phi = favor_feature_map(x, proj, is_query)
        assert torch.isfinite(phi).all() and (phi >= 0).all()


def test_fused_qkv_attention_equals_v5_attention_with_gqa_and_rope():
    torch.manual_seed(0)
    v6 = V6Attention.from_spec(V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=2, qk_norm=True, fused=True).validate())
    v5 = Attention(32, 4, 2, None, None, True, True, 10000.0, False, 32, 128.0, 0.0, False, "sdpa")
    v6.qkv_proj.weight.data = torch.cat([v5.q_proj.weight, v5.k_proj.weight, v5.v_proj.weight], 0).clone()
    v6.o_proj.weight.data = v5.o_proj.weight.clone()
    v6.q_norm.weight.data, v6.k_norm.weight.data = v5.q_norm.weight.clone(), v5.k_norm.weight.clone()
    x, pos = torch.randn(2, 9, 32), torch.arange(9).float().expand(2, 9)
    allowed = torch.ones(2, 1, 9, 9, dtype=torch.bool).tril()
    assert torch.allclose(v5(x, allowed=allowed, q_pos=pos), v6(x, allowed=allowed, q_pos=pos), atol=2e-6)


def test_exact_attention_compact_key_padding_mask_matches_dense_pairwise_mask():
    """The full-attention fast path must preserve outputs without an SxS mask."""
    torch.manual_seed(12)
    block = V6Block(V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=2).validate()).eval()
    x = torch.randn(2, 19, 32)
    valid = torch.ones(2, 19, dtype=torch.bool)
    valid[0, 15:] = False
    valid[1, 11:] = False
    positions = torch.arange(19, dtype=torch.float32).expand(2, 19)
    dense = (valid[:, None, :] & valid[:, :, None]).unsqueeze(1)
    with torch.inference_mode():
        compact_out = block(x, positions, allowed=None, valid=valid)
        dense_out = block(x, positions, allowed=dense, valid=valid)
    assert torch.allclose(compact_out, dense_out, atol=2e-6, rtol=2e-6)
    assert torch.equal(compact_out[~valid], torch.zeros_like(compact_out[~valid]))


def test_exact_attention_padding_invariance_and_all_masked_rows():
    torch.manual_seed(0)
    block = V6Block(V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=2).validate()).eval()
    x, pos = torch.randn(1, 12, 32), torch.arange(12).float().unsqueeze(0)
    valid = torch.ones(1, 12, dtype=torch.bool)
    valid[:, 8:] = False
    a = block(x, pos, (valid.unsqueeze(1) & valid.unsqueeze(2)).unsqueeze(1), valid)[:, :8]
    b = block(x[:, :8], pos[:, :8], torch.ones(1, 1, 8, 8, dtype=torch.bool), torch.ones(1, 8, dtype=torch.bool))
    assert torch.allclose(a, b, atol=1e-5) and torch.isfinite(block(x, pos, torch.zeros(1, 1, 12, 12, dtype=torch.bool), valid)).all()


@pytest.mark.parametrize("kind", ["exact", "linear"])
def test_v6_block_and_stack_backpropagate_to_every_parameter(kind):
    torch.manual_seed(0)
    stack = V6Stack(V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=2, layerscale_init=0.1).validate(), 3, attention_kinds=[kind] * 3)
    x = torch.randn(2, 10, 32, requires_grad=True)
    stack(x, torch.arange(10).float().expand(2, 10), torch.ones(2, 1, 10, 10, dtype=torch.bool) if kind == "exact" else None, torch.ones(2, 10, dtype=torch.bool)).square().sum().backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in stack.parameters()) and torch.isfinite(x.grad).all()


def test_linear_attention_rejects_pairwise_masks_and_weights():
    attn = V6Attention.from_spec(V6BlockSpec(d_model=32, num_heads=4).validate(), kind="linear")
    x, pos = torch.randn(1, 6, 32), torch.arange(6).float().unsqueeze(0)
    with pytest.raises(ValueError, match="key-padding"):
        attn(x, allowed=torch.ones(1, 1, 6, 6, dtype=torch.bool), q_pos=pos)
    with pytest.raises(ValueError, match="no explicit weights"):
        attn(x, q_pos=pos, key_valid=torch.ones(1, 6, dtype=torch.bool), return_weights=True)


def test_linear_attention_cost_scales_linearly_with_sequence_length():
    from torch.utils.flop_counter import FlopCounterMode

    def flops(fn, S):
        q, k, v = (torch.randn(1, 4, S, 32) for _ in range(3))
        with FlopCounterMode(display=False) as counter:
            fn(q, k, v)
        return counter.get_total_flops()
    quadratic = lambda q, k, v: torch.softmax(q @ k.transpose(-1, -2) / 32 ** 0.5, -1) @ v      # the CPU flash kernel is not covered by the FLOP counter
    assert 3.5 < flops(quadratic, 512) / flops(quadratic, 256) < 4.5 and 1.8 < flops(lambda q, k, v: linear_attention(q, k, v), 512) / flops(lambda q, k, v: linear_attention(q, k, v), 256) < 2.2


def test_gradcheck_of_new_differentiable_operators_in_float64():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 5, 4, dtype=torch.double, requires_grad=True) for _ in range(3))
    valid = torch.tensor([[True, True, True, True, False]])
    assert torch.autograd.gradcheck(lambda a, b, c: linear_attention(a, b, c, valid).double(), (q, k, v), eps=1e-6, atol=1e-5)
    x = torch.randn(3, 8, dtype=torch.double, requires_grad=True)
    norm, ffn = FusedRMSNorm(8).double(), GLUFeedForward(8, 2.0, "swiglu").double()
    assert torch.autograd.gradcheck(lambda t: norm(t), (x,), eps=1e-6, atol=1e-5) and torch.autograd.gradcheck(lambda t: ffn(t), (x,), eps=1e-6, atol=1e-5)
    from osnn.v6.graphs import segment_sparsemax
    sc = torch.randn(6, 2, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda s: segment_sparsemax(s, torch.tensor([0, 0, 1, 1, 1, 2]), 3), (sc,), eps=1e-6, atol=1e-5)


def test_depth_scaled_residual_stack_keeps_activation_scale_bounded_at_32_layers():
    torch.manual_seed(0)
    stack = V6Stack(V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=2, layerscale_init=0.1).validate(), 32, residual_scale_mode="depth").eval()
    x = torch.randn(2, 16, 32)
    stats = stack.layer_diagnostics(x, torch.arange(16).float().expand(2, 16), torch.ones(2, 1, 16, 16, dtype=torch.bool), torch.ones(2, 16, dtype=torch.bool))
    assert len(stats) == 32 and max(s["activation_rms"] for s in stats) < 10 * float(x.pow(2).mean().sqrt()) and all(s["update_ratio"] < 1.0 for s in stats)


def test_multi_query_attention_equals_explicit_head_repetition():
    torch.manual_seed(0)
    attn = V6Attention.from_spec(V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=1, qk_norm=False, rope=False).validate()).eval()
    x = torch.randn(2, 7, 32)
    out = attn(x, allowed=torch.ones(2, 1, 7, 7, dtype=torch.bool))
    q, k, v = (t.view(2, 7, -1, 8).transpose(1, 2) for t in attn.qkv_proj(x).split([32, 8, 8], dim=-1))
    ref = torch.softmax(q @ k.expand(-1, 4, -1, -1).transpose(-1, -2) / 8 ** 0.5, -1) @ v.expand(-1, 4, -1, -1)
    assert attn.qkv_proj.weight.shape[0] == (4 + 2) * 8 and torch.allclose(out, attn.o_proj(ref.transpose(1, 2).reshape(2, 7, 32)), atol=1e-5)


def test_gradient_checkpointing_gives_identical_gradients_and_stochastic_depth_only_acts_in_training():
    torch.manual_seed(0)
    spec = V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=2, layerscale_init=0.1).validate()
    a, b = V6Stack(spec, 3, gradient_checkpointing=False), V6Stack(spec, 3, gradient_checkpointing=True)
    b.load_state_dict(a.state_dict())
    x, valid = torch.randn(2, 6, 32, requires_grad=True), torch.ones(2, 6, dtype=torch.bool)
    pos, allowed = torch.arange(6).float().expand(2, 6), torch.ones(2, 1, 6, 6, dtype=torch.bool)
    a.train(), b.train()
    a(x, pos, allowed, valid).square().sum().backward()
    ga = [p.grad.clone() for p in a.parameters()]
    b(x, pos, allowed, valid).square().sum().backward()
    assert all(torch.allclose(p.grad, g, atol=1e-5) for p, g in zip(b.parameters(), ga))
    dp = V6Stack(spec, 4, drop_path_max=0.9).train()
    outs = [dp(x.detach(), pos, allowed, valid) for _ in range(4)]
    assert any(not torch.allclose(outs[0], o) for o in outs[1:])
    dp.eval()
    assert torch.equal(dp(x.detach(), pos, allowed, valid), dp(x.detach(), pos, allowed, valid))
