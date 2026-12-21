"""Adaptive-depth safety invariants and exit-head training signals."""
import torch

from osnn.layers.masks import build_pattern_mask
from osnn.layers.positional import local_positions
from osnn.v6.adaptive_depth import AdaptiveDepthStack, binary_uncertainty, depth_report
from osnn.v6.layers import V6BlockSpec


def _stack(max_unc=1.0, max_risk=1.0, halt_bias=10.0, risk_bias=None, layers=8):
    torch.manual_seed(0)
    st = AdaptiveDepthStack(V6BlockSpec(d_model=32, num_heads=4, num_kv_heads=2, layerscale_init=0.1), layers, 3, [2, 4, 6], 2, 0.5, max_unc, max_risk).eval()
    for e in st.exits.values():
        torch.nn.init.constant_(e.halt.bias, halt_bias)
        if risk_bias is not None:
            torch.nn.init.constant_(e.risk.bias, risk_bias)
    return st


def _inputs(N=6, T=24):
    torch.manual_seed(1)
    x, valid = torch.randn(N, T, 32), torch.ones(N, T, dtype=torch.bool)
    valid[1, 16:] = False
    pos = local_positions(valid)
    return x, pos, build_pattern_mask("full", pos, pos, valid, valid), valid


def test_exit_state_equals_forward_truncated_at_the_exit_layer():
    st = _stack()
    x, pos, allowed, valid = _inputs()
    out, info = st(x, pos, allowed, valid, adaptive=True)
    assert (info["depth_used"] == 2).all()
    cur = x
    for i in range(2):
        cur = st.layers[i](cur, pos, allowed, valid)
    assert torch.allclose(out, st.final_norm(cur) * valid.unsqueeze(-1), atol=1e-6)


def test_uncertain_exit_heads_never_exit():
    st = _stack(max_unc=0.9)                                   # an untrained head is maximally uncertain (normalised entropy = 1)
    x, pos, allowed, valid = _inputs()
    full, _ = st(x, pos, allowed, valid)
    out, info = st(x, pos, allowed, valid, adaptive=True)
    assert (info["depth_used"] == 8).all() and torch.allclose(full, out, atol=1e-6)


def test_any_risky_token_blocks_the_exit():
    x, pos, allowed, valid = _inputs()
    assert (_stack(max_risk=0.4, risk_bias=5.0)(x, pos, allowed, valid, adaptive=True)[1]["depth_used"] == 8).all()


def test_rows_without_real_tokens_and_below_min_depth_never_exit():
    st = _stack()
    x, pos, allowed, valid = _inputs()
    valid[3] = False
    allowed = build_pattern_mask("full", pos, pos, valid, valid)
    depth = st(x, pos, allowed, valid, adaptive=True)[1]["depth_used"]
    assert depth[3] == 8 and depth[0] == 2
    st.min_depth = 5
    assert int(st(x, pos, allowed, valid, adaptive=True)[1]["depth_used"][0]) == 6


def test_exit_decision_is_independent_of_batch_composition():
    st = _stack()
    x, pos, allowed, valid = _inputs()
    batch = st(x, pos, allowed, valid, adaptive=True)[1]["depth_used"]
    for i in range(3):
        assert int(st(x[i:i + 1], pos[i:i + 1], allowed[i:i + 1], valid[i:i + 1], adaptive=True)[1]["depth_used"][0]) == int(batch[i])


def test_adaptive_inference_does_less_layer_work_than_full_depth():
    st = _stack()
    x, pos, allowed, valid = _inputs()
    calls = []
    hooks = [layer.register_forward_hook(lambda m, i, o: calls.append(i[0].shape[0])) for layer in st.layers]
    st(x, pos, allowed, valid, adaptive=True)
    adaptive_rows = sum(calls)
    calls.clear()
    st(x, pos, allowed, valid)
    assert adaptive_rows < sum(calls) == 8 * x.shape[0]
    [h.remove() for h in hooks]


def test_full_depth_pass_returns_exit_heads_for_training_and_report_summarises_depth():
    st = _stack().train()
    x, pos, allowed, valid = _inputs()
    _, info = st(x, pos, allowed, valid)
    assert len(info["exit_logits"]) == 4 and info["exit_logits"][0].shape == (6, 3) and info["risk_logits"][0].shape == (6, 24)
    (sum(l.sum() for l in info["exit_logits"]) + sum(h.sum() for h in info["halt_logits"]) + sum(r.sum() for r in info["risk_logits"])).backward()
    assert all(p.grad is not None for p in st.exits.parameters())
    rep = depth_report(torch.tensor([2, 2, 8, 8]), 8)
    assert rep["mean_depth"] == 5.0 and rep["early_exit_fraction"] == 0.5 and abs(rep["layer_fraction_saved"] - 0.375) < 1e-9


def test_binary_uncertainty_range():
    assert float(binary_uncertainty(torch.zeros(1, 3))) == 1.0 and float(binary_uncertainty(torch.full((1, 3), 12.0))) < 1e-3
