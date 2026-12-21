"""Boundary-aware hierarchy: explicit hints, absolute evidence spans, padding invariance, gradients."""
import torch

from osnn.v6.hierarchical import BoundaryAwareHierarchy, boundary_hints_from_segments, level_caps, merge_hints


def _run(hier, N=3, T=24, offset=100, hints=None, valid=None, seed=0):
    torch.manual_seed(seed)
    h = torch.randn(N, T, 32, requires_grad=True)
    valid = torch.ones(N, T, dtype=torch.bool) if valid is None else valid
    return h, valid, hier(h, valid, torch.arange(T).expand(N, T) + offset, hints)


def test_caps_follow_the_requested_ratio_and_never_reach_zero():
    assert level_caps(512, 3, 4) == [128, 32, 8] and level_caps(8, 3, 4) == [2, 1, 1]


def test_hints_force_segment_ends_and_spans_keep_absolute_token_indices():
    hier = BoundaryAwareHierarchy(32, 24, 3, 2).eval()
    hints = torch.zeros(3, 24, dtype=torch.long)
    hints[:, 7], hints[:, 15] = 2, 3
    h, valid, (summary, levels, h_td, lv, report) = _run(hier, hints=hints)
    assert lv[0]["start"][0][:3].tolist() == [100, 108, 116] and lv[0]["end_idx"][0][:3].tolist() == [108, 116, 124]
    assert levels[0][1][0].sum() == 3 and report["overflow_units"] == 0
    assert lv[1]["start"][0][:2].tolist() == [100, 108] and lv[1]["end_idx"][0][:2].tolist() == [108, 116]
    assert lv[2]["start"][0][:2].tolist() == [100, 116] and lv[2]["end_idx"][0][:2].tolist() == [116, 124]
    assert summary.shape == (3, 32) and h_td.shape == h.shape


def test_segments_cover_every_valid_token_exactly_once():
    hier = BoundaryAwareHierarchy(32, 24, 3, 3).eval()
    hints = torch.zeros(3, 24, dtype=torch.long)
    hints[:, 4], hints[:, 9], hints[:, 20] = 1, 1, 2
    valid = torch.ones(3, 24, dtype=torch.bool)
    valid[1, 18:] = False
    _, valid, (_, _, _, lv, _) = _run(hier, hints=hints, valid=valid)
    for row in range(3):
        spans = [(int(a), int(b)) for a, b, ok in zip(lv[0]["start"][row], lv[0]["end_idx"][row], lv[0]["valid"][row]) if ok]
        assert sorted(i for a, b in spans for i in range(a - 100, b - 100)) == list(range(int(valid[row].sum())))


def test_padding_does_not_change_real_segments_or_vectors():
    hier = BoundaryAwareHierarchy(32, 24, 3, 3).eval()
    torch.manual_seed(0)
    h, idx = torch.randn(1, 24, 32), torch.arange(24).unsqueeze(0)
    hints = torch.zeros(1, 24, dtype=torch.long)
    hints[0, 5] = 2
    valid = torch.ones(1, 24, dtype=torch.bool)
    valid[:, 12:] = False
    padded, short = hier(h, valid, idx, hints), hier(h[:, :12], valid[:, :12], idx[:, :12], hints[:, :12])
    assert torch.allclose(padded[0], short[0], atol=1e-5)


def test_overflow_is_reported_not_silent():
    hier = BoundaryAwareHierarchy(32, 24, 3, 3).eval()
    _, _, (_, _, _, lv, report) = _run(hier, N=2, hints=torch.ones(2, 24, dtype=torch.long))
    assert report["overflow_units"] > 0 and int(lv[0]["valid"].sum(1).max()) == hier.caps[0]


def test_learned_boundaries_receive_gradient():
    hier = BoundaryAwareHierarchy(32, 24, 3, 3).train()
    h, valid, (summary, levels, h_td, lv, _) = _run(hier)
    (summary.sum() + h_td.sum() + sum(v.sum() for v, _ in levels)).backward()
    assert float(hier.boundary[0].weight.grad.abs().sum()) > 0 and torch.isfinite(h.grad).all() and all(p.grad is not None for p in hier.parameters())


def test_segment_ids_create_message_level_hints():
    seg = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2]])
    hints = boundary_hints_from_segments(seg, torch.ones(1, 8, dtype=torch.bool), 3)
    assert hints[0].tolist() == [0, 0, 3, 0, 3, 0, 0, 0] and merge_hints(None, None) is None
    assert merge_hints(hints, torch.full_like(hints, 1)).tolist() == [[1, 1, 3, 1, 3, 1, 1, 1]]
