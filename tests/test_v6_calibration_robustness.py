"""A signal that never varies on the calibration data must not control verdicts later."""
import torch

from osnn.v6.uncertainty import SIGNALS, CalibratedSignalCombiner


def _fit(constant_name, constant=-10.0, seed=0):
    torch.manual_seed(seed)
    n = 400
    y = (torch.arange(n) % 2).float()
    novel = (torch.arange(n) % 8 >= 6).long()
    s = torch.randn(n, len(SIGNALS)) + y[:, None]
    i = SIGNALS.index(constant_name)
    s[:, i] = constant                     # e.g. conflict on a text-only calibration set
    combiner = CalibratedSignalCombiner()
    combiner.fit(s, y, novel)
    return combiner, s, i


def test_constant_signal_deviation_leaves_probabilities_unchanged():
    combiner, s, i = _fit("conflict")
    probe = s[:16].clone()
    before = combiner(probe)
    probe[:, i] = 0.0                      # a later multimodal input
    after = combiner(probe)
    for key in ("p_novel", "p_attack_known", "p_attack"):
        assert torch.allclose(before[key], after[key], atol=1e-6), key


def test_signal_constant_only_on_benign_keeps_a_usable_scale():
    torch.manual_seed(1)
    n = 400
    y = (torch.arange(n) % 2).float()
    s = torch.randn(n, len(SIGNALS)) + y[:, None]
    i = SIGNALS.index("conflict")
    s[:, i] = y * (torch.arange(n) % 4 == 1).float()     # zero on every benign row, sometimes 1 on attacks
    combiner = CalibratedSignalCombiner()
    combiner.fit(s, y)
    assert combiner.scale[i] > 0.05
    assert torch.isfinite(combiner(s)["p_attack"]).all()


def test_state_dict_layout_is_unchanged():
    assert set(CalibratedSignalCombiner().state_dict()) == {
        "w_novel", "b_novel", "w_known", "b_known", "w_unseen", "b_unseen", "mean", "scale", "fitted"}
