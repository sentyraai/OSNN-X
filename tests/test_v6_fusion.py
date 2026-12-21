"""Cross-modal interaction: shapes, deterministic missing evidence, reliability, running means and the XOR capability check."""
import torch

from osnn.layers.fusion.engine import MODALITIES
from osnn.v6.fusion import ADVERSARIAL, MISSING, V6_OUTCOMES, V6_PAIRS, CrossModalInteraction, LowRankBilinear, map_v5_outcomes


def _inputs(B=4, d=32, absent=()):
    torch.manual_seed(0)
    pooled = {n: torch.randn(B, d, requires_grad=True) for n in MODALITIES}
    present = {n: torch.ones(B, dtype=torch.bool) for n in MODALITIES}
    for n, rows in absent:
        present[n][rows] = False
    gates = {n: torch.sigmoid(torch.randn(B)) for n in MODALITIES}
    streams = {n: dict(tokens=torch.randn(B, 5, d), valid=torch.ones(B, 5, dtype=torch.bool), present=present[n], uncertainty=torch.rand(B, 2)) for n in MODALITIES}
    return pooled, present, gates, streams


def test_output_contract_and_gradient_flow():
    m = CrossModalInteraction(32, rank=8)
    pooled, present, gates, streams = _inputs()
    out = m(pooled, present, gates, torch.randn(4, 32), streams, {"tokens": torch.randn(4, 9, 32), "valid": torch.ones(4, 9, dtype=torch.bool)})
    P, K = len(V6_PAIRS), len(V6_OUTCOMES)
    assert out["conflict_logits"].shape == (4, P) and out["conflict_outcome_logits"].shape == (4, P, K) and out["conflict_alignment"].shape == (4, P, 2)
    (out["fused"].sum() + out["conflict_logits"].sum() + out["conflict_outcome_logits"].sum() + out["review_logits"].sum()).backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters())


def test_absent_modality_gives_deterministic_missing_evidence_never_consistent():
    m = CrossModalInteraction(32, rank=8).eval()
    pooled, present, gates, streams = _inputs(absent=[("audio", 1)])
    out = m(pooled, present, gates, torch.randn(4, 32), streams)
    k = V6_PAIRS.index(("text", "audio"))
    assert out["conflict_mask"][:, k].tolist() == [True, False, True, True] and int(out["conflict_outcome_logits"][1, k].argmax()) == MISSING
    assert float(out["conflict_outcome_logits"][1, k, 0].detach()) < -10.0
    full = m(*_inputs()[:3], torch.randn(4, 32), _inputs()[3])
    assert float(out["review_logits"][1].detach()) != float(full["review_logits"][1].detach())


def test_running_means_update_only_in_training_and_from_present_rows():
    m = CrossModalInteraction(32, rank=8)
    pooled, present, gates, streams = _inputs(absent=[("image", slice(0, 2))])
    m.train()
    m(pooled, present, gates, torch.randn(4, 32), streams)
    assert torch.allclose(m.mu[MODALITIES.index("image")], pooled["image"][2:].mean(0), atol=1e-6)
    before = m.mu.clone()
    m.eval()
    m(pooled, present, gates, torch.randn(4, 32), streams)
    assert torch.equal(before, m.mu)


def test_v5_outcome_ids_map_to_v6_vocabulary_and_keep_unlabelled_rows():
    assert map_v5_outcomes(torch.tensor([-1, 0, 1, 2, 3, 4])).tolist() == [-1, 1, 3, 4, ADVERSARIAL, ADVERSARIAL]


def test_bilinear_interaction_makes_xor_linearly_separable_and_additive_features_cannot():
    torch.manual_seed(0)
    n, d = 2000, 16
    t, m = torch.randint(0, 2, (n,)).float(), torch.randint(0, 2, (n,)).float()
    u, v = torch.randn(d), torch.randn(d)
    x, y = (2 * t - 1).unsqueeze(1) * u + 0.3 * torch.randn(n, d), (2 * m - 1).unsqueeze(1) * v + 0.3 * torch.randn(n, d)
    label, bil = (t != m).float(), LowRankBilinear(d, d, 8)

    def acc(features, params):
        lin = torch.nn.Linear(features().shape[1], 1)
        opt = torch.optim.Adam(list(lin.parameters()) + params, lr=0.05)
        for _ in range(400):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(features()).squeeze(-1), label)
            opt.zero_grad(); loss.backward(); opt.step()
        return float(((lin(features()).squeeze(-1) > 0).float() == label).float().mean())
    assert acc(lambda: torch.cat([x, y], 1), []) < 0.62 and acc(lambda: bil(x, y), list(bil.parameters())) > 0.95
