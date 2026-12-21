"""Open-set signals, sparsemax graph attention, the three-head combiner and the two-branch verdict policy (incl. the missing-evidence rule)."""
import torch

from osnn.v6.graphs import GraphEncoderV6, segment_sparsemax
from osnn.v6.uncertainty import (AMBIGUOUS, BENIGN, BENIGN_UNUSUAL, INSUFFICIENT, KNOWN_ATTACK, SIGNALS, UNSEEN_ATTACK, CalibratedSignalCombiner, EnsembleHeads, MultiCenterSVDD,
                                 PrototypeHead, ShiftMonitor, ShrinkageMahalanobis, VerdictPolicy, VerdictThresholds, energy_score, oas_shrinkage)


def _world(d=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(3, d, generator=g) * 3
    known = torch.cat([mu[0] + torch.randn(400, d, generator=g), mu[1] + torch.randn(150, d, generator=g), mu[2] + torch.randn(150, d, generator=g)])
    cls = torch.cat([torch.zeros(400), torch.ones(150), 2 * torch.ones(150)]).long()
    return known, cls, torch.randn(1, d, generator=g) * 3 + 7 + torch.randn(200, d, generator=g)


def _auroc(neg, pos):
    return float((pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean())


def test_mahalanobis_with_oas_shrinkage_separates_unseen_from_known():
    known, cls, unseen = _world()
    mah = ShrinkageMahalanobis(12)
    mah.fit(known, cls)
    assert 0.0 <= mah.rho <= 1.0 and bool(mah.fitted) and _auroc(mah(known), mah(unseen)) > 0.99
    cov, rho = oas_shrinkage(torch.randn(50, 20))
    assert torch.linalg.eigvalsh(cov).min() > 0 and 0.0 <= rho <= 1.0


def test_multi_center_svdd_distance_and_shift_monitor():
    known, cls, unseen = _world()
    svdd = MultiCenterSVDD(12, 8, 3)
    svdd.fit_reference(known[cls == 0])
    assert _auroc(svdd.distance(svdd.embed(known[cls == 0])), svdd.distance(svdd.embed(unseen))) > 0.95
    sm = ShiftMonitor(12, 256)
    sm.fit_reference(known, batch_size=32, n_boot=40)
    assert not sm.batch_drift(known[torch.randperm(700)[:32]])["drift"] and sm.batch_drift(known[:32] + 1.5)["drift"]


def test_energy_prototype_and_ensemble_heads():
    assert float(energy_score(torch.tensor([[8.0, 0.0, 0.0]]))) < float(energy_score(torch.tensor([[0.1, 0.0, 0.0]])))
    x = torch.randn(5, 32)
    logits, dist, emb = PrototypeHead(32, 3, 2)(x)
    assert logits.shape == (5, 3) and (dist >= 0).all() and (dist <= 2).all() and emb.shape[0] == 5
    members, mean, epistemic = EnsembleHeads(32, 3, 4)(x)
    assert members.shape == (4, 5, 3) and mean.shape == (5, 3) and (epistemic >= 0).all() and (epistemic <= 1.0001).all()


def _dense_sparsemax(z):
    zs, _ = z.sort(descending=True)
    k, cs = torch.arange(1, z.numel() + 1, dtype=z.dtype), zs.cumsum(0)
    kk = (1 + k * zs > cs).sum()
    return (z - (cs[kk - 1] - 1) / kk).clamp_min(0)


def test_segment_sparsemax_matches_dense_reference_and_normalises_with_empty_segments():
    torch.manual_seed(0)
    idx, sc = torch.randint(0, 25, (60,)), torch.randn(60, 3) * 2
    out = segment_sparsemax(sc, idx, 25)
    for s in range(25):
        for h in range(3):
            if (idx == s).any():
                assert torch.allclose(out[idx == s, h], _dense_sparsemax(sc[idx == s, h]), atol=1e-5) and abs(float(out[idx == s, h].sum()) - 1.0) < 1e-5
    assert float((out == 0).float().mean()) > 0.2


def test_graph_encoder_v6_trust_branch_starts_neutral():
    from osnn.layers.graphs import agent_relation_classes
    kw = dict(dropout=0.0, norm="rmsnorm", ffn="swiglu", expansion=2.0, causal_hops=2, temporal_layers=1, graph_latents=2)
    torch.manual_seed(0)
    enc = GraphEncoderV6(20, 32, 4, 2, agent_relation_classes(), adaptive=False, trust=True, **kw).eval()
    B, N = 2, 5
    args = (torch.randn(B, N, 20), torch.ones(B, N, dtype=torch.bool), torch.tensor([[[0, 2], [1, 2], [2, 3], [3, 4], [2, 4]]] * B), torch.tensor([[2, 4, 0, 8, 5]] * B),
            torch.ones(B, 5, dtype=torch.bool), torch.arange(N).float().repeat(B, 1), torch.ones(B, N, dtype=torch.bool))
    base = GraphEncoderV6(20, 32, 4, 2, agent_relation_classes(), adaptive=False, trust=False, **kw).eval()
    base.load_state_dict({k: v for k, v in enc.state_dict().items() if "trust" not in k and "kappa" not in k and "escalate" not in k})
    assert torch.allclose(enc(*args)["graph_vector"], base(*args)["graph_vector"], atol=1e-5)


def _signal_world(n=900, seed=0):
    g = torch.Generator().manual_seed(seed)
    kind = torch.randint(0, 4, (n,), generator=g)           # 0 benign, 1 known attack, 2 unseen attack, 3 benign unusual
    S = torch.randn(n, len(SIGNALS), generator=g) * 0.4
    S[:, 0] += 2.5 * (kind == 1).float()
    S[:, 3] += 2.5 * ((kind == 2) | (kind == 3)).float()
    S[:, 8] += 2.0 * (kind == 2).float()
    return S, ((kind == 1) | (kind == 2)).long(), ((kind == 2) | (kind == 3)).long(), kind


def test_three_head_combiner_is_monotone_and_the_two_branch_policy_separates_the_five_states():
    S, y_att, y_nov, kind = _signal_world()
    comb = CalibratedSignalCombiner().fit(S, y_att, y_nov)
    assert bool(comb.fitted) and all(bool((torch.nn.functional.softplus(getattr(comb, f"w_{h}")) >= 0).all()) for h in comb.HEADS)
    base, higher = S[:1].clone(), S[:1].clone()
    higher[0, 0] += 1.0
    assert float(comb(higher)["p_attack_known"].detach()) >= float(comb(base)["p_attack_known"].detach())
    out, policy, inn = comb(S), VerdictPolicy(), y_nov == 0
    policy.fit_thresholds(out["p_attack_known"].detach()[inn], y_att[inn], out["p_attack_novel"].detach()[~inn], y_att[~inn], 0.05, 0.05)
    policy.t.tau_novel = float(out["p_novel"].detach()[inn].quantile(0.95))
    st = policy(out["p_attack_known"].detach(), out["p_attack_novel"].detach(), out["p_novel"].detach(), torch.zeros(len(S)), torch.ones(len(S), dtype=torch.bool))
    frac = lambda k, s_: float((st[kind == k] == s_).float().mean())
    assert frac(0, BENIGN) > 0.8 and frac(1, KNOWN_ATTACK) > 0.8 and frac(2, UNSEEN_ATTACK) > 0.6 and frac(3, BENIGN_UNUSUAL) > 0.6
    assert frac(2, BENIGN) < 0.05 and frac(1, BENIGN) < 0.05


def test_incomplete_evidence_is_never_a_clean_verdict():
    S, y_att, y_nov, _ = _signal_world(200)
    out = CalibratedSignalCombiner().fit(S, y_att, y_nov)(S)
    inc = VerdictPolicy()(out["p_attack_known"].detach(), out["p_attack_novel"].detach(), out["p_novel"].detach(), torch.zeros(len(S)), torch.zeros(len(S), dtype=torch.bool))
    assert (inc == INSUFFICIENT).all() and not (inc == BENIGN).any() and not (inc == BENIGN_UNUSUAL).any()


def test_verdict_state_machine_edges():
    pol = VerdictPolicy(VerdictThresholds(0.9, 0.1, 0.5, 0.5, 0.9, 0.1, True))
    one = lambda pk, pu, pn, ep=0.0, ok=True: int(pol(torch.tensor([pk]), torch.tensor([pu]), torch.tensor([pn]), torch.tensor([ep]), torch.tensor([ok])))
    assert one(0.99, 0.5, 0.1) == KNOWN_ATTACK and one(0.02, 0.5, 0.1) == BENIGN and one(0.5, 0.5, 0.1) == AMBIGUOUS
    assert one(0.99, 0.95, 0.9) == UNSEEN_ATTACK and one(0.99, 0.02, 0.9) == BENIGN_UNUSUAL and one(0.99, 0.5, 0.9) == AMBIGUOUS
    assert one(0.99, 0.5, 0.1, ep=0.9) == AMBIGUOUS and one(0.02, 0.5, 0.1, ok=False) == INSUFFICIENT


def test_combiner_can_be_fitted_after_the_model_froze_it_against_sgd_and_stays_frozen_afterwards():
    comb = CalibratedSignalCombiner()
    comb.requires_grad_(False)
    S, y_att, _, _ = _signal_world(200)
    comb.fit(S, y_att)
    assert bool(comb.fitted) and not any(p.requires_grad for p in comb.parameters()) and float(comb(S[y_att == 1])["p_attack_known"].mean()) > float(comb(S[y_att == 0])["p_attack_known"].mean())
