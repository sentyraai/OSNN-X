"""Capacity-aware routing with overflow recovery, adaptive top-k, hierarchical security experts, modality-level experts, monitoring."""
import torch

from osnn.v6.experts import SECURITY_GROUPS, RobustSparseMoE, SecurityExpertMoE, fill_slots, specialization_report


def _skewed(n=32, extra=3):
    pref = torch.cat([torch.zeros(n, 1, 1, dtype=torch.long), torch.tensor([1, 2, 3][:extra]).view(1, 1, extra).expand(n, 1, extra)], -1)
    return pref, torch.rand(n, 1, 1 + extra), torch.ones(n, 1, dtype=torch.bool)


def test_capacity_is_never_exceeded_and_recovery_removes_drops():
    pref, prio, need = _skewed()
    no_rec, _, _, rec0 = fill_slots(pref, prio, need, 4, 10, recovery=False)
    rec, _, _, rec1 = fill_slots(pref, prio, need, 4, 10, recovery=True)
    for acc in (no_rec, rec):
        assert int(torch.bincount(acc[acc >= 0], minlength=4).max()) <= 10
    assert int((no_rec < 0).sum()) == 22 and int((rec < 0).sum()) == 0 and rec1 == 22 and rec0 == 0


def test_highest_priority_assignments_win_the_queue():
    prio = torch.tensor([0.1, 0.9, 0.5, 0.2, 0.8, 0.3]).view(6, 1, 1)
    acc = fill_slots(torch.zeros(6, 1, 1, dtype=torch.long), prio, torch.ones(6, 1, dtype=torch.bool), 2, 2, recovery=False)[0]
    assert set(torch.nonzero(acc[:, 0] >= 0).flatten().tolist()) == {1, 4}


def test_capacity_fill_accepts_bfloat16_router_probabilities_without_dtype_mismatch():
    from osnn.v6.experts import fill_slots

    pref = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long)
    prio = torch.tensor([[[0.8, 0.2], [0.7, 0.3]]], dtype=torch.bfloat16)
    need = torch.ones((1, 2), dtype=torch.bool)
    expert, priority, first_ok, recovered = fill_slots(pref, prio, need, num_experts=2, capacity=2, recovery=True)
    assert expert.shape == (1, 2) and priority.dtype == torch.float32
    assert first_ok == 2 and recovered == 0 and torch.isfinite(priority).all()


def test_zero_initialised_moe_is_identity_and_becomes_active_after_the_scale_moves():
    m = RobustSparseMoE(32, 4, 2)
    x, valid = torch.randn(2, 8, 32), torch.ones(2, 8, dtype=torch.bool)
    assert float(m(x, valid)[0].abs().max().detach()) == 0.0
    m.out_scale.data.fill_(1.0)
    out, aux = m(x, valid)
    (out.sum() + aux.balance_loss + aux.z_loss).backward()
    assert float(out.abs().max().detach()) > 0 and float(m.router.proj.weight.grad.abs().sum().detach()) > 0 and sum(float(e.w_gateup.weight.grad.abs().sum().detach()) > 0 for e in m.experts) >= 2


def test_adaptive_topk_uses_fewer_experts_when_the_router_is_confident():
    m = RobustSparseMoE(16, 4, 3, adaptive_topk=True, mass=0.6, semantic=False)
    m.router.proj.weight.data.zero_()
    m.router.proj.weight.data[0, :] = 5.0
    assert float(m(torch.ones(1, 6, 16))[1].k_mean) == 1.0
    m.router.proj.weight.data.zero_()
    assert float(m(torch.ones(1, 6, 16))[1].k_mean) >= 2.0


def test_padding_rows_are_ignored_by_routing_and_output():
    m = RobustSparseMoE(32, 4, 2, output_scale_init=1.0).eval()
    valid = torch.ones(1, 10, dtype=torch.bool)
    valid[:, 6:] = False
    assert float(m(torch.randn(1, 10, 32), valid)[0][:, 6:].abs().max().detach()) == 0.0


def test_security_experts_have_thirteen_named_groups_and_route_without_reading_the_names():
    assert len(SECURITY_GROUPS) == 13 and "unknown_threat" in SECURITY_GROUPS and "mcp_skills_injection" in SECURITY_GROUPS
    m = SecurityExpertMoE(32, 13, 2, 2, 1, context_dim=7, output_scale_init=1.0)
    x = torch.randn(16, 1, 32, requires_grad=True)
    out, aux = m(x, None, torch.rand(16, 7))
    (out.sum() + aux.balance_loss + aux.group_balance_loss + aux.z_loss).backward()
    assert out.shape == x.shape and aux.group_probs.shape == (16, 13) and abs(float(aux.group_load.sum()) - 1.0) < 1e-5
    assert float(m.group_router.proj.weight.grad.abs().sum()) > 0 and float(m.expert_router.proj.weight.grad.abs().sum()) > 0 and m.names == SECURITY_GROUPS


def test_capacity_recovery_rebalances_served_load_but_the_monitor_still_reports_the_collapsed_router():
    m = RobustSparseMoE(16, 4, 1, adaptive_topk=False, semantic=False, shared_expert=False, output_scale_init=1.0)
    m.router.proj.weight.data.zero_()
    m.router.proj.weight.data[0, :] = 3.0
    m.train()
    for _ in range(25):
        m(torch.randn(2, 8, 16).abs() + 1.0)
    rep = m.report()
    assert rep["preferred_load"][0] > 0.99 and rep["load"][0] < 0.6 and rep["recovered"] > 0.3 and rep["collapsed"] and set(rep["dead_experts"]) == {1, 2, 3}


def test_specialization_report_detects_alignment_and_chance():
    fam = torch.randint(0, 4, (400,))
    aligned, chance = specialization_report(fam * 2, fam, 13, 4), specialization_report(torch.randint(0, 13, (400,)), fam, 13, 4)
    assert aligned["nmi"] > 0.99 and chance["nmi"] < 0.1 and all(v["purity"] == 1.0 for v in aligned["per_family"].values())


def test_modality_level_moe_routes_with_a_modality_one_hot_and_trains():
    from v6_helpers import full_inputs, tiny_model
    m = tiny_model(moe_levels=["chunk", "modality", "specialist", "output"]).train()
    out = m(**full_inputs())
    (out["logits"].sum() + out["expert_balance_loss"]).backward()
    assert isinstance(m.modality_moe, RobustSparseMoE) and float(m.modality_moe.router.ctx.weight.grad.abs().sum()) > 0 and any(r["name"] == "modality" for r in m.routing_report()["moe"])
