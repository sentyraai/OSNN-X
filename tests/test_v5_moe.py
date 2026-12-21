"""v5 MoE: capacity/overflow, grouped dispatch, balance maths, collapse and dead-expert monitoring."""
import math

import pytest
import torch

from osnn.layers.moe import HierarchicalMoE, ModalityMoE, OutputRouter, SparseMoE

D = 16


def test_dispatch_matches_dense_reference_and_runs_only_assigned_tokens():
    torch.manual_seed(0)
    moe = SparseMoE(D, 4, top_k=2, capacity_factor=8.0).eval()
    x = torch.randn(2, 5, D)
    out, aux = moe(x)
    flat = x.reshape(-1, D)
    probs = torch.softmax(moe.router(flat), -1)
    p, idx = probs.topk(2, -1)
    p = p / p.sum(-1, keepdim=True)
    ref = torch.zeros_like(flat)
    for t in range(flat.shape[0]):
        for j in range(2):
            ref[t] += p[t, j] * moe.experts[int(idx[t, j])](flat[t:t + 1])[0]
    assert torch.allclose(out.reshape(-1, D), ref, atol=1e-5)
    assert aux.overflow == 0
    calls = []
    for e, expert in enumerate(moe.experts):
        expert.register_forward_hook(lambda m, i, o, e=e: calls.append((e, i[0].shape[0])))
    moe(x[:, :1])  # 2 tokens only -> at most 4 expert invocations, no sentinel rows
    assert sum(n for _, n in calls) == 2 * 2


def test_capacity_overflow_is_dropped_counted_and_valid_mask_respected():
    torch.manual_seed(0)
    moe = SparseMoE(D, 4, top_k=1, capacity_factor=1.0).eval()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0] += 5.0  # every (positive-feature) token prefers expert 0
    x = torch.randn(1, 16, D).abs() + 0.5
    out, aux = moe(x)
    assert abs(float(aux.overflow) - 0.75) < 1e-6   # capacity = 16/4 = 4 of 16
    assert (out.abs().sum(-1) > 0).sum() == 4
    valid = torch.zeros(1, 16, dtype=torch.bool)
    valid[0, :8] = True
    out, aux = moe(x, valid)
    assert out[0, 8:].abs().sum() == 0 and float(aux.load.sum()) == pytest.approx(1.0, abs=1e-6)


def test_balance_loss_is_one_when_uniform_and_E_when_collapsed_and_gradient_restores_balance():
    torch.manual_seed(0)
    E = 4
    uniform = SparseMoE(D, E, top_k=1, capacity_factor=4.0).train()
    with torch.no_grad():
        uniform.router.weight.zero_()
    x = torch.randn(4, 64, D)
    # exactly uniform probabilities -> argmax ties; balance uses probs so expect P=1/E, f arbitrary
    _, aux = uniform(x)
    assert float(aux.balance_loss.detach()) == pytest.approx(1.0, abs=1e-4)
    collapsed = SparseMoE(D, E, top_k=1, capacity_factor=8.0).train()
    with torch.no_grad():
        collapsed.router.weight.zero_()
        collapsed.router.weight[0] += 0.3
    xc = torch.randn(4, 64, D).abs() + 0.5
    _, aux = collapsed(xc)
    assert float(aux.balance_loss.detach()) > 0.9 * E and aux.load[0] > 0.99
    # saturated routers have vanishing balance gradients; the router z-loss is what un-saturates them
    optimizer = torch.optim.Adam(collapsed.router.parameters(), lr=0.02)
    for _ in range(300):
        optimizer.zero_grad()
        _, aux = collapsed(xc)
        (aux.balance_loss + 0.01 * aux.z_loss).backward()
        optimizer.step()
    _, aux = collapsed(xc)
    # the Switch loss is a product f*P: it restores probability mass (entropy), which is what removes collapse
    # pressure; hard top-1 ties on near-identical inputs are not something a balance loss can split.
    assert float(aux.entropy) > 0.9 * math.log(E) and float(aux.balance_loss.detach()) < 0.6 * E


def test_monitoring_reports_dead_experts_and_entropy():
    torch.manual_seed(0)
    moe = SparseMoE(D, 4, top_k=1, capacity_factor=4.0).train()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[1] += 4.0
    for _ in range(5):
        moe(torch.randn(2, 32, D).abs() + 0.5)
    report = moe.report()
    assert set(report["dead_experts"]) == {0, 2, 3} and report["entropy"] < report["max_entropy"]


def test_hierarchical_inactive_groups_do_not_enter_balance_and_all_levels_get_gradient():
    torch.manual_seed(0)
    moe = HierarchicalMoE(D, groups=3, experts_per_group=4, top_k_groups=1, top_k_experts=2).train()
    with torch.no_grad():
        moe.group_router.weight.zero_()
        moe.group_router.weight[1] += 5.0       # only group 1 receives tokens
    x = torch.randn(2, 12, D).abs() + 0.5
    out, aux = moe(x)
    assert aux.load[1] == 1.0 and aux.load[0] == 0 and aux.load[2] == 0
    g = [n for n, p in moe.named_parameters()]
    (out.sum() + aux.balance_loss + aux.z_loss).backward()
    for name, p in moe.named_parameters():
        used = "group_router" in name or ".1." in name.replace("specialist_routers.1", ".1.").replace("experts.1", ".1.")
        if "specialist_routers.0" in name or "specialist_routers.2" in name or name.startswith(("experts.0", "experts.2")):
            assert p.grad is None or p.grad.abs().sum() == 0, name   # inactive groups: no compute, no gradient
    assert moe.specialist_routers[1].weight.grad.abs().sum() > 0
    # spec balance of the only active group is a proper Switch value (>= 1), not diluted by inactive groups
    assert float(aux.balance_loss.detach()) >= 1.0
    report = moe.report()
    assert 0 in report["dead_groups"] and 2 in report["dead_groups"]


def test_hierarchical_matches_manual_computation():
    torch.manual_seed(1)
    moe = HierarchicalMoE(D, groups=2, experts_per_group=3, top_k_groups=1, top_k_experts=1, capacity_factor=8.0).eval()
    x = torch.randn(1, 6, D)
    out, _ = moe(x)
    flat = x.reshape(-1, D)
    ref = torch.zeros_like(flat)
    gp = torch.softmax(moe.group_router(flat), -1)
    for t in range(6):
        g = int(gp[t].argmax())
        e = int(torch.softmax(moe.specialist_routers[g](flat[t:t + 1]), -1).argmax())
        ref[t] = 1.0 * moe.experts[g][e](flat[t:t + 1])[0]  # renormalised top-1 weights are exactly 1
    assert torch.allclose(out.reshape(-1, D), ref, atol=1e-5)


def test_modality_router_and_output_router():
    torch.manual_seed(0)
    mm = ModalityMoE(D, 6, 3, top_k=1, capacity_factor=4.0)
    tokens = torch.randn(2, 6, D)
    present = torch.tensor([[1, 1, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    out, aux = mm(tokens, present)
    assert torch.equal(out[~present], tokens[~present])        # missing modalities untouched
    out.sum().backward()
    router = OutputRouter(D, 3, prior=[0.65, 0.35, 1e-4])
    cands = torch.randn(2, 3, 5)
    mixed, w = router(torch.randn(2, D), cands)
    assert w.shape == (2, 3) and torch.allclose(w.sum(-1), torch.ones(2), atol=1e-5)
    assert w[:, 0].mean() > 0.55 and w[:, 2].max() < 0.01
