"""v5 graph layers: sparse message passing, direction, causality classes, time validity, evidence."""
import pytest
import torch

from osnn.layers.graphs import (CAUSAL, CORRELATIONAL, SEQUENTIAL, GraphEncoderV5, RelationalGraphAttentionLayer,
                                agent_relation_classes, build_edge_batch, provenance_relation_classes,
                                segment_softmax)
from osnn.agent_features import AGENT_RELATIONS
from osnn.provenance import RELATION_TYPES

D = 32


def make_encoder(kind="agent", **kw):
    torch.manual_seed(0)
    classes = agent_relation_classes() if kind == "agent" else provenance_relation_classes()
    return GraphEncoderV5(20 if kind == "agent" else 26, D, 4, 2, classes, causal_hops=2, **kw).eval()


def graph(nodes=5, edges=((0, 1, "caused_by"), (1, 2, "triggers"), (2, 3, "sequence"), (0, 4, "calls")),
          feat_dim=20, seed=0, relations=AGENT_RELATIONS):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(1, nodes, feat_dim, generator=g)
    ei = torch.tensor([[[s, t] for s, t, _ in edges]])
    et = torch.tensor([[relations[r] if isinstance(relations, dict) else relations.index(r) for _, _, r in edges]])
    return dict(features=feats, node_mask=torch.ones(1, nodes, dtype=torch.bool), edge_index=ei, edge_types=et,
                edge_mask=torch.ones(1, len(edges), dtype=torch.bool), timestamps=torch.arange(nodes).float().unsqueeze(0) * 10,
                timestamp_mask=torch.ones(1, nodes, dtype=torch.bool))


def test_segment_softmax_matches_dense_reference():
    torch.manual_seed(1)
    scores, index = torch.randn(7, 3), torch.tensor([0, 0, 1, 2, 2, 2, 4])
    out = segment_softmax(scores, index, 5)
    for seg in (0, 1, 2, 4):
        rows = index == seg
        assert torch.allclose(out[rows], torch.softmax(scores[rows], dim=0), atol=1e-6)


def test_edge_validation_and_padded_endpoint_edges_are_dropped():
    nm = torch.ones(1, 4, dtype=torch.bool)
    nm[0, 3] = False
    with pytest.raises(ValueError, match="outside the node range"):
        build_edge_batch(torch.tensor([[[0, 9]]]), torch.tensor([[0]]), torch.ones(1, 1, dtype=torch.bool), nm, 16)
    with pytest.raises(ValueError, match="relation type"):
        build_edge_batch(torch.tensor([[[0, 1]]]), torch.tensor([[99]]), torch.ones(1, 1, dtype=torch.bool), nm, 16)
    with pytest.raises(ValueError, match="evidence"):
        build_edge_batch(torch.tensor([[[0, 1]]]), torch.tensor([[0]]), torch.ones(1, 1, dtype=torch.bool), nm, 16,
                         torch.tensor([[2.0]]))
    batch = build_edge_batch(torch.tensor([[[0, 1], [1, 3]]]), torch.tensor([[0, 0]]),
                             torch.ones(1, 2, dtype=torch.bool), nm, 16)
    assert batch.count == 1 and batch.dropped == 1


def test_message_passing_is_local_and_direction_sensitive():
    torch.manual_seed(0)
    layer = RelationalGraphAttentionLayer(D, 4, 16, "rmsnorm", "swiglu", 2.0, 0.0, 0.5, 1.0).eval()
    h = torch.randn(1, 4, D)
    nm = torch.ones(1, 4, dtype=torch.bool)
    edges = build_edge_batch(torch.tensor([[[0, 1]]]), torch.tensor([[2]]), torch.ones(1, 1, dtype=torch.bool), nm, 16)
    feats = [torch.zeros(1, D), torch.zeros(1, D)]
    base = layer(h, edges, feats)
    h2 = h.clone()
    h2[0, 0] += 1.0  # perturb the edge source
    shifted = layer(h2, edges, feats)
    assert (shifted[0, 1] - base[0, 1]).abs().max() > 1e-4          # dst receives the message
    assert (shifted[0, 3] - base[0, 3]).abs().max() < 1e-7          # unconnected node is untouched
    assert (shifted[0, 2] - base[0, 2]).abs().max() < 1e-7
    # perturb the destination: with separate in/out projections the source reacts through the reverse path
    h3 = h.clone()
    h3[0, 1] += 1.0
    assert (layer(h3, edges, feats)[0, 0] - base[0, 0]).abs().max() > 1e-4
    reversed_edges = build_edge_batch(torch.tensor([[[1, 0]]]), torch.tensor([[2]]), torch.ones(1, 1, dtype=torch.bool), nm, 16)
    assert not torch.allclose(layer(h, reversed_edges, feats), base, atol=1e-5)


def test_encoder_is_invariant_to_edge_order_padding_and_node_relabelling():
    enc = make_encoder()
    g = graph()
    with torch.no_grad():
        ref = enc(**g)
        order = torch.tensor([3, 1, 0, 2])
        shuffled = dict(g, edge_index=g["edge_index"][:, order], edge_types=g["edge_types"][:, order],
                        edge_mask=g["edge_mask"][:, order])
        assert torch.allclose(ref["graph_vector"], enc(**shuffled)["graph_vector"], atol=1e-5)
        padded = dict(
            features=torch.cat([g["features"], torch.randn(1, 3, 20) * 9], 1),
            node_mask=torch.cat([g["node_mask"], torch.zeros(1, 3, dtype=torch.bool)], 1),
            edge_index=torch.cat([g["edge_index"], torch.tensor([[[0, 6], [7, 1]]])], 1),
            edge_types=torch.cat([g["edge_types"], torch.tensor([[1, 1]])], 1),
            edge_mask=torch.cat([g["edge_mask"], torch.ones(1, 2, dtype=torch.bool)], 1),
            timestamps=torch.cat([g["timestamps"], torch.full((1, 3), 5e5)], 1),
            timestamp_mask=torch.cat([g["timestamp_mask"], torch.ones(1, 3, dtype=torch.bool)], 1))
        out = enc(**padded)
        assert out["dropped_edges"] == 2
        assert torch.allclose(ref["graph_vector"], out["graph_vector"], atol=1e-5)
        assert torch.allclose(ref["nodes"], out["nodes"][:, :5], atol=1e-5)
        perm = torch.tensor([2, 4, 0, 3, 1])  # new index i holds old node perm[i]
        inverse = perm.argsort()
        relabelled = dict(g, features=g["features"][:, perm], edge_index=inverse[g["edge_index"]],
                          timestamps=g["timestamps"][:, perm])
        out = enc(**relabelled)
        assert torch.allclose(ref["nodes"][:, perm], out["nodes"], atol=1e-5)
        assert torch.allclose(ref["graph_vector"], out["graph_vector"], atol=1e-5)


def test_causal_sequential_and_correlational_streams_stay_separate():
    enc = make_encoder("provenance")
    rel = list(RELATION_TYPES)
    base = graph(5, ((0, 1, "derived_from"), (1, 2, "caused_by")), 26, relations=rel)
    with_corr = graph(5, ((0, 1, "derived_from"), (1, 2, "caused_by"), (3, 4, "correlated_with")), 26, relations=rel)
    with_corr["features"] = base["features"]
    with torch.no_grad():
        a, b = enc(**base), enc(**with_corr)
        assert torch.equal(a["contexts"]["causal"], b["contexts"]["causal"]) or \
            torch.allclose(a["contexts"]["causal"], b["contexts"]["causal"], atol=1e-6)
        assert a["contexts"]["correlational"].abs().sum() == 0 and b["contexts"]["correlational"].abs().sum() > 0
        # timestamps never create causal context: its support (which nodes have ancestors) depends on edges only
        for stamps in (base["timestamps"], base["timestamps"] * 0 + 3.0, base["timestamps"].flip(1)):
            ctx = enc(**dict(base, timestamps=stamps))["contexts"]["causal"][0].abs().sum(-1)
            assert (ctx > 0).tolist() == [False, True, True, False, False]
            no_edges = dict(base, timestamps=stamps, edge_mask=torch.zeros_like(base["edge_mask"]))
            assert enc(**no_edges)["contexts"]["causal"].abs().sum() == 0  # tight temporal order, still no edge
    agent = make_encoder("agent")
    seq = graph(4, ((0, 1, "sequence"), (1, 2, "precedes")))
    with torch.no_grad():
        out = agent(**seq)
    assert out["contexts"]["causal"].abs().sum() == 0 and out["contexts"]["sequential"].abs().sum() > 0
    assert provenance_relation_classes()[rel.index("correlated_with")] == CORRELATIONAL
    assert agent_relation_classes()[AGENT_RELATIONS["sequence"]] == SEQUENTIAL
    assert agent_relation_classes()[AGENT_RELATIONS["caused_by"]] == CAUSAL


def test_unknown_timestamp_differs_from_zero_timestamp_and_evidence_downweights_edges():
    enc = make_encoder()
    g = graph()
    with torch.no_grad():
        known_zero = dict(g, timestamps=torch.zeros(1, 5), timestamp_mask=torch.ones(1, 5, dtype=torch.bool))
        unknown = dict(g, timestamps=torch.zeros(1, 5), timestamp_mask=torch.zeros(1, 5, dtype=torch.bool))
        assert not torch.allclose(enc(**known_zero)["graph_vector"], enc(**unknown)["graph_vector"], atol=1e-5)
        two_in = graph(4, ((0, 2, "caused_by"), (1, 2, "caused_by")))
        strong_only = dict(two_in, edge_mask=torch.tensor([[True, False]]))
        weak = enc(**two_in, edge_evidence=torch.tensor([[1.0, 1e-4]]))
        alone = enc(**strong_only)
        equal = enc(**two_in, edge_evidence=torch.tensor([[1.0, 1.0]]))
        d_weak = (weak["nodes"][0, 2] - alone["nodes"][0, 2]).abs().max()
        d_equal = (equal["nodes"][0, 2] - alone["nodes"][0, 2]).abs().max()
        assert d_weak < 1e-2 and d_equal > 10 * d_weak, (float(d_weak), float(d_equal))


@pytest.mark.parametrize("kind", ["agent", "provenance"])
def test_every_graph_parameter_receives_gradient(kind):
    enc = make_encoder(kind).train()
    if kind == "agent":
        g = graph(6, ((0, 1, "caused_by"), (1, 2, "triggers"), (2, 3, "sequence"), (3, 4, "sequence"),
                      (4, 5, "calls"), (0, 5, "precedes")))
    else:
        rel = list(RELATION_TYPES)
        g = graph(6, ((0, 1, "derived_from"), (1, 2, "caused_by"), (2, 3, "correlated_with"),
                      (3, 4, "correlated_with"), (4, 5, "quoted_from"), (0, 5, "forwarded_to")), 26, relations=rel)
    out = enc(**g)
    (out["graph_vector"].sum() + out["nodes"].square().sum()).backward()
    dead = [n for n, p in enc.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
            or p.grad.abs().sum() == 0]
    # second-hop step weights of a class can only learn where a 2-hop path of that class exists
    dead = [n for n in dead if not (n.startswith("causal.step") and n.endswith(".1.weight"))]
    assert not dead, dead
