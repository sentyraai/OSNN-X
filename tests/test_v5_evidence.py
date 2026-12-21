"""Evidence layer: IG completeness, planted-signal localisation, occlusion consistency, agreement metrics, causal paths."""
import math

import pytest
import torch

from osnn.v5.evidence import (agent_graph_evidence, audio_segment_attribution, chunk_occlusion, deletion_curve,
                              evidence_agreement, image_region_attribution, integrated_gradients, text_attribution,
                              top_causal_paths, video_frame_attribution)
from tests.v5_helpers import full_inputs, tiny_model


def test_integrated_gradients_is_exact_on_a_planted_signal_and_complete():
    w = torch.zeros(1, 12)
    w[0, 4:7] = torch.tensor([2.0, -3.0, 5.0])
    x = torch.randn(1, 12)
    attr, f_x, f_base = integrated_gradients(lambda p: (p * w).sum(-1) + 0.3 * (p ** 2 * w.abs()).sum(-1), x, steps=64)
    assert attr[0, :4].abs().max() < 1e-6 and attr[0, 7:].abs().max() < 1e-6     # nothing outside the planted span
    assert attr[0, 4:7].abs().min() > 1e-4
    assert abs(float(attr.sum()) - (f_x - f_base)) < 1e-4                         # completeness


def test_text_attribution_on_the_model_is_complete_finite_and_position_mapped():
    model = tiny_model(modalities=[], evidence_tokens=2)
    ids = torch.randint(1, 500, (1, 150))
    report = text_attribution(model, ids, target=1, steps=24)
    assert report.items["token_attribution"].shape == (1, 150) and torch.isfinite(report.items["token_attribution"]).all()
    assert report.items["chunk_attribution"].shape[1] == 3 and report.completeness["relative_gap"] < 0.35
    assert report.coverage["modalities_present"]["text"] and any("attention weights" in c for c in report.caveats)
    # IG error is not monotone in the step count for a deep nonlinear net, but it must be small when steps are ample
    assert text_attribution(model, ids, target=1, steps=96).completeness["relative_gap"] < 0.1


def test_chunk_occlusion_matches_manual_removal_and_flags_undefined_cases():
    model = tiny_model(modalities=[]).eval()
    ids = torch.randint(1, 500, (1, 128))
    drops = chunk_occlusion(model, ids, target=0)
    assert drops.shape == (1, 2)
    mask = torch.ones_like(ids)
    mask[0, 64:] = 0
    with torch.no_grad():
        manual = model(ids, torch.ones_like(ids))["logits"][0, 0] - model(ids, mask)["logits"][0, 0]
    assert torch.allclose(drops[0, 1], manual, atol=1e-5)
    single = chunk_occlusion(model, ids[:, :40], target=0)
    assert torch.isnan(single).all()                                               # removing the only chunk is undefined


def test_modality_attributions_have_the_expected_axes():
    model = tiny_model()
    inputs = full_inputs(1)
    kwargs = {k: v for k, v in inputs.items()}
    ids, mask = kwargs.pop("token_ids"), kwargs.pop("attention_mask")
    call = {"token_ids": ids, "attention_mask": mask, **kwargs}
    image = image_region_attribution(model, call, target=0, steps=4)
    assert image.items["region_attribution"].shape == (1, model.opts.vision_region_grid ** 2)
    audio = audio_segment_attribution(model, call, target=0, steps=4, bin_samples=1600)
    assert audio.items["bin_attribution"].shape[1] == math.ceil(6000 / 1600)
    video = video_frame_attribution(model, call, target=0, steps=2)
    assert video.items["frame_attribution"].shape == (1, 3) and video.items["timestamps"].shape == (1, 3)
    graph = agent_graph_evidence(model, call, target=0, steps=4)
    assert graph.items["event_attribution"].shape == (1, 5) and graph.items["edge_attribution"].shape == (1, 5)
    for path in graph.items["causal_paths"][0]:
        assert path["nodes"][0] != path["nodes"][-1]
    assert any("temporal proximity" in c for c in graph.caveats)


def test_causal_paths_never_use_sequential_edges_and_agreement_metrics():
    edges = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]])
    scores = torch.tensor([1.0, 2.0, 0.5, 10.0])
    causal = torch.tensor([True, True, True, False])                  # the strongest edge is sequential only
    paths = top_causal_paths(edges, scores, causal, k=2)
    assert paths[0]["nodes"] == [0, 1, 2, 3] and all(p["nodes"] != [0, 3] for p in paths)
    attribution = torch.zeros(40)
    attribution[10:14] = 5.0
    perfect = evidence_agreement(attribution, [(10, 14)])
    assert perfect["precision_at_k"] == 1.0 and perfect["auroc"] == 1.0 and perfect["top_k_iou"] == 1.0
    wrong = evidence_agreement(torch.flip(attribution, [0]), [(10, 14)])
    assert wrong["precision_at_k"] == 0.0 and wrong["auroc"] < 0.5          # ties with zeros count half
    flat = evidence_agreement(torch.zeros(40), [(10, 14)])
    assert flat["auroc"] == 0.5


def test_deletion_curve_distinguishes_informative_from_random_attribution():
    model = tiny_model(modalities=[])
    ids = torch.randint(1, 500, (1, 128))
    informative = text_attribution(model, ids, target=1, steps=16).items["token_attribution"]
    curve = deletion_curve(model, ids, informative, target=1)
    assert curve["fractions"] == [0.0, 0.1, 0.25, 0.5] and abs(curve["top"][0] - curve["random"][0]) < 1e-6
    assert math.isfinite(curve["faithfulness_gap"])
