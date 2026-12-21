#!/usr/bin/env python3
"""Which v5 branches actually receive training signal from the REAL data path (dataset -> collator -> loss)?

Builds a model, feeds one collated batch containing every supported modality and label kind, back-propagates
the full v5 loss and reports, per top-level module, the fraction of parameters with a non-zero gradient.
A branch with no gradient is reported as IMPLEMENTED_NOT_TRAINED. Conditional sparsity (e.g. 2-hop path weights
without a 2-hop path in the batch, MoE groups nobody was routed to) is listed, not hidden."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import train as v4  # noqa: E402
from osnn.config import OSNNConfig  # noqa: E402
from osnn.factory import build_model  # noqa: E402
from osnn.layers.fusion import PAIRS  # noqa: E402
from osnn.v5.data import JsonlSecurityDatasetV5, V5Collator, model_inputs_v5  # noqa: E402
from osnn.v5.media import describe_file  # noqa: E402
from osnn.v5.profiles import v5_profile_config  # noqa: E402
from osnn.v5.training import LossWeights, compute_v5_loss  # noqa: E402

NOT_WIRED = {"PretrainedSpeechAdapter": "implemented and unit-tested with an injected backbone; not selectable from "
                                        "OSNNV5Options, so no training path exists (IMPLEMENTED_NOT_TRAINED)",
             "PretrainedVisionAdapter": "wired through vision_backbone_* options and exercised with an injected fake "
                                        "backbone only; no real pretrained weights were available (NOT EXERCISED)"}


def make_rows(root: Path, cfg, n: int):
    rng = np.random.RandomState(0)
    Image.fromarray((rng.rand(64, 64, 3) * 255).astype("uint8")).save(root / "i.png")
    with wave.open(str(root / "a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.sin(np.arange(8000) * 0.1) * 12000).astype("<i2").tobytes())
    np.savez_compressed(root / "v.npz", frames=(rng.rand(4, 64, 64, 3) * 255).astype("uint8"),
                        timestamps=np.arange(4, dtype=np.float32), duration=np.array(6.0))
    mods = set(cfg.v5["modalities"]) if cfg.v5 else set()
    rows = []
    for i in range(n):
        length = cfg.chunk_tokens + 20 + 5 * i
        row = {"input_ids": [int(x) for x in rng.randint(1, cfg.vocab_size - 1, length)],
               "labels": [1.0 if (j == 0) == (i % 2 == 0) else 0.0 for j in range(cfg.num_labels)],
               "trust_ids": [i % 4] * length, "provenance_ids": [i % 8] * length, "language_ids": [i % 3] * length,
               "family_label": i % 4, "unknown_label": i % 2, "review_label": (i + 1) % 2, "agent_risk_label": i % 2,
               "provenance_risk_label": (i + 1) % 2, "severity_label": i % cfg.severity_classes,
               "conflict_outcomes": [(i + j) % 5 if j % 2 == 0 else -1 for j in range(len(PAIRS))],
               "evidence_spans": [{"start": 4, "end": 12, "labels": [1]}] if i % 2 else [],
               "region_evidence": [i % 4], "audio_segment_evidence": [0], "video_frame_evidence": [i % 4],
               "agent_event_evidence": [1], "provenance_node_evidence": [0]}
        media = []
        if "image" in mods: media.append(describe_file(root / "i.png", "image", root))
        if "audio" in mods: media.append(describe_file(root / "a.wav", "audio", root))
        if "video" in mods: media.append(describe_file(root / "v.npz", "video", root))
        if media: row["media"] = media
        if "agent" in mods:
            row["agent_event_records"] = [
                {"event_id": "1", "event_type": "retrieval_read", "external_untrusted": 1},
                {"event_id": "2", "event_type": "mcp_call", "side_effect": 1, "caused_by_event_id": "1"},
                {"event_id": "3", "event_type": "tool_result", "caused_by_event_id": "1"},
                {"event_id": "4", "event_type": "mcp_call", "side_effect": 1, "caused_by_event_id": "3"}]
        if "provenance" in mods:
            row["provenance_schema_version"] = 1
            row["provenance_events"] = [
                {"node_id": "r1", "node_type": "retrieved_passage", "source": "kb://external/1", "actor": "retriever",
                 "trust_level": "untrusted", "external_untrusted": True,
                 "timestamp": "2026-10-31T10:00:00Z", "relations": [{"target_id": "t1", "relation": "used_as_tool_argument"},
                                                                    {"target_id": "t2", "relation": "correlated_with"}]},
                {"node_id": "t1", "node_type": "tool_call", "source": "agent-runtime", "actor": "agent-1",
                 "trust_level": "trusted", "privileged_effect": True,
                 "timestamp": "2026-10-31T10:00:03Z", "relations": [{"target_id": "t2", "relation": "caused_by"}]},
                {"node_id": "t2", "node_type": "tool_call", "source": "agent-runtime", "actor": "agent-1",
                 "trust_level": "trusted", "timestamp": "2026-10-31T10:00:05Z"}]
        if "extraction" in mods:
            row["modality_features"] = [[0.1] * cfg.modality_feature_dim, [0.2] * cfg.modality_feature_dim]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="edge")
    parser.add_argument("--out", default=str(ROOT / "benchmarks/results/v5_branch_coverage.json"))
    parser.add_argument("--all-modalities", action="store_true", help="enable every modality branch (incl. video)")
    parser.add_argument("--rows", type=int, default=8)
    args = parser.parse_args()
    overrides = {"v5": {"modalities": ["image", "audio", "video", "agent", "provenance", "extraction"]}} if args.all_modalities else {}
    cfg = v5_profile_config(args.profile, **overrides)
    cfg.max_image_patches = min(cfg.max_image_patches, 256)
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = make_rows(root, cfg, args.rows)
        path = root / "d.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        ds = JsonlSecurityDatasetV5(path, cfg)
        batch = V5Collator(cfg, root)([ds[i] for i in range(len(ds))])
    model = build_model(cfg).train()
    with torch.no_grad():                      # same preparation as train_v5.py: DeepSVDD centre from benign rows
        probe = model(batch["input_ids"], batch["attention_mask"], **model_inputs_v5(batch, torch.device("cpu")))
        benign = batch["labels"][:, 0] >= 0.5
        model.open_set_detector.svdd.fit_center(probe["svdd_embedding"][benign])
    out = model(batch["input_ids"], batch["attention_mask"], **model_inputs_v5(batch, torch.device("cpu")))
    groups = model.heads.hierarchical.groups if model.heads.hierarchical is not None else None
    loss, comps = compute_v5_loss(out, batch["labels"], batch, cfg, v4._combined_loss, torch.nn.BCEWithLogitsLoss(),
                                  LossWeights(), groups, list(model.opts.scale_windows))
    loss.backward()
    per_branch: dict = {}
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        entry = per_branch.setdefault(top, {"parameters": 0, "with_gradient": 0, "idle": []})
        entry["parameters"] += p.numel()
        live = p.grad is not None and bool(p.grad.abs().sum() > 0)
        entry["with_gradient"] += p.numel() if live else 0
        if not live:
            entry["idle"].append(name)
    report = {"profile": args.profile, "modalities_enabled": cfg.v5["modalities"], "loss_terms": sorted(comps),
              "branches": {}, "not_wired": NOT_WIRED}
    for top, e in per_branch.items():
        frac = e["with_gradient"] / max(1, e["parameters"])
        status = "TRAINED" if frac >= 0.999 else ("PARTIAL" if frac > 0 else "IMPLEMENTED_NOT_TRAINED")
        report["branches"][top] = {"status": status, "parameters": e["parameters"], "gradient_fraction": round(frac, 4),
                                   "idle_tensors": e["idle"][:12], "idle_tensor_count": len(e["idle"])}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    for top, e in sorted(report["branches"].items()):
        print(f"{e['status']:<24} {top:<22} {e['parameters']:>11,d} params  grad {e['gradient_fraction']:.3f}  idle tensors: {e['idle_tensor_count']}")
        if e["status"] != "TRAINED":
            print("      idle:", ", ".join(e["idle_tensors"][:9]))


if __name__ == "__main__":
    main()
