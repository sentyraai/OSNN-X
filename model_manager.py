"""Export, package, and run an OSNN checkpoint.

GGUF is intentionally not offered: it is not a generic PyTorch serialization
format, and this custom encoder is not a llama.cpp architecture. ONNX and
TorchScript exports are fixed-sequence-length artifacts; the PyTorch package is
the canonical portable checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from torch import nn

from osnn.factory import build_model
from osnn.config import OSNNConfig
from osnn.model import OSNNSecurityModel


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_bundle(path: str) -> tuple[dict, OSNNConfig, OSNNSecurityModel]:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or not isinstance(bundle.get("config"), dict):
        raise ValueError("checkpoint must be an OSNN bundle with config and state_dict")
    if not isinstance(bundle.get("state_dict"), dict):
        raise ValueError("checkpoint is missing state_dict")
    cfg = OSNNConfig.from_dict(bundle["config"])
    model = build_model(cfg)
    model.load_state_dict(bundle["state_dict"], strict=True)
    model.eval()
    return bundle, cfg, model


def _write_pt(model: nn.Module, cfg: OSNNConfig, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = destination / "osnn-model.pt"
    payload = {
        "schema_version": 1,
        "format": "osnn-pytorch-state-dict",
        "config": cfg.to_dict(),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "label_names": list(cfg.label_names),
    }
    temp = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(output)
    return output


def _write_safetensors(model: nn.Module, cfg: OSNNConfig, destination: Path) -> Path:
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("Install safetensors to export: pip install safetensors") from exc
    output = destination / "osnn-model.safetensors"
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, str(output), metadata={"format": "pt", "architecture": "OSNN"})
    (destination / "osnn-config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    return output


class _LogitExport(nn.Module):
    def __init__(self, model: OSNNSecurityModel):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids, attention_mask)["logits"]


class _AdvancedLogitExport(nn.Module):
    def __init__(self, model: OSNNSecurityModel):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, agent_events, event_mask,
                event_adjacency, modality_features, modality_mask):
        outputs = self.model(
            input_ids, attention_mask,
            agent_events=agent_events, event_mask=event_mask,
            event_adjacency=event_adjacency,
            modality_features=modality_features, modality_mask=modality_mask,
        )
        return outputs["logits"], outputs["ood_logits"], outputs["severity_logits"]


class _V3LogitExport(_AdvancedLogitExport):
    def forward(self, input_ids, attention_mask, agent_events, event_mask,
                event_adjacency, modality_features, modality_mask,
                provenance_node_features, provenance_edge_index, provenance_edge_types,
                provenance_node_mask, provenance_edge_mask):
        outputs = self.model(
            input_ids, attention_mask,
            agent_events=agent_events, event_mask=event_mask,
            event_adjacency=event_adjacency,
            modality_features=modality_features, modality_mask=modality_mask,
            provenance_node_features=provenance_node_features,
            provenance_edge_index=provenance_edge_index,
            provenance_edge_types=provenance_edge_types,
            provenance_node_mask=provenance_node_mask,
            provenance_edge_mask=provenance_edge_mask,
        )
        return (outputs["logits"], outputs["ood_logits"], outputs["severity_logits"],
                outputs["open_set_logits"])


def _export_inputs(cfg: OSNNConfig, tokens: int):
    ids = torch.ones((1, tokens), dtype=torch.long)
    mask = torch.ones_like(ids)
    if cfg.architecture_version < 2:
        return (ids, mask)
    events = torch.zeros((1, 1, cfg.agent_event_dim), dtype=torch.float32)
    event_mask = torch.ones((1, 1), dtype=torch.bool)
    adjacency = torch.ones((1, 1, 1), dtype=torch.float32)
    modalities = torch.zeros((1, 1, cfg.modality_feature_dim), dtype=torch.float32)
    modality_mask = torch.ones((1, 1), dtype=torch.bool)
    if cfg.architecture_version >= 3:
        node_features = torch.zeros((1, 1, cfg.provenance_node_dim), dtype=torch.float32)
        edge_index = torch.zeros((1, 0, 2), dtype=torch.long)
        edge_types = torch.zeros((1, 0), dtype=torch.long)
        node_mask = torch.zeros((1, 1), dtype=torch.bool)
        edge_mask = torch.zeros((1, 0), dtype=torch.bool)
        return (ids, mask, events, event_mask, adjacency, modalities, modality_mask,
                node_features, edge_index, edge_types, node_mask, edge_mask)
    return ids, mask, events, event_mask, adjacency, modalities, modality_mask


def _export_wrapper(model: OSNNSecurityModel, cfg: OSNNConfig):
    if cfg.architecture_version >= 3:
        return _V3LogitExport(model).eval()
    return (_AdvancedLogitExport(model) if cfg.architecture_version >= 2
            else _LogitExport(model)).eval()


def _export_names(cfg: OSNNConfig):
    if cfg.architecture_version >= 3:
        return (
            ["input_ids", "attention_mask", "agent_events", "event_mask", "event_adjacency",
             "modality_features", "modality_mask", "provenance_node_features",
             "provenance_edge_index", "provenance_edge_types", "provenance_node_mask",
             "provenance_edge_mask"],
            ["logits", "ood_logits", "severity_logits", "open_set_logits"],
        )
    if cfg.architecture_version >= 2:
        return (["input_ids", "attention_mask", "agent_events", "event_mask",
                 "event_adjacency", "modality_features", "modality_mask"],
                ["logits", "ood_logits", "severity_logits"])
    return ["input_ids", "attention_mask"], ["logits"]


def _dynamic_axes(cfg: OSNNConfig, input_names: list[str], output_names: list[str]):
    axes = {"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}}
    for name in output_names:
        axes[name] = {0: "batch"}
    if cfg.architecture_version >= 2:
        axes.update({
            "agent_events": {0: "batch", 1: "event_count"},
            "event_mask": {0: "batch", 1: "event_count"},
            "event_adjacency": {0: "batch", 1: "event_count", 2: "event_count"},
            "modality_features": {0: "batch", 1: "modality_count"},
            "modality_mask": {0: "batch", 1: "modality_count"},
        })
    if cfg.architecture_version >= 3:
        axes.update({
            "provenance_node_features": {0: "batch", 1: "provenance_node_count"},
            "provenance_edge_index": {0: "batch", 1: "provenance_edge_count"},
            "provenance_edge_types": {0: "batch", 1: "provenance_edge_count"},
            "provenance_node_mask": {0: "batch", 1: "provenance_node_count"},
            "provenance_edge_mask": {0: "batch", 1: "provenance_edge_count"},
        })
    return axes


def _write_onnx(model: OSNNSecurityModel, cfg: OSNNConfig, destination: Path, tokens: int) -> Path:
    if tokens <= 0 or tokens > cfg.max_context_tokens:
        raise ValueError(f"export token length must be in [1, {cfg.max_context_tokens}]")
    output = destination / f"osnn-fixed-{tokens}.onnx"
    wrapper = _export_wrapper(model, cfg)
    example = _export_inputs(cfg, tokens)
    input_names, output_names = _export_names(cfg)
    try:
        torch.onnx.export(
            wrapper, example, str(output),
            input_names=input_names, output_names=output_names,
            dynamic_axes=_dynamic_axes(cfg, input_names, output_names),
            opset_version=17, do_constant_folding=True,
        )
    except Exception as exc:
        output.unlink(missing_ok=True)
        raise RuntimeError(f"ONNX export failed: {type(exc).__name__}: {exc}") from exc
    return output


def _write_torchscript(model: OSNNSecurityModel, cfg: OSNNConfig, destination: Path, tokens: int) -> Path:
    if tokens <= 0 or tokens > cfg.max_context_tokens:
        raise ValueError(f"export token length must be in [1, {cfg.max_context_tokens}]")
    output = destination / f"osnn-fixed-{tokens}.torchscript.pt"
    wrapper = _export_wrapper(model, cfg)
    example = _export_inputs(cfg, tokens)
    traced = torch.jit.trace(wrapper, example, strict=False, check_trace=False)
    traced.save(str(output))
    return output


def _copy_tokenizer(tokenizer_path: str | None, destination: Path, cfg: OSNNConfig) -> None:
    if not tokenizer_path:
        if cfg.pretrained_backbone_name:
            raise ValueError("a matching local tokenizer path is required to package a v4 pretrained-backbone checkpoint")
        return
    if tokenizer_path == "byte":                      # built-in byte tokenizer: nothing to copy
        if cfg.pretrained_backbone_name:
            raise ValueError("a pretrained-backbone checkpoint needs its own tokenizer, not 'byte'")
        return
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install requirements-backbone.txt to package tokenizer files") from exc
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, revision=cfg.pretrained_backbone_revision,
        local_files_only=cfg.pretrained_backbone_local_files_only,
        use_fast=True, trust_remote_code=False,
    )
    if cfg.pretrained_backbone_name:
        from osnn.backbones.base import tokenizer_identity, verify_tokenizer_identity
        expected = cfg.pretrained_tokenizer_identity
        if not expected:
            raise ValueError("checkpoint is missing its tokenizer identity; refusing to package an unverified tokenizer")
        actual = tokenizer_identity(
            tokenizer, expected["tokenizer_id"], expected["tokenizer_revision"]
        ).to_dict()
        verify_tokenizer_identity(expected, actual)
    tokenizer.save_pretrained(str(destination / "tokenizer"))


def export_package(checkpoint: str, output_dir: str, formats: list[str], tokenizer_path: str | None,
                   export_tokens: int) -> list[Path]:
    bundle, cfg, model = _load_bundle(checkpoint)
    if cfg.architecture_version >= 4 and any(fmt in formats for fmt in ("onnx", "torchscript")):
        raise ValueError(
            "v4 ONNX/TorchScript export is blocked: the current fixed wrapper does not expose "
            "directed graph edges, raw image/audio/video tensors, cross-modal conflict evidence, "
            "or optional pretrained-backbone inputs. Export v4 as pt/safetensors until a full "
            "input-complete wrapper is implemented; refusing a silently incomplete artifact."
        )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    if "pt" in formats:
        written.append(_write_pt(model, cfg, destination))
    if "safetensors" in formats:
        written.append(_write_safetensors(model, cfg, destination))
    if "onnx" in formats:
        written.append(_write_onnx(model, cfg, destination, export_tokens))
    if "torchscript" in formats:
        written.append(_write_torchscript(model, cfg, destination, export_tokens))
    (destination / "labels.json").write_text(json.dumps({
        "schema_version": 1, "label_names": list(cfg.label_names),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (destination / "osnn-config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    _copy_tokenizer(tokenizer_path, destination, cfg)
    manifest = {
        "schema_version": 1, "source_checkpoint_sha256": _sha256(Path(checkpoint)),
        "exports": [{"file": p.name, "sha256": _sha256(p), "size_bytes": p.stat().st_size} for p in written],
        "label_names": list(cfg.label_names), "parameter_count": sum(p.numel() for p in model.parameters()),
        "architecture_version": cfg.architecture_version,
        "pretrained_backbone": ({
            "model_id": cfg.pretrained_backbone_name,
            "revision": cfg.pretrained_backbone_revision,
            "hidden_size": cfg.pretrained_backbone_hidden_size,
            "tokenizer_identity": cfg.pretrained_tokenizer_identity,
        } if cfg.pretrained_backbone_name else None),
        "advanced_modules": (["agent_graph_temporal", "cross_modal_fusion", "sparse_moe",
                              "severity_head", "ood_head", "contrastive_projection"]
                             if cfg.architecture_version >= 2 else []),
        "v3_modules": (["typed_relational_provenance_gnn", "deep_svdd", "shrinkage_mahalanobis",
                        "energy_score", "learned_open_set_fusion"]
                       if cfg.architecture_version >= 3 else []),
        "v4_modules": (["multilingual_backbone_adapter", "cross_batch_contrastive_memory",
                        "directed_temporal_agent_graph", "hierarchical_sparse_moe",
                        "raw_image_audio_video_encoders", "cross_modal_conflict_head"]
                       if cfg.architecture_version >= 4 else []),
        "v4_export_note": ("pt/safetensors preserve the full v4 state; ONNX/TorchScript intentionally blocked "
                           "until all v4 input branches are represented by export wrappers."
                           if cfg.architecture_version >= 4 else None),
        "input_contract": ({
            "token_ids": "int64 [batch, fixed_export_tokens]",
            "agent_events": f"float32 [batch, events<={cfg.max_agent_events}, {cfg.agent_event_dim}]",
            "event_mask": "bool [batch, events]",
            "event_adjacency": "float32 [batch, events, events]",
            "modality_features": f"float32 [batch, tokens<={cfg.max_modality_tokens}, {cfg.modality_feature_dim}]",
            "modality_mask": "bool [batch, modality_tokens]",
            "empty_context": "pass one zero event row with mask false; zero-length event dimensions are not supported in traced exports",
        } if cfg.architecture_version >= 2 else {"token_ids": "int64 [batch, fixed_export_tokens]"}),
        "output_contract": (["logits", "ood_logits", "severity_logits", "open_set_logits"]
                            if cfg.architecture_version >= 3 else
                            (["logits", "ood_logits", "severity_logits"]
                             if cfg.architecture_version >= 2 else ["logits"])),
        "open_set_ready": (model.open_set_detector.fusion_ready()
                           if cfg.architecture_version >= 3 else None),
        "v3_provenance_input_contract": ({
            "schema_version": 1,
            "node_features": f"float32 [batch, nodes<={cfg.max_provenance_nodes}, {cfg.provenance_node_dim}]",
            "edge_index": "int64 [batch, edges, 2] directed source-to-target indices",
            "edge_types": f"int64 [batch, edges] values in [0, {cfg.provenance_relation_types - 1}]",
            "node_mask": "bool [batch, nodes]",
            "edge_mask": "bool [batch, edges]",
        } if cfg.architecture_version >= 3 else None),
        "formats": formats, "sequence_length": export_tokens if any(f in formats for f in ("onnx", "torchscript")) else None,
        "gguf_supported": False,
        "gguf_reason": "GGUF is not a generic PyTorch model format; this custom OSNN encoder has no llama.cpp converter.",
        "training_metadata_preserved": False,
    }
    (destination / "package-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return written


def run_interactive(checkpoint: str, tokenizer_path: str, device: str, calibration: str | None) -> None:
    from osnn_scan.scorers import HFTokenizer, OSNNScorer

    tokenizer = "byte" if tokenizer_path == "byte" else HFTokenizer(tokenizer_path)
    scorer = OSNNScorer(checkpoint, tokenizer, device=device, calibration=calibration, precision="auto")
    print(f"OSNN loaded on {scorer.device}; precision={scorer.precision}; labels={len(scorer.label_names)}; calibrated={scorer.calibrated}")
    print("Enter text to scan. Type /exit to stop.")
    while True:
        try:
            text = input("osnn> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.strip().lower() in ("/exit", "/quit"):
            break
        if not text.strip():
            continue
        scores, truncated = scorer.score(text)
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        print(json.dumps({"scores": ordered, "truncated": truncated,
                          "calibrated": scorer.calibrated}, ensure_ascii=False, indent=2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Package or run a trained OSNN model")
    parser.add_argument("--checkpoint", help="trained OSNN checkpoint (.pt)")
    parser.add_argument("--output-dir", default="artifacts/package")
    parser.add_argument("--format", action="append",
                        choices=("pt", "safetensors", "onnx", "torchscript", "all", "none"),
                        help="select one or more formats; repeat --format for combinations")
    parser.add_argument("--tokenizer", help="matching tokenizer directory or Hugging Face ID")
    parser.add_argument("--export-tokens", type=int, default=2048,
                        help="fixed sequence length for ONNX/TorchScript exports")
    parser.add_argument("--run", action="store_true", help="start interactive inference after export")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--calibration", help="threshold/calibration artifact for inference")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint or input("Checkpoint path (.pt): ").strip()
    if not checkpoint or not Path(checkpoint).is_file():
        parser.error("checkpoint file does not exist")
    formats = args.format
    run_model = args.run
    if formats is None and not run_model:
        print("Export formats: pt=PyTorch, safetensors, onnx, torchscript")
        print("Select: 1=PyTorch only, 2=Safetensors, 3=ONNX, 4=TorchScript, "
              "5=all supported, 6=no export, 7=custom combination")
        print("GGUF is not supported for this custom encoder architecture.")
        choice = input("Select export: ").strip()
        selections = {"1": ["pt"], "2": ["safetensors"], "3": ["onnx"],
                      "4": ["torchscript"], "5": ["pt", "safetensors", "onnx", "torchscript"],
                      "6": [], "7": None}
        if choice not in selections:
            parser.error("invalid export selection")
        formats = selections[choice]
        if formats is None:
            raw = input("Enter comma-separated formats (pt,safetensors,onnx,torchscript): ").strip()
            formats = [part.strip().lower() for part in raw.split(",") if part.strip()]
            allowed = {"pt", "safetensors", "onnx", "torchscript"}
            if not formats or any(item not in allowed for item in formats):
                parser.error("invalid custom export formats")
            formats = list(dict.fromkeys(formats))
        run_model = input("Run the model after packaging? [y/N]: ").strip().lower() in ("y", "yes")
    if formats is None:
        formats = []
    elif "all" in formats:
        if len(formats) != 1:
            parser.error("--format all cannot be combined with other format arguments")
        formats = ["pt", "safetensors", "onnx", "torchscript"]
        if _load_bundle(checkpoint)[1].architecture_version >= 4:       # ONNX / TorchScript are blocked for v4+ graphs
            print("--format all: this checkpoint supports pt and safetensors only; ONNX / TorchScript are skipped")
            formats = ["pt", "safetensors"]
    elif "none" in formats:
        if len(formats) != 1:
            parser.error("--format none cannot be combined with export formats")
        formats = []
    else:
        formats = list(dict.fromkeys(formats))
    if formats:
        written = export_package(checkpoint, args.output_dir, formats, args.tokenizer, args.export_tokens)
        for path in written:
            print(f"exported: {path} ({path.stat().st_size} bytes)")
        print(f"manifest: {Path(args.output_dir) / 'package-manifest.json'}")
    if run_model:
        if not args.tokenizer:
            parser.error("--tokenizer is required to run inference")
        run_interactive(checkpoint, args.tokenizer, args.device, args.calibration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
