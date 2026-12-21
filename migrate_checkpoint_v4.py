"""Strict, additive migration of OSNN-X v1/v2/v3 checkpoints to v4.

Shared tensors are copied only if names and shapes match exactly. Newly added
v4 modules retain their initialization and must be trained and validated.
The source bundle is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch

from osnn import OSNNConfig, OSNNSecurityModel


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migrate_bundle(bundle: dict, *, allow_new_module_initialization: bool = False):
    if not allow_new_module_initialization:
        raise ValueError("explicitly acknowledge initialization of v4-only modules")
    if not isinstance(bundle, dict) or not isinstance(bundle.get("config"), dict):
        raise ValueError("input must be an OSNN checkpoint bundle with config")
    source_config = OSNNConfig.from_dict(bundle["config"])
    if source_config.architecture_version not in (1, 2, 3):
        raise ValueError("only architecture versions 1, 2 or 3 can be migrated to v4")
    source_state = bundle.get("state_dict")
    if not isinstance(source_state, dict) or not source_state:
        raise ValueError("checkpoint state_dict is missing or empty")
    target_values = source_config.to_dict()
    target_values["architecture_version"] = 4
    # Pretrained weights are an explicit external dependency and are not implicitly loaded
    # during migration. Configure the backbone and run a separate staged initialization.
    target_values["pretrained_backbone_name"] = ""
    target_config = OSNNConfig.from_dict(target_values)
    target_model = OSNNSecurityModel(target_config)
    target_state = target_model.state_dict()
    unexpected = sorted(set(source_state) - set(target_state))
    if unexpected:
        raise ValueError(f"source checkpoint has unexpected keys: {unexpected[:20]}")
    shared = sorted(set(source_state) & set(target_state))
    mismatched = [key for key in shared if not isinstance(source_state[key], torch.Tensor)
                  or source_state[key].shape != target_state[key].shape]
    if mismatched:
        raise ValueError(f"shared tensor shapes differ: {mismatched[:20]}")
    new_keys = sorted(set(target_state) - set(source_state))
    if not new_keys:
        raise ValueError("migration found no newly initialized v4 parameters")
    for key in shared:
        target_state[key] = source_state[key].detach().to(dtype=target_state[key].dtype)
    target_model.load_state_dict(target_state, strict=True)
    report = {
        "from_architecture_version": source_config.architecture_version,
        "to_architecture_version": 4,
        "shared_tensors_copied": len(shared),
        "new_tensors_initialized": len(new_keys),
        "new_tensor_keys": new_keys,
        "strict_target_load": True,
        "source_sha256": None,
        "warning": "All v4-only modules start from initialization; train and independently validate before security use.",
        "pretrained_backbone": "not loaded during migration; stage the encoder separately and record tokenizer identity",
    }
    migrated = dict(bundle)
    migrated["config"] = target_config.to_dict()
    migrated["state_dict"] = target_model.state_dict()
    migrated.pop("contrastive_memory_bank", None)
    metadata = dict(bundle.get("metadata", {}))
    metadata["v4_migration"] = report
    migrated["metadata"] = metadata
    return migrated, report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Migrate v1/v2/v3 OSNN checkpoints to v4")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--initialize-new-v4-modules", action="store_true", required=True)
    args = parser.parse_args(argv)
    source = Path(args.input)
    bundle = torch.load(source, map_location="cpu", weights_only=True)
    migrated, report = migrate_bundle(bundle, allow_new_module_initialization=True)
    report["source_sha256"] = sha256(source)
    migrated["metadata"]["v4_migration"] = report
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(migrated, temporary)
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    print(json.dumps({"output": str(destination), **report}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
