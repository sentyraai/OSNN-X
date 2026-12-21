"""Explicitly transfer compatible v1/v2 checkpoint weights into an OSNN-X v3 model.

New v3-only (and, for v1 sources, v2+) modules retain their fresh initialization.
The command requires an explicit acknowledgment flag and never mutates the source.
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


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def migrate_bundle(bundle: dict, *, allow_new_module_initialization: bool = False) -> tuple[dict, dict]:
    if not allow_new_module_initialization:
        raise ValueError("explicitly acknowledge new module initialization before migration")
    if not isinstance(bundle, dict) or not isinstance(bundle.get("config"), dict):
        raise ValueError("input must be an OSNN checkpoint bundle with a config")
    source_config = OSNNConfig.from_dict(bundle["config"])
    if source_config.architecture_version not in (1, 2):
        raise ValueError("only architecture_version 1 or 2 checkpoints can be migrated")
    source_state = bundle.get("state_dict")
    if not isinstance(source_state, dict) or not source_state:
        raise ValueError("checkpoint state_dict is missing or empty")

    target_values = source_config.to_dict()
    target_values["architecture_version"] = 3
    target_config = OSNNConfig.from_dict(target_values)
    target_model = OSNNSecurityModel(target_config)
    target_state = target_model.state_dict()

    unexpected = sorted(set(source_state) - set(target_state))
    if unexpected:
        raise ValueError(f"source checkpoint contains unexpected keys: {unexpected[:12]}")
    shared = sorted(set(source_state) & set(target_state))
    shape_mismatches = [
        key for key in shared
        if not isinstance(source_state[key], torch.Tensor)
        or source_state[key].shape != target_state[key].shape
    ]
    if shape_mismatches:
        raise ValueError(f"shared checkpoint tensor shapes differ: {shape_mismatches[:12]}")
    missing_new = sorted(set(target_state) - set(source_state))
    if not missing_new:
        raise ValueError("migration unexpectedly found no new architecture parameters")

    for key in shared:
        target_state[key] = source_state[key].detach().to(
            device=target_state[key].device, dtype=target_state[key].dtype
        )
    # Strict validation is performed after constructing the complete target state.
    target_model.load_state_dict(target_state, strict=True)

    metadata = dict(bundle.get("metadata", {}))
    report = {
        "from_architecture_version": source_config.architecture_version,
        "to_architecture_version": 3,
        "shared_tensors_copied": len(shared),
        "new_tensors_initialized": len(missing_new),
        "new_tensor_keys": missing_new,
        "strict_target_load": True,
        "optimizer_state_discarded": any(
            key in bundle for key in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict")
        ),
        "warning": "New modules retain random initialization and require training before deployment.",
    }
    output_bundle = dict(bundle)
    output_bundle["config"] = target_config.to_dict()
    output_bundle["state_dict"] = target_model.state_dict()
    for key in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"):
        output_bundle.pop(key, None)
    metadata["v3_migration"] = report
    output_bundle["metadata"] = metadata
    return output_bundle, report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Explicitly migrate OSNN-X v1/v2 weights into v3")
    parser.add_argument("--input", required=True, help="source v1/v2 checkpoint; source is not modified")
    parser.add_argument("--output", required=True, help="new v3 checkpoint path")
    parser.add_argument("--initialize-new-v3-modules", action="store_true", required=True,
                        help="acknowledge that newly introduced modules start from initialization")
    args = parser.parse_args(argv)
    bundle = torch.load(args.input, map_location="cpu", weights_only=True)
    migrated, report = migrate_bundle(bundle, allow_new_module_initialization=True)
    report["source_sha256"] = _sha256(args.input)
    migrated["metadata"]["v3_migration"] = report
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent))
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
