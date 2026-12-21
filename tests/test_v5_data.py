"""v5 data pipeline: secure media, schema validation, collation, modality-aware batching, end-to-end batch."""
import hashlib
import io
import json
import wave
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from osnn.v5.data import JsonlSecurityDatasetV5, ModalityAwareBatchSampler, V5Collator, model_inputs_v5
from osnn.v5.media import MediaError, MediaLimits, MediaLoader, describe_file
from tests.v5_helpers import tiny_config, tiny_model


def write_png(path, size=(24, 16), color=(200, 30, 30)):
    Image.new("RGB", size, color).save(path, format="PNG")


def write_wav(path, seconds=0.5, rate=8000, width=2):
    n = int(seconds * rate)
    samples = (np.sin(np.arange(n) * 0.05) * 20000).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(width); wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def write_video(path, frames=5, with_times=True):
    arrays = {"frames": (np.random.RandomState(0).rand(frames, 16, 16, 3) * 255).astype(np.uint8)}
    if with_times:
        arrays.update(timestamps=np.arange(frames, dtype=np.float32) * 0.5, duration=np.array(5.0))
    np.savez_compressed(path, **arrays)


@pytest.fixture()
def media_root(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    write_png(root / "a.png"); write_wav(root / "a.wav"); write_video(root / "a.npz")
    return root


def test_media_loader_verifies_integrity_confines_paths_and_bounds_decoding(media_root, tmp_path):
    loader = MediaLoader(media_root)
    image = loader.load(describe_file(media_root / "a.png", "image", media_root))
    assert image["tensor"].shape == (3, 16, 24) and image["tensor"].max() <= 1.0 and not image["resized"]
    audio = loader.load(describe_file(media_root / "a.wav", "audio", media_root))
    assert audio["length"] == 8000                       # 0.5 s at 8 kHz resampled to 16 kHz
    video = loader.load(describe_file(media_root / "a.npz", "video", media_root))
    assert video["tensor"].shape == (5, 3, 16, 16) and video["timestamps"].tolist()[1] == 0.5
    ref = describe_file(media_root / "a.png", "image", media_root)
    with pytest.raises(MediaError, match="sha256 mismatch"):
        loader.load({**ref, "sha256": "0" * 64})
    (media_root / "a.png").write_bytes((media_root / "a.png").read_bytes() + b"x")        # tampering after hashing
    with pytest.raises(MediaError, match="declared byte count"):
        loader.load(ref)
    for bad in ("../outside.png", "/etc/passwd", "sub/../../x.png", "C:\\x.png"):
        with pytest.raises(MediaError):
            loader.load({**ref, "path": bad})
    outside = tmp_path / "secret.png"
    write_png(outside)
    (media_root / "link.png").symlink_to(outside)
    with pytest.raises(MediaError, match="escapes"):
        loader.load(describe_file(outside, "image", tmp_path) | {"path": "link.png"})
    with pytest.raises(MediaError, match="max_file_bytes"):
        MediaLoader(media_root, MediaLimits(max_file_bytes=10)).load(describe_file(media_root / "a.wav", "audio", media_root))


def test_media_limits_resize_truncate_and_reject_hostile_files(media_root):
    big = media_root / "big.png"
    write_png(big, (200, 100))
    ref = describe_file(big, "image", media_root)
    out = MediaLoader(media_root, MediaLimits(target_image_pixels=2000)).load(ref)
    assert out["resized"] and out["source_hw"] == (100, 200) and out["tensor"].shape[1] * out["tensor"].shape[2] <= 2000
    with pytest.raises(MediaError, match="max_image_pixels"):
        MediaLoader(media_root, MediaLimits(max_image_pixels=100)).load(ref)
    long_wav = media_root / "long.wav"
    write_wav(long_wav, seconds=2.0)
    out = MediaLoader(media_root, MediaLimits(max_audio_seconds=0.5)).load(describe_file(long_wav, "audio", media_root))
    assert out["truncated"] and out["length"] == 8000 and out["source_length"] == 32000   # truncation is reported
    (media_root / "fake.png").write_bytes(b"not an image")
    with pytest.raises(MediaError, match="cannot decode image"):
        MediaLoader(media_root).load(describe_file(media_root / "fake.png", "image", media_root))
    (media_root / "weird.gif.png").write_bytes((media_root / "a.png").read_bytes())
    with pytest.raises(MediaError, match="not allowed"):
        MediaLoader(media_root, MediaLimits(allowed_image_formats=("JPEG",))).load(
            describe_file(media_root / "weird.gif.png", "image", media_root))
    many = media_root / "many.npz"
    write_video(many, frames=20)
    out = MediaLoader(media_root, MediaLimits(max_video_frames=4)).load(describe_file(many, "video", media_root))
    assert out["kept"] == 4 and out["sampled_from"] == 20 and out["timestamps"].shape == (4,)
    pickled = media_root / "pickled.npz"
    np.savez(pickled, frames=np.array([{"a": 1}], dtype=object))
    with pytest.raises(MediaError):
        MediaLoader(media_root).load(describe_file(pickled, "video", media_root))      # allow_pickle=False
    bomb = media_root / "bomb.npz"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("frames.npy", b"\0" * (2 << 20))
    bomb.write_bytes(buf.getvalue())
    with pytest.raises(MediaError, match="expands beyond"):
        MediaLoader(media_root, MediaLimits(max_npz_uncompressed_bytes=1 << 20)).load(describe_file(bomb, "video", media_root))


def make_rows(media_root, n=6):
    rows = []
    for i in range(n):
        length = 40 + 10 * (i % 3)
        row = {"input_ids": list(range(1, length + 1)), "labels": [1.0 if i % 2 else 0.0, 0.0, 0.0],
               "trust_ids": [i % 4] * length, "family_label": i % 3, "unknown_label": i % 2, "review_label": 0,
               "conflict_outcomes": [i % 5, -1, -1, 0, -1, -1, -1, -1, 2],
               "evidence_spans": [{"start": 5, "end": 12, "labels": [0]}] if i % 2 else [],
               "region_evidence": [1], "source_id": f"s{i}"}
        media = []
        if i % 3 == 0:
            media.append(describe_file(media_root / "a.png", "image", media_root))
        if i % 3 == 1:
            media += [describe_file(media_root / "a.wav", "audio", media_root),
                      describe_file(media_root / "a.npz", "video", media_root)]
        if media:
            row["media"] = media
        rows.append(row)
    return rows


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_schema_validation_rejects_bad_v5_rows(tmp_path, media_root):
    cfg = tiny_config()
    good = make_rows(media_root, 1)[0]
    cases = {
        "trust_ids": {**good, "trust_ids": [9] * len(good["input_ids"])},
        "media": {**good, "media": [{"kind": "image", "path": "../x.png", "sha256": "0" * 64}]},
        "one media reference per kind": {**good, "media": [good["media"][0], good["media"][0]]} if "media" in good else None,
        "family_label": {**good, "family_label": 99},
        "conflict_outcomes": {**good, "conflict_outcomes": [1, 2]},
        "evidence span": {**good, "evidence_spans": [{"start": 9, "end": 5, "labels": [0]}]},
        "region_evidence": {**good, "region_evidence": [-1]},
    }
    for needle, row in cases.items():
        if row is None:
            continue
        path = tmp_path / "bad.jsonl"
        write_jsonl(path, [row])
        with pytest.raises(ValueError):
            JsonlSecurityDatasetV5(path, cfg)
    path = tmp_path / "good.jsonl"
    write_jsonl(path, make_rows(media_root))
    assert len(JsonlSecurityDatasetV5(path, cfg)) == 6


def test_collation_builds_every_tensor_the_branches_need_and_trains_end_to_end(tmp_path, media_root):
    cfg = tiny_config(evidence_tokens=2)
    path = tmp_path / "train.jsonl"
    write_jsonl(path, make_rows(media_root, 6))
    ds = JsonlSecurityDatasetV5(path, cfg)
    collate = V5Collator(cfg, media_root)
    batch = collate([ds[i] for i in range(6)])
    B, S = batch["input_ids"].shape
    assert batch["trust_ids"].shape == (B, S) and batch["raw_images"].shape[:2] == (6, 3)
    assert batch["image_present"].tolist() == [True, False, False, True, False, False]
    assert batch["raw_audio"].shape[0] == 6 and batch["audio_lengths"].tolist()[1] == 8000
    assert batch["raw_video_frames"].shape[:3] == (6, 5, 3) and "video_timestamps" in batch
    assert batch["video_frame_mask"].sum(1).tolist() == [0, 5, 0, 0, 5, 0]
    assert batch["has_evidence_annotation"].all() and batch["evidence_span_mask"].sum() == 3
    assert batch["conflict_outcomes"].shape == (6, 9) and batch["family_labels"].tolist() == [0, 1, 2, 0, 1, 2]
    assert batch["region_evidence_known"].all() and len(batch["media_report"]) == 6
    # a DataLoader + modality-aware sampler + model forward closes the loop for every media branch
    sampler = ModalityAwareBatchSampler(ds, batch_size=2, seed=1)
    seen = [i for b in sampler for i in b]
    assert sorted(seen) == list(range(6)) and len(list(sampler)) == len(sampler)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate)
    model = tiny_model(evidence_tokens=2).train()
    for b in loader:
        out = model(b["input_ids"], b["attention_mask"], **model_inputs_v5(b, torch.device("cpu")))
        assert torch.isfinite(out["logits"]).all()
        out["logits"].sum().backward()
    assert model.vision.patch.weight.grad is not None and model.audio.subsample.merge.weight.grad is not None
    assert model.video.frame_encoder.patch.weight.grad is not None


def test_sampler_groups_rows_by_modality_signature_and_lazy_failures_are_reported(tmp_path, media_root):
    cfg = tiny_config()
    rows = make_rows(media_root, 9)
    path = tmp_path / "t.jsonl"
    write_jsonl(path, rows)
    ds = JsonlSecurityDatasetV5(path, cfg)
    sampler = ModalityAwareBatchSampler(ds, 3, shuffle=False)
    for batch in sampler:
        if len(batch) == 3:
            assert len({ds.signatures[i] & 0b111 for i in batch}) == 1       # homogeneous media signature
    (media_root / "a.png").write_bytes(b"corrupted after the dataset was prepared")
    with pytest.raises(MediaError):
        V5Collator(cfg, media_root)([ds[0]])
    lenient = V5Collator(cfg, media_root, strict_media=False)([ds[0]])
    assert "error" in lenient["media_report"][0]["image"] and "raw_images" not in lenient
    with pytest.raises(MediaError, match="no media_root"):
        V5Collator(cfg)([ds[0]])
