"""Secure, lazy media loading for v5 training/scanning.

Raw binaries never live inside JSONL: rows carry references {kind, path, sha256, bytes, ...}. Every load is
confined to a media root, size-limited, hash-verified *before* decoding, and bounded in decoded size. No
pickle is ever used. Truncation or down-scaling is always reported, never silent."""
from __future__ import annotations

import hashlib
import hmac
import io
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import torch
import torch.nn.functional as F

KINDS = ("image", "audio", "video")


class MediaError(ValueError):
    pass


@dataclass(frozen=True)
class MediaLimits:
    max_file_bytes: int = 64 << 20
    max_image_pixels: int = 25_000_000      # decode guard, checked from the header before decoding
    target_image_pixels: int = 1_048_576    # larger images are area-downscaled on load (flagged)
    max_audio_seconds: float = 600.0
    audio_sample_rate: int = 16000
    max_video_frames: int = 128
    max_video_pixels: int = 1_000_000       # per frame
    max_npz_uncompressed_bytes: int = 1 << 30
    allowed_image_formats: tuple = ("PNG", "JPEG", "WEBP", "BMP", "GIF")


def validate_reference(item: dict, where: str = "media") -> None:
    if not isinstance(item, dict):
        raise MediaError(f"{where}: media entry must be an object")
    unknown = set(item) - {"kind", "path", "sha256", "bytes", "mime", "width", "height", "duration_seconds",
                           "sample_rate", "timestamps_included"}
    if unknown:
        raise MediaError(f"{where}: unknown media field(s) {sorted(unknown)}")
    if item.get("kind") not in KINDS:
        raise MediaError(f"{where}: kind must be one of {KINDS}")
    path = item.get("path")
    if not isinstance(path, str) or not path or "\x00" in path:
        raise MediaError(f"{where}: path must be a non-empty string")
    pure = PurePosixPath(path.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or (len(path) > 1 and path[1] == ":"):
        raise MediaError(f"{where}: path must be relative and may not contain '..'")
    digest = item.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in digest):
        raise MediaError(f"{where}: sha256 must be 64 hex characters (integrity is mandatory)")
    size = item.get("bytes")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
        raise MediaError(f"{where}: bytes must be a positive integer")


class MediaLoader:
    def __init__(self, root, limits: MediaLimits = MediaLimits()):
        self.root = Path(root).resolve()
        self.limits = limits
        if not self.root.is_dir():
            raise MediaError(f"media root {root!s} is not a directory")

    # ------------------------------------------------------------------ safety
    def _resolve(self, item: dict) -> Path:
        validate_reference(item)
        full = (self.root / item["path"].replace("\\", "/")).resolve()
        if full != self.root and self.root not in full.parents:
            raise MediaError("media path escapes the media root")
        if not full.is_file():
            raise MediaError(f"media file not found: {item['path']}")
        return full

    def _verified_bytes(self, item: dict) -> bytes:
        path = self._resolve(item)
        size = path.stat().st_size
        if size > self.limits.max_file_bytes:
            raise MediaError(f"media file is {size} bytes, above max_file_bytes={self.limits.max_file_bytes}")
        if item.get("bytes") is not None and item["bytes"] != size:
            raise MediaError("media size does not match the declared byte count")
        data = path.read_bytes()
        if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), item["sha256"].lower()):
            raise MediaError(f"sha256 mismatch for {item['path']}: file changed or is not the referenced artifact")
        return data

    # ------------------------------------------------------------------ decoders
    def load_image(self, item: dict) -> dict:
        data = self._verified_bytes(item)
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in self.limits.allowed_image_formats:
                    raise MediaError(f"image format {image.format!r} is not allowed")
                width, height = image.size
                if width * height > self.limits.max_image_pixels:
                    raise MediaError(f"image has {width * height} pixels, above max_image_pixels")
                image.load()
                rgb = image.convert("RGB")
        except MediaError:
            raise
        except Exception as exc:  # corrupt / hostile file: surface as a media error, never as a crash
            raise MediaError(f"cannot decode image {item['path']}: {exc}") from exc
        tensor = torch.from_numpy(np.asarray(rgb, dtype=np.float32).copy() / 255.0).permute(2, 0, 1).contiguous()
        resized = False
        if height * width > self.limits.target_image_pixels:
            scale = (self.limits.target_image_pixels / float(height * width)) ** 0.5
            size = (max(1, int(height * scale)), max(1, int(width * scale)))
            tensor, resized = F.interpolate(tensor.unsqueeze(0), size=size, mode="area").squeeze(0), True
        return {"tensor": tensor, "valid_hw": tuple(tensor.shape[-2:]), "source_hw": (height, width), "resized": resized}

    def load_audio(self, item: dict) -> dict:
        data = self._verified_bytes(item)
        try:
            with wave.open(io.BytesIO(data)) as wav:
                channels, width, rate, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
                if rate <= 0 or channels <= 0 or width not in (1, 2, 3, 4):
                    raise MediaError("unsupported WAV layout")
                keep = min(frames, int(self.limits.max_audio_seconds * rate))
                raw = wav.readframes(keep)
        except MediaError:
            raise
        except Exception as exc:
            raise MediaError(f"cannot decode audio {item['path']}: {exc}") from exc
        if width == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            value = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            samples = np.where(value >= 1 << 23, value - (1 << 24), value).astype(np.float32) / (1 << 23)
        else:
            samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        wave_t = torch.from_numpy(samples.reshape(-1, channels).mean(axis=1).copy())
        target = self.limits.audio_sample_rate
        if rate != target and wave_t.numel():    # plain linear resampling (documented limitation)
            n = max(1, int(round(wave_t.numel() * target / rate)))
            wave_t = F.interpolate(wave_t.view(1, 1, -1), size=n, mode="linear", align_corners=False).view(-1)
        source = int(round(frames * target / rate))
        return {"tensor": wave_t, "length": int(wave_t.numel()), "source_length": source,
                "truncated": keep < frames, "source_rate": rate}

    def load_video(self, item: dict) -> dict:
        """Frames are read from an .npz with arrays frames[uint8,F,H,W,3] (+ timestamps[F], duration)."""
        data = self._verified_bytes(item)
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if sum(info.file_size for info in archive.infolist()) > self.limits.max_npz_uncompressed_bytes:
                    raise MediaError("video archive expands beyond max_npz_uncompressed_bytes")
            npz = np.load(io.BytesIO(data), allow_pickle=False)
            frames = npz["frames"]
            timestamps = npz["timestamps"].astype(np.float32) if "timestamps" in npz.files else None
            duration = float(npz["duration"]) if "duration" in npz.files else None
        except MediaError:
            raise
        except Exception as exc:
            raise MediaError(f"cannot decode video {item['path']}: {exc}") from exc
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or frames.shape[0] < 1:
            raise MediaError("video frames must be uint8 [frames, height, width, 3]")
        count, height, width = frames.shape[:3]
        if timestamps is not None and (timestamps.shape != (count,) or not np.isfinite(timestamps).all()):
            raise MediaError("video timestamps must be finite with one value per frame")
        if height * width > self.limits.max_video_pixels * 16:
            raise MediaError("video frame resolution is too large to decode safely")
        picked = np.arange(count) if count <= self.limits.max_video_frames else \
            np.unique(np.linspace(0, count - 1, self.limits.max_video_frames).round().astype(int))
        tensor = torch.from_numpy(frames[picked].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
        if height * width > self.limits.max_video_pixels:
            scale = (self.limits.max_video_pixels / float(height * width)) ** 0.5
            tensor = F.interpolate(tensor, size=(max(1, int(height * scale)), max(1, int(width * scale))), mode="area")
        return {"tensor": tensor, "timestamps": None if timestamps is None else torch.from_numpy(timestamps[picked]),
                "duration": duration, "sampled_from": int(count), "kept": int(len(picked))}

    def load(self, item: dict) -> dict:
        return {"image": self.load_image, "audio": self.load_audio, "video": self.load_video}[item["kind"]](item)


def describe_file(path, kind: str, root) -> dict:
    """Build a media reference for a file under ``root`` (used by dataset-preparation tooling and tests)."""
    path, root = Path(path).resolve(), Path(root).resolve()
    data = path.read_bytes()
    return {"kind": kind, "path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data)}
