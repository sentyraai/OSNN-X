"""Images, scanned PDF pages, audio and video.

Every external tool is optional. When a tool is missing, the affected part is recorded as a
gap, so the report says 'unverified' rather than passing it silently.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
from typing import Dict, List

_WHISPER_MODELS: Dict[str, object] = {}
_IMAGE_SUBTITLES = ("hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub")


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


# Media bytes are untrusted and FFmpeg picks a demuxer from the content, so limit it to local files and container formats:
# playlist and concat demuxers would otherwise let a crafted file open URLs or other files.
_FFMPEG_INPUT_GUARD = ["-protocol_whitelist", "file", "-format_whitelist", "aac,avi,flac,matroska,mov,mp3,ogg,wav"]
_MEDIA_SUFFIXES = {".3gp", ".aac", ".avi", ".flac", ".m4a", ".m4v", ".mkv", ".mov", ".mp3", ".mp4", ".ogg", ".opus", ".wav", ".webm"}


def run_tool(args: List[str], timeout: int = 600):
    """Run an external tool. Returns None if it cannot start or times out."""
    try:
        return subprocess.run(args, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _timestamp(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------- OCR and images
def _flatten(img):
    from PIL import Image

    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


def _raw_image_tensor(img, size: int = 224):
    """Decode one bounded RGB view to a normalized CHW tensor; never executes metadata."""
    import torch
    from PIL import Image, ImageOps
    image = ImageOps.pad(_flatten(img), (size, size), method=Image.Resampling.BICUBIC,
                         color=(255, 255, 255))
    raw = bytearray(image.tobytes())
    return (torch.frombuffer(raw, dtype=torch.uint8).reshape(size, size, 3)
            .permute(2, 0, 1).contiguous().float().div_(255.0))


def _variants(img, max_pixels: int):
    """Make OCR variants without letting upscaling exceed the configured pixel budget."""
    from PIL import ImageOps

    gray = ImageOps.grayscale(img)
    if min(gray.size) < 1000 and gray.width * gray.height * 4 <= max_pixels:
        gray = gray.resize((gray.width * 2, gray.height * 2))
    return [gray, ImageOps.autocontrast(gray)]


def _ocr_one(img, langs: str) -> str:
    try:
        import pytesseract
    except ImportError:
        pytesseract = None
    if pytesseract is not None:
        return pytesseract.image_to_string(img, lang=langs, timeout=300)
    if not have("tesseract"):
        raise RuntimeError("tesseract is not installed")
    with tempfile.TemporaryDirectory() as workdir:
        path = os.path.join(workdir, "page.png")
        img.save(path)
        proc = run_tool(["tesseract", path, "stdout", "-l", langs], timeout=300)
    if proc is None or proc.returncode != 0:
        raise RuntimeError("tesseract failed")
    return proc.stdout.decode("utf-8", errors="replace")


def ocr_text(scan, img, source: str) -> str:
    """OCR one image (plain and contrast-stretched). Records a gap when OCR cannot run."""
    if not scan.opts.ocr_enabled:
        scan.gap(source, "OCR disabled (--no-ocr): image text not read")
        return ""
    if img.width * img.height > scan.limits.max_ocr_pixels:
        scan.gap(source, "image larger than the OCR pixel budget; not read")
        return ""
    lines: List[str] = []
    seen = set()
    try:
        for variant in _variants(_flatten(img), scan.limits.max_ocr_pixels):
            for line in _ocr_one(variant, scan.opts.ocr_langs).splitlines():
                key = line.strip()
                if key and key not in seen:
                    seen.add(key)
                    lines.append(key)
    except Exception as exc:
        scan.gap(source, f"OCR unavailable ({type(exc).__name__}: {str(exc)[:120]}); "
                         "install pytesseract and tesseract-ocr")
        return ""
    return "\n".join(lines)


def _guess_text(raw: bytes) -> str:
    for encoding in ("utf-16-le", "utf-8"):
        try:
            text = raw.decode(encoding).strip("\x00 \r\n")
        except UnicodeDecodeError:
            continue
        if text and sum(ch.isprintable() for ch in text) / len(text) >= 0.9:
            return text
    return ""


def _image_metadata(scan, img, name: str) -> None:
    lines = [f"{key}: {value.strip()}" for key, value in (img.info or {}).items()
             if isinstance(value, str) and value.strip()]
    try:
        for tag, value in img.getexif().items():
            if isinstance(value, bytes):
                value = _guess_text(value)
            if isinstance(value, str) and value.strip():
                lines.append(f"exif {tag}: {value.strip()}")
    except Exception:  # odd EXIF blocks should not stop the scan
        pass
    if lines:
        scan.add_segment("\n".join(lines), "metadata", name, "image metadata")


def handle_image(scan, data: bytes, name: str, depth: int) -> None:
    from PIL import Image, ImageSequence

    try:
        img = Image.open(io.BytesIO(data))
    except Exception as exc:
        scan.gap(name, f"image could not be opened ({type(exc).__name__})")
        return
    _image_metadata(scan, img, name)
    if img.width <= 0 or img.height <= 0 or img.width * img.height > scan.limits.max_ocr_pixels:
        scan.gap(name, "image exceeds the decoded pixel budget; pixel data not loaded")
        return
    try:
        img.load()
    except Exception as exc:
        scan.gap(name, f"image pixel data could not be decoded ({type(exc).__name__})")
        return
    try:
        scan.add_raw_media("image", _raw_image_tensor(img), name, "raw image pixels")
    except Exception as exc:
        scan.gap(name, f"raw image tensor extraction failed ({type(exc).__name__})")
    for index, frame in enumerate(ImageSequence.Iterator(img), 1):
        if index > 10:
            scan.gap(name, "only the first 10 animation frames were read")
            break
        if frame.width <= 0 or frame.height <= 0 or frame.width * frame.height > scan.limits.max_ocr_pixels:
            scan.gap(name, f"animation frame {index} exceeds the decoded pixel budget; skipped")
            continue
        text = ocr_text(scan, frame, name)
        if text:
            scan.add_segment(text, "ocr", name, "image" if index == 1 else f"frame {index}", trusted=False)


def rasterize_pdf(data: bytes, pages: List[int], dpi: int, workdir: str) -> Dict[int, str]:
    """Render selected PDF pages to PNG with pdftoppm. Returns {page number: png path}."""
    if not have("pdftoppm"):
        return {}
    source = os.path.join(workdir, "source.pdf")
    with open(source, "wb") as fh:
        fh.write(data)
    rendered: Dict[int, str] = {}
    for page in pages:
        prefix = os.path.join(workdir, f"page{page}")
        proc = run_tool(["pdftoppm", "-png", "-r", str(dpi), "-f", str(page), "-l", str(page),
                         "-singlefile", source, prefix], timeout=300)
        if proc is not None and proc.returncode == 0 and os.path.exists(prefix + ".png"):
            rendered[page] = prefix + ".png"
    return rendered


# ---------------------------------------------------------------- audio and video
def _probe(path: str):
    proc = run_tool(["ffprobe", "-v", "error", *_FFMPEG_INPUT_GUARD, "-print_format", "json",
                     "-show_format", "-show_streams", path], timeout=120)
    if proc is None or proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout.decode("utf-8", errors="replace"))
    except ValueError:
        return None


def _whisper(size: str):
    """Load a faster-whisper model once per process."""
    if size not in _WHISPER_MODELS:
        from faster_whisper import WhisperModel

        _WHISPER_MODELS[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _WHISPER_MODELS[size]


def _transcribe(scan, src: str, workdir: str, name: str, duration: float) -> None:
    """Boundedly decode audio once; raw v4 audio is independent of optional ASR."""
    wav = os.path.join(workdir, "audio.wav")
    audio_budget = max(1.0, float(scan.limits.max_audio_seconds))
    decode_seconds = min(duration, audio_budget) if duration > 0 else audio_budget
    proc = run_tool(["ffmpeg", "-v", "error", *_FFMPEG_INPUT_GUARD, "-y", "-i", src, "-t", f"{decode_seconds:.3f}",
                     "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", wav], timeout=1800)
    if proc is None or proc.returncode != 0 or not os.path.exists(wav):
        scan.gap(name, "audio could not be decoded within the configured media budget")
        return

    # Raw audio path does not depend on faster-whisper or the ASR option.
    try:
        import wave
        import torch
        with wave.open(wav, "rb") as audio_file:
            channels = audio_file.getnchannels()
            sample_width = audio_file.getsampwidth()
            sample_rate = audio_file.getframerate()
            frames = audio_file.getnframes()
            if channels != 1 or sample_rate != 16000 or sample_width != 2:
                scan.gap(name, "raw audio encoder requires mono 16-bit 16 kHz PCM; decoder output differed")
            else:
                limit = int(getattr(getattr(scan.scorer, "config", None), "max_audio_samples", 2_000_000))
                take = min(frames, limit)
                pcm = audio_file.readframes(take)
                waveform = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float().div_(32768.0)
                if waveform.numel():
                    scan.add_raw_media("audio", waveform, name, "raw audio waveform 16 kHz")
                if frames > take or (duration > 0 and duration > decode_seconds):
                    scan.gap(name, f"raw audio encoder sampled at most {take / 16000:.1f} seconds")
    except Exception as exc:
        scan.gap(name, f"raw audio tensor extraction failed ({type(exc).__name__})")

    if not scan.opts.asr_enabled:
        scan.gap(name, "audio not transcribed (ASR disabled); raw-audio path was evaluated only when supported")
        return
    if duration > scan.limits.max_audio_seconds:
        scan.gap(name, "audio longer than the transcription budget; only bounded raw audio sampling was attempted")
        return
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        scan.gap(name, "audio not transcribed: install faster-whisper to enable speech-to-text")
        return

    blocks: Dict[int, List[str]] = {}
    try:
        segments, _info = _whisper(scan.opts.asr_model).transcribe(wav, vad_filter=True)
        for segment in segments:
            blocks.setdefault(int(segment.start // 30) * 30, []).append(segment.text.strip())
    except Exception as exc:
        scan.gap(name, f"speech-to-text failed ({type(exc).__name__})")
        return
    for start in sorted(blocks):
        text = " ".join(part for part in blocks[start] if part)
        if text:
            scan.add_segment(text, "transcript", name, _timestamp(start), trusted=False)


def _srt_text(srt: str) -> str:
    kept = []
    for line in srt.splitlines():
        stripped = line.strip()
        if stripped and not stripped.isdigit() and "-->" not in stripped:
            kept.append(stripped)
    return "\n".join(kept)


def _subtitles(scan, src: str, name: str, streams) -> None:
    subs = [s for s in streams if s.get("codec_type") == "subtitle"]
    for stream in subs[:4]:
        index = stream.get("index")
        codec = stream.get("codec_name", "")
        if codec in _IMAGE_SUBTITLES:
            scan.gap(name, f"image-based subtitles ({codec}) not read")
            continue
        proc = run_tool(["ffmpeg", "-v", "error", *_FFMPEG_INPUT_GUARD, "-i", src, "-map", f"0:{index}", "-f", "srt", "-"],
                        timeout=300)
        if proc is None or proc.returncode != 0:
            scan.gap(name, f"subtitle stream {index} could not be read")
            continue
        scan.add_segment(_srt_text(proc.stdout.decode("utf-8", errors="replace")),
                         "subtitle", name, f"subtitle stream {index}")


def _frames(scan, src: str, workdir: str, name: str, duration: float) -> None:
    if not scan.opts.ocr_enabled:
        scan.gap(name, "video frames not read (OCR disabled)")
        return
    interval = scan.limits.frame_interval_s
    budget = scan.limits.max_frames
    if duration > 0 and duration / interval > budget:
        scan.gap(name, f"video sampled only for its first {budget} frames")
    frame_dir = os.path.join(workdir, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    proc = run_tool(["ffmpeg", "-v", "error", *_FFMPEG_INPUT_GUARD, "-i", src, "-vf", f"fps=1/{interval}",
                     "-frames:v", str(budget), "-q:v", "3", os.path.join(frame_dir, "f%05d.jpg")],
                    timeout=1800)
    if proc is None or proc.returncode != 0:
        scan.gap(name, "video frames could not be extracted")
        return
    from PIL import Image

    seen = set()
    raw_frames = []
    configured_limit = int(getattr(getattr(scan.scorer, "config", None), "max_video_frames", 128))
    raw_limit = max(1, min(128, configured_limit, budget))
    for index, fname in enumerate(sorted(os.listdir(frame_dir))):
        try:
            with Image.open(os.path.join(frame_dir, fname)) as frame:
                frame.load()
                if len(raw_frames) < raw_limit:
                    raw_frames.append(_raw_image_tensor(frame.copy()))
                text = ocr_text(scan, frame.copy(), name)
        except Exception as exc:
            scan.gap(name, f"video frame could not be read ({type(exc).__name__})")
            continue
        key = " ".join(text.split()).lower()
        if key and key not in seen:  # repeated on-screen text is reported once
            seen.add(key)
            scan.add_segment(text, "ocr", name, f"frame @{_timestamp(index * interval)}", trusted=False)
    if raw_frames:
        import torch
        try:
            scan.add_raw_media("video", torch.stack(raw_frames), name,
                               f"sampled raw frames (interval={interval}s)")
            if len(os.listdir(frame_dir)) > len(raw_frames):
                scan.gap(name, f"raw video encoder sampled {len(raw_frames)} frames; remaining extracted frames were OCR-only")
        except Exception as exc:
            scan.gap(name, f"raw video tensor extraction failed ({type(exc).__name__})")


def handle_media(scan, data: bytes, name: str, depth: int) -> None:
    if not (have("ffmpeg") and have("ffprobe")):
        scan.gap(name, "audio/video not read: ffmpeg and ffprobe are not installed")
        return
    with tempfile.TemporaryDirectory() as workdir:
        suffix = os.path.splitext(name)[1].lower()
        src = os.path.join(workdir, "media" + (suffix if suffix in _MEDIA_SUFFIXES else ".bin"))
        with open(src, "wb") as fh:
            fh.write(data)
        info = _probe(src)
        if info is None:
            scan.gap(name, "media could not be probed by ffprobe")
            return
        streams = info.get("streams") or []
        fmt = info.get("format") or {}
        duration = _as_float(fmt.get("duration"))
        tags = [f"{k}: {v}" for k, v in (fmt.get("tags") or {}).items() if str(v).strip()]
        for stream in streams:
            tags += [f"stream {stream.get('index')} {k}: {v}"
                     for k, v in (stream.get("tags") or {}).items() if str(v).strip()]
        if tags:
            scan.add_segment("\n".join(tags), "metadata", name, "media tags")
        if any(s.get("codec_type") == "audio" for s in streams):
            _transcribe(scan, src, workdir, name, duration)
        _subtitles(scan, src, name, streams)
        if any(s.get("codec_type") == "video" for s in streams):
            _frames(scan, src, workdir, name, duration)
