"""Identify an input from its leading bytes. Extensions are only a hint for text files."""
from __future__ import annotations

import io
import os
import zipfile


def kind_of(data: bytes, name: str) -> str:
    ext = os.path.splitext(name.lower())[1]
    head = data[:32]
    if head.startswith(b"%PDF-"):
        return "pdf"
    if (head.startswith(b"\x89PNG\r\n\x1a\n") or head[:3] == b"\xff\xd8\xff"
            or head[:6] in (b"GIF87a", b"GIF89a") or head[:4] in (b"II*\x00", b"MM\x00*")):
        return "image"
    if head[:4] == b"RIFF":
        sub = head[8:12]
        if sub == b"WEBP":
            return "image"
        if sub in (b"WAVE", b"AVI "):
            return "media"
    if head[:2] == b"BM" and ext == ".bmp":
        return "image"
    if (head[:3] == b"ID3" or head[:4] == b"fLaC" or head[:4] == b"OggS"
            or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        return "media"
    if head[4:8] == b"ftyp" or head[:4] == b"\x1a\x45\xdf\xa3":  # MP4/MOV/M4A, Matroska/WebM
        return "media"
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        return "zip"
    if head[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":  # legacy .doc/.xls/.ppt
        return "ole"
    if len(data) > 262 and data[257:262] == b"ustar":
        return "tar"
    if ext in {".eml", ".mime", ".mht", ".mhtml"} and _looks_textual(data) and _looks_like_email(data):
        return "email"
    if _looks_textual(data):
        return "text"
    return "binary"


def expected_kind(name: str) -> str | None:
    """Return an extension-based expectation only for formats the scanner identifies reliably."""
    ext = os.path.splitext(name.lower())[1]
    expected = {
        ".pdf": "pdf", ".docx": "docx", ".docm": "docx", ".dotx": "docx", ".dotm": "docx",
        ".pptx": "pptx", ".pptm": "pptx", ".potx": "pptx", ".potm": "pptx",
        ".xlsx": "xlsx", ".xlsm": "xlsx", ".xltx": "xlsx", ".xltm": "xlsx", ".xlam": "xlsx",
        ".odt": "odt", ".epub": "epub", ".doc": "ole", ".xls": "ole", ".ppt": "ole",
        ".png": "image", ".jpg": "image", ".jpeg": "image", ".gif": "image",
        ".webp": "image", ".tif": "image", ".tiff": "image", ".bmp": "image",
        ".wav": "media", ".mp3": "media", ".flac": "media", ".ogg": "media",
        ".mp4": "media", ".mov": "media", ".mkv": "media", ".webm": "media",
        ".gz": "gzip", ".tgz": "gzip", ".tar": "tar",
        ".txt": "text", ".md": "text", ".markdown": "text", ".json": "text",
        ".html": "text", ".htm": "text", ".xml": "text", ".csv": "text",
        ".py": "text", ".js": "text", ".ts": "text", ".sh": "text", ".ps1": "text",
        ".bat": "text", ".cmd": "text", ".yml": "text", ".yaml": "text", ".toml": "text",
        ".rtf": "text", ".eml": "email", ".mime": "email", ".mht": "email", ".mhtml": "email",
    }
    return expected.get(ext)


def refine_zip(data: bytes) -> str:
    """Return a ZIP-based document type without unbounded reads from the mimetype member."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            # Avoid making a second full copy of the member-name table. ZipFile has
            # already parsed its directory; this single pass only keeps the few flags
            # needed to identify common OOXML packages.
            has_word = has_ppt = has_xl = False
            for item in zf.infolist():
                if item.filename == "word/document.xml":
                    has_word = True
                elif item.filename == "ppt/presentation.xml":
                    has_ppt = True
                elif item.filename == "xl/workbook.xml":
                    has_xl = True
            info = next((item for item in zf.infolist() if item.filename == "mimetype"), None)
            if info is not None and info.file_size <= 64:
                with zf.open(info) as stream:
                    mimetype = stream.read(65)
                if mimetype == b"application/vnd.oasis.opendocument.text":
                    return "odt"
                if mimetype == b"application/epub+zip":
                    return "epub"
            if has_word:
                return "docx"
            if has_ppt:
                return "pptx"
            if has_xl:
                return "xlsx"
    except (zipfile.BadZipFile, RuntimeError, KeyError, ValueError, OSError, EOFError):
        pass
    return "archive"


def _looks_textual(data: bytes) -> bool:
    sample = data[:65536]
    if sample.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff",
                          b"\xff\xfe", b"\xfe\xff")):  # UTF-16/32 BOM
        return True
    if b"\x00" in sample:
        # Text generated as UTF-16/32 is often missing a BOM. Accept it only when
        # NULs form the expected byte lanes and the non-NUL lane is predominantly
        # printable ASCII; arbitrary binary data usually fails this test.
        if _looks_like_bomless_unicode_text(sample):
            return True
        return _guess_non_ascii_utf16(sample) is not None
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.start < len(sample) - 4:  # an error only at the cut point is fine
            return _guess_non_ascii_utf16(sample) is not None
    controls = sum(1 for b in sample if b < 32 and b not in (9, 10, 12, 13, 27))
    return controls <= max(1, len(sample) // 100)


def _looks_like_bomless_unicode_text(sample: bytes) -> bool:
    if len(sample) < 16:
        return False
    n = len(sample)
    # UTF-32 first, because ASCII UTF-32 also satisfies the weaker UTF-16 test.
    groups = [sample[i::4] for i in range(4)]
    zero_ratios = [part.count(0) / max(1, len(part)) for part in groups]
    for order in ((1, 2, 3), (0, 1, 2)):
        lane = 0 if order[0] == 1 else 3
        other = [zero_ratios[i] for i in range(4) if i != lane]
        if zero_ratios[lane] < 0.05 and all(value > 0.7 for value in other):
            nonzero = bytes(sample[i] for i in range(n) if (i % 4) == lane)
            if nonzero and sum(32 <= b < 127 or b in (9, 10, 13) for b in nonzero) / len(nonzero) > 0.85:
                return True
    even = sample[0::2]
    odd = sample[1::2]
    even_zero = even.count(0) / max(1, len(even))
    odd_zero = odd.count(0) / max(1, len(odd))
    if odd_zero > 0.3 and even_zero < 0.05:
        lane = even
    elif even_zero > 0.3 and odd_zero < 0.05:
        lane = odd
    else:
        return False
    return sum(32 <= b < 127 or b in (9, 10, 13) for b in lane) / max(1, len(lane)) > 0.85


def guess_bomless_unicode_encoding(data: bytes) -> str | None:
    """Guess BOM-less UTF-16/32 only when byte-lane or decoded-text evidence is strong."""
    sample = data[:65536]
    if not sample:
        return None
    if _looks_like_bomless_unicode_text(sample):
        groups = [sample[i::4] for i in range(4)]
        zero_ratios = [part.count(0) / max(1, len(part)) for part in groups]
        if zero_ratios[0] < 0.05 and all(zero_ratios[i] > 0.7 for i in (1, 2, 3)):
            return "utf-32-le"
        if zero_ratios[3] < 0.05 and all(zero_ratios[i] > 0.7 for i in (0, 1, 2)):
            return "utf-32-be"
        even, odd = sample[0::2], sample[1::2]
        even_zero = even.count(0) / max(1, len(even))
        odd_zero = odd.count(0) / max(1, len(odd))
        if odd_zero > 0.3 and even_zero < 0.05:
            return "utf-16-le"
        if even_zero > 0.3 and odd_zero < 0.05:
            return "utf-16-be"
    return _guess_non_ascii_utf16(sample)


def _guess_non_ascii_utf16(sample: bytes) -> str | None:
    """Use Unicode character statistics for BOM-less UTF-16 whose text has few NULs."""
    if len(sample) < 16:
        return None
    candidate = sample[:len(sample) - (len(sample) % 2)]
    ranked = []
    for encoding in ("utf-16-le", "utf-16-be"):
        try:
            decoded = candidate.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            continue
        if not decoded:
            continue
        printable = sum(ch.isprintable() or ch.isspace() for ch in decoded) / len(decoded)
        meaningful = sum(ch.isalpha() or ch.isdigit() or ch.isspace() for ch in decoded) / len(decoded)
        common_space = sum(ch in " \t\r\n" for ch in decoded) / len(decoded)
        # Wrong-endian decodes of arbitrary bytes often look printable too. For
        # BOM-less natural-language text, common whitespace is a useful discriminator.
        score = common_space * 4.0 + meaningful + printable
        ranked.append((score, common_space, printable, meaningful, encoding))
    ranked.sort(reverse=True)
    if not ranked:
        return None
    score, common_space, printable, meaningful, encoding = ranked[0]
    if common_space > 0 and printable >= 0.90 and meaningful >= 0.60:
        return encoding
    return None


def _looks_like_email(data: bytes) -> bool:
    head = data[:8192].replace(b"\r\n", b"\n").lower()
    return (b"\n\n" in head and
            any(line.startswith(prefix) for line in head.split(b"\n")[:100]
                for prefix in (b"from:", b"to:", b"subject:", b"mime-version:", b"content-type:")))
