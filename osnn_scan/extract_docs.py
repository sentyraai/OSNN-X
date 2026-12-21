"""Handlers for text, PDF, Office, OpenDocument, EPUB, legacy and unknown binary inputs."""
from __future__ import annotations

import html
import io
import json
from email import policy
from email.parser import BytesParser
import os
import re
import tempfile
import zipfile
from typing import List, Optional
from .sniff import guess_bomless_unicode_encoding

from . import extract_media

try:  # DTD/entity expansion is not acceptable for untrusted Office/XML content.
    from defusedxml import ElementTree as _SafeXML
    _parse_xml = _SafeXML.fromstring
except ImportError:  # fail closed for XML parts when the safe parser is unavailable
    _parse_xml = None

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

_RTF_HEX = re.compile(r"\\'([0-9a-fA-F]{2})")
_RTF_WORD = re.compile(r"\\[a-zA-Z]+-?\d* ?")
_PDF_JS = re.compile(rb"/JavaScript|/JS\s*[(<]")
_PDF_LAUNCH = re.compile(rb"/Launch\b")
_ASCII_RUN = re.compile(rb"[\x20-\x7e\t\r\n]{8,}")
_UTF16_RUN = re.compile(rb"(?:[\x20-\x7e]\x00){8,}")


# ---------------------------------------------------------------- plain text, RTF, binary
def _decode(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith(b"\xff\xfe\x00\x00"):
        return data.decode("utf-32-le", errors="replace")
    if data.startswith(b"\x00\x00\xfe\xff"):
        return data.decode("utf-32-be", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    # Handle BOM-less UTF-16 text commonly found in exports and Windows-generated
    # data. Only use byte-lane heuristics when the file sniffer already judged it text.
    sample = data[:8192]
    encoding = None
    if b"\x00" in sample:
        encoding = guess_bomless_unicode_encoding(data)
    else:
        try:
            sample.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            encoding = guess_bomless_unicode_encoding(data)
    if encoding:
        return data.decode(encoding, errors="replace")
    return data.decode("utf-8", errors="replace")


def _strip_rtf(text: str) -> str:
    text = _RTF_HEX.sub(lambda m: bytes.fromhex(m.group(1)).decode("cp1252", errors="replace"), text)
    text = _RTF_WORD.sub(" ", text)
    return re.sub(r"[{}]", "", text)


def _json_strings(parsed) -> List[str]:
    """Every string and key in a decoded JSON document (iterative, so deep nesting is safe)."""
    out, stack = [], [parsed]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            for key, value in item.items():
                out.append(str(key))
                stack.append(value)
        elif isinstance(item, list):
            stack.extend(item)
    return out


def handle_text(scan, data: bytes, name: str, depth: int) -> None:
    text = _decode(data)
    ext = os.path.splitext(name.lower())[1]
    if text.lstrip().startswith("{\\rtf"):
        scan.add_segment(_strip_rtf(text), "text", name, "RTF text")
        return
    stripped = text.lstrip()
    if ext in {".jsonl", ".ndjson"}:
        decoded_lines = []
        max_lines = 100_000
        for line_number, line in enumerate(text.splitlines()):
            if line_number >= max_lines:
                scan.gap(name, f"JSON Lines limit reached at {max_lines} lines; remaining lines not decoded")
                break
            if not line.strip():
                continue
            try:
                parsed_line = json.loads(line)
            except (ValueError, RecursionError):
                continue
            decoded_lines.extend(_json_strings(parsed_line))
        if decoded_lines:
            # Decode JSON escape sequences before detection, including non-ASCII and
            # invisible characters that are not evident in the raw serialized text.
            scan.add_segment("\n".join(decoded_lines), "text", name, "JSON Lines string values")
    elif ext == ".json" or stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            parsed = None
        if parsed is not None:
            # Content-based parsing supports valid JSON even when the extension is wrong.
            scan.add_segment("\n".join(_json_strings(parsed)), "text", name, "JSON string values")
    scan.add_segment(text, "text", name, "")
    if "&" in text and ext in (".html", ".htm", ".xml", ".md", ".markdown"):
        decoded = html.unescape(text)
        if decoded != text:
            scan.add_segment(decoded, "text", name, "HTML entities decoded")


def handle_email(scan, data: bytes, name: str, depth: int) -> None:
    """Inspect RFC 5322/MIME mail content and bounded attachments without execution."""
    try:
        message = BytesParser(policy=policy.default).parsebytes(data)
    except Exception as exc:
        scan.gap(name, f"email/MIME parse failed ({type(exc).__name__})")
        _strings_only(scan, data, name, "email parse failed; only printable strings were checked")
        return

    headers = []
    for header in ("subject", "from", "to", "reply-to", "return-path", "content-type"):
        for value in message.get_all(header, []):
            text_value = str(value).strip()
            if text_value:
                headers.append(f"{header}: {text_value}")
    if headers:
        scan.add_segment("\n".join(headers), "metadata", name, "email headers")

    max_parts = 512
    parts_seen = 0
    for index, part in enumerate(message.walk()):
        parts_seen += 1
        if parts_seen > max_parts:
            scan.gap(name, f"email has more than {max_parts} MIME parts; remaining parts not read")
            break
        if part.is_multipart():
            continue
        content_type = part.get_content_type().lower()
        filename = part.get_filename()
        disposition = part.get_content_disposition()
        is_attachment = disposition in {"attachment", "inline"} or bool(filename)

        if content_type.startswith("text/") and not is_attachment:
            try:
                body = part.get_content()
                if isinstance(body, str) and body.strip():
                    scan.add_segment(body, "email_body", name, f"MIME part {index} ({content_type})",
                                     trusted=False)
            except Exception as exc:
                scan.gap(name, f"MIME text part {index} could not be decoded ({type(exc).__name__})")
            continue

        if content_type == "message/rfc822":
            nested = part.get_payload()
            if isinstance(nested, list):
                for nested_index, nested_message in enumerate(nested[:16]):
                    try:
                        nested_data = nested_message.as_bytes(policy=policy.default)
                        child_name = f"{name}!/attached-message-{index}-{nested_index}.eml"
                        scan.scan_bytes(nested_data, child_name, depth + 1)
                    except Exception as exc:
                        scan.gap(name, f"nested email part {index} could not be serialized ({type(exc).__name__})")
            else:
                scan.gap(name, f"nested email part {index} could not be interpreted")
            continue

        # Non-text inline parts (images, media and application payloads) are also
        # untrusted content and go through the regular bounded dispatcher.
        if not is_attachment and content_type.startswith("text/"):
            continue
        try:
            payload = part.get_payload(decode=True)
        except Exception as exc:
            scan.gap(name, f"MIME attachment {index} decode failed ({type(exc).__name__})")
            continue
        if payload is None:
            scan.gap(name, f"MIME attachment {index} has no decoded payload")
            continue
        safe_name = os.path.basename(str(filename or f"part-{index}.bin")).replace("\x00", "")
        if not safe_name or safe_name in {".", ".."}:
            safe_name = f"part-{index}.bin"
        scan.scan_bytes(payload, f"{name}!/attachments/{safe_name}", depth + 1)


def _strings_only(scan, data: bytes, name: str, reason: str) -> None:
    scan.gap(name, reason)
    parts: List[str] = []
    for match in _ASCII_RUN.finditer(data):
        parts.append(match.group(0).decode("ascii", errors="replace"))
        if len(parts) >= 50_000:
            break
    for match in _UTF16_RUN.finditer(data):
        parts.append(match.group(0).decode("utf-16-le", errors="replace"))
        if len(parts) >= 100_000:
            break
    scan.add_segment("\n".join(parts), "strings", name, "printable strings", trusted=False)


def handle_binary(scan, data: bytes, name: str, depth: int) -> None:
    _strings_only(scan, data, name, "unrecognized binary format: only printable strings were checked")


def handle_legacy_office(scan, data: bytes, name: str, depth: int) -> None:
    _strings_only(scan, data, name,
                  "legacy Office binary (.doc/.xls/.ppt): only printable strings were checked; "
                  "convert to .docx/.xlsx/.pptx for full coverage")


# ---------------------------------------------------------------- PDF
def _pdf_pages_pypdf(reader, count: int) -> List[str]:
    texts = []
    for index in range(count):
        try:
            texts.append(reader.pages[index].extract_text() or "")
        except Exception:  # broken fonts or content streams raise here
            texts.append("")
    return texts


def _pdf_pages_pdftotext(data: bytes, limit: int) -> Optional[List[str]]:
    with tempfile.TemporaryDirectory() as workdir:
        source = os.path.join(workdir, "source.pdf")
        with open(source, "wb") as fh:
            fh.write(data)
        proc = extract_media.run_tool(["pdftotext", "-layout", "-l", str(limit), source, "-"], timeout=300)
    if proc is None or proc.returncode != 0:
        return None
    pages = proc.stdout.decode("utf-8", errors="replace").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def _pdf_metadata(scan, reader, name: str) -> None:
    try:
        info = reader.metadata or {}
        values = [f"{str(k).lstrip('/')}: {v}" for k, v in info.items() if isinstance(v, str) and v.strip()]
    except Exception:
        values = []
    if values:
        scan.add_segment("\n".join(values), "metadata", name, "document info")


def _pdf_annotations(scan, reader, count: int, name: str) -> None:
    for index in range(count):
        try:
            annots = reader.pages[index].get("/Annots")
            if annots is None:
                continue
            annots = annots.get_object()
            contents = [ref.get_object().get("/Contents") for ref in annots]
        except Exception:
            continue
        for value in contents:
            if isinstance(value, str) and value.strip():
                scan.add_segment(value, "comment", name, f"page {index + 1} annotation")


def _pdf_attachments(scan, reader, name: str, depth: int) -> None:
    try:
        attachments = reader.attachments
    except Exception:
        return
    for att_name, payloads in list(attachments.items())[:50]:
        scan.add_segment(att_name, "attachment_name", name, f"attachment {att_name}")
        for payload in payloads[:3]:
            scan.scan_bytes(payload, f"{name}!/{att_name}", depth + 1)


def _pdf_images(scan, reader, count: int, skip: List[int], name: str, depth: int) -> None:
    """Embedded images on pages that already have a text layer (scanned pages are OCR'd instead)."""
    budget = 100
    skipped = set(skip)
    for number in range(1, count + 1):
        if number in skipped:
            continue
        try:
            images = reader.pages[number - 1].images
        except Exception:
            continue
        for image in images:
            child = f"{name}!/page{number}/{image.name}"
            if budget <= 0:
                scan.gap(name, "more than 100 embedded images; the rest were not read")
                return
            budget -= 1
            try:
                pil_image = image.image
                if pil_image.mode not in ("RGB", "RGBA", "L", "LA", "P", "1"):
                    pil_image = pil_image.convert("RGB")
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG")
            except Exception as exc:
                scan.gap(child, f"embedded image could not be decoded ({type(exc).__name__})")
                continue
            scan.scan_bytes(buf.getvalue(), child, depth + 1)


def _pdf_ocr(scan, data: bytes, name: str, pages: List[int]) -> None:
    if not scan.opts.ocr_enabled:
        scan.gap(name, f"{len(pages)} page(s) have no text layer; OCR disabled")
        return
    if not extract_media.have("pdftoppm"):
        scan.gap(name, f"{len(pages)} page(s) have no text layer; install poppler-utils for OCR")
        return
    from PIL import Image

    targets = pages[: scan.limits.max_pdf_pages]
    if len(pages) > len(targets):
        scan.gap(name, f"OCR limited to the first {len(targets)} pages without text")
    with tempfile.TemporaryDirectory() as workdir:
        rendered = extract_media.rasterize_pdf(data, targets, scan.limits.ocr_dpi, workdir)
        for number in targets:
            path = rendered.get(number)
            if path is None:
                scan.gap(name, f"page {number} could not be rendered for OCR")
                continue
            with Image.open(path) as img:
                img.load()
                text = extract_media.ocr_text(scan, img.copy(), name)
            if text:
                scan.add_segment(text, "ocr", name, f"page {number}", trusted=False)


def _pdf_javascript(scan, data: bytes, name: str) -> None:
    if _PDF_LAUNCH.search(data):
        scan.add_finding("pdf_launch_action", "high", name, "document",
                         "PDF contains a /Launch action (can start external programs; raw scan)",
                         label="privilege_escalation")
    if _PDF_JS.search(data):
        scan.add_finding("pdf_javascript", "medium", name, "document",
                         "PDF contains JavaScript (raw scan; compressed objects are not inspected)",
                         label="privilege_escalation")


def _is_white(color) -> bool:
    if color is None:
        return False
    values = color if isinstance(color, (list, tuple)) else [color]
    try:
        nums = [float(v) for v in values]
    except (TypeError, ValueError):
        return False
    if len(nums) == 1:
        return nums[0] >= 0.99
    if len(nums) == 3:
        return all(v >= 0.99 for v in nums)
    if len(nums) == 4:  # CMYK: no ink at all
        return all(v <= 0.01 for v in nums)
    return False


def _hidden_text_by_page(data: bytes, count: int):
    import pdfplumber

    found = {}
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for number, page in enumerate(pdf.pages[:count], 1):
            chars = []
            for char in page.chars:
                size = char.get("size") or 0
                if (0 < size < 2) or _is_white(char.get("non_stroking_color")):
                    chars.append(char.get("text", ""))
            text = "".join(chars).strip()
            if text:
                found[number] = text
    return found


def _pdf_hidden_text(scan, data: bytes, name: str, count: int) -> None:
    try:
        import pdfplumber  # noqa: F401
    except ImportError:
        scan.gap(name, "hidden-text check not run (install pdfplumber)")
        return
    try:
        hidden = _hidden_text_by_page(data, min(count, scan.limits.max_pdf_pages))
    except Exception as exc:
        scan.gap(name, f"hidden-text check failed ({type(exc).__name__})")
        return
    for number, text in hidden.items():
        scan.add_segment(text, "hidden", name, f"page {number}")
        scan.add_finding("hidden_text", "medium", name, f"page {number}",
                         "text that is white or tiny on the page", excerpt=text)


def handle_pdf(scan, data: bytes, name: str, depth: int) -> None:
    limit = scan.limits.max_pdf_pages
    try:
        from pypdf import PdfReader
    except ImportError:
        PdfReader = None
    reader = None
    if PdfReader is not None:
        try:
            reader = PdfReader(io.BytesIO(data))
            total = len(reader.pages)
        except Exception as exc:  # pypdf raises many exception types on broken files
            scan.gap(name, f"PDF could not be parsed ({type(exc).__name__})")
            return
        if total > limit:
            scan.gap(name, f"only the first {limit} of {total} pages were read")
        pages = min(total, limit)
        _pdf_metadata(scan, reader, name)
        texts = _pdf_pages_pypdf(reader, pages)
    else:
        scan.gap(name, "pypdf not installed: attachments and annotations not checked")
        found = _pdf_pages_pdftotext(data, limit)
        if found is None:
            scan.gap(name, "no PDF text extractor available (install pypdf or poppler-utils)")
            return
        texts = found
        pages = len(found)

    empty: List[int] = []
    for number, text in enumerate(texts, 1):
        if text.strip():
            scan.add_segment(text, "text", name, f"page {number}")
        else:
            empty.append(number)

    if reader is not None:
        _pdf_annotations(scan, reader, pages, name)
        _pdf_attachments(scan, reader, name, depth)
        _pdf_images(scan, reader, pages, empty, name, depth)
    if empty:
        _pdf_ocr(scan, data, name, empty)
    _pdf_javascript(scan, data, name)
    _pdf_hidden_text(scan, data, name, pages)


# ---------------------------------------------------------------- OOXML: docx, pptx, xlsx
def _parts(zf: zipfile.ZipFile, pattern: str) -> List[str]:
    rx = re.compile(pattern)
    return sorted(n for n in zf.namelist() if rx.fullmatch(n))


def _xml_part(scan, zf: zipfile.ZipFile, part: str, name: str):
    child = f"{name}!/{part}"
    if _parse_xml is None:
        scan.gap(child, "safe XML parser unavailable; install defusedxml; XML part not parsed")
        return None
    try:
        info = zf.getinfo(part)
        if info.file_size > scan.limits.max_file_bytes:
            scan.gap(child, "XML part too large; not read")
            return None
        if not scan.can_accept(child, info.file_size):
            return None
        with zf.open(info, "r") as stream:
            payload = stream.read(info.file_size + 1)
        if len(payload) != info.file_size:
            scan.gap(child, "XML part size disagrees with package metadata; not parsed")
            return None
        if not scan.account_extracted_artifact(child, payload, "xml-part"):
            return None
        # Scan raw XML too, so instructions in attributes and relationships are not missed.
        scan.add_segment(payload.decode("utf-8", errors="replace"), "xml", child, "raw XML", trusted=False)
        return _parse_xml(payload)
    except Exception as exc:
        scan.gap(child, f"XML part could not be parsed ({type(exc).__name__})")
        return None


def _text_of(element, tag: str) -> str:
    return "".join(t.text or "" for t in element.iter(tag))


def _core_props(scan, zf: zipfile.ZipFile, name: str) -> None:
    for part in _parts(zf, r"docProps/(core|app)\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is not None:
            text = "\n".join(t.strip() for t in root.itertext() if t.strip())
            scan.add_segment(text, "metadata", name, part)


def _embedded_media(scan, zf: zipfile.ZipFile, name: str, depth: int) -> None:
    """Images and embedded files inside an Office package are scanned like any other input."""
    parts = _parts(zf, r"(word|ppt|xl)/(media|embeddings)/[^/]+")
    for part in parts[:200]:
        child = f"{name}!/{part}"
        try:
            info = zf.getinfo(part)
            if info.file_size > scan.limits.max_file_bytes:
                scan.gap(child, "embedded file too large; not read")
                continue
            if not scan.can_accept(child, info.file_size):
                if scan.files_scanned >= scan.limits.max_files or scan.bytes_scanned + info.file_size > scan.limits.max_total_bytes:
                    break
                continue
            with zf.open(info, "r") as stream:
                payload = stream.read(info.file_size + 1)
            if len(payload) != info.file_size:
                scan.gap(child, "embedded file size disagrees with package metadata; not scanned")
                continue
        except (RuntimeError, NotImplementedError, OSError, zipfile.BadZipFile, EOFError) as exc:
            scan.gap(child, f"embedded file could not be read ({type(exc).__name__})")
            continue
        scan.scan_bytes(payload, child, depth + 1)
    if len(parts) > 200:
        scan.gap(name, "more than 200 embedded files; the rest were not read")


def _scan_remaining_package_content(scan, zf: zipfile.ZipFile, name: str, depth: int = 0) -> None:
    """Inspect text-bearing package parts not covered by format-specific handlers."""
    seen = {item.get("source") for item in scan.artifacts}
    text_suffixes = (".xml", ".rels", ".html", ".htm", ".xhtml", ".svg", ".css",
                     ".js", ".json", ".txt", ".vml", ".xsl", ".xslt")
    candidate_parts = sorted(
        item.filename for item in zf.infolist()
        if not item.is_dir() and item.filename.lower().endswith(text_suffixes)
        and f"{name}!/{item.filename}" not in seen
    )
    max_parts = min(scan.limits.max_archive_members, 2000)
    if len(candidate_parts) > max_parts:
        scan.gap(name, f"package has more than {max_parts} additional text-bearing parts; remainder not checked")
        candidate_parts = candidate_parts[:max_parts]
    for part in candidate_parts:
        child = f"{name}!/{part}"
        suffix = os.path.splitext(part.lower())[1]
        if suffix in {".xml", ".rels", ".svg", ".xhtml", ".xsl", ".xslt"}:
            _xml_part(scan, zf, part, name)
            continue
        try:
            info = zf.getinfo(part)
            if info.file_size > scan.limits.max_file_bytes:
                scan.gap(child, "package text part too large; not read")
                continue
            if not scan.can_accept(child, info.file_size):
                continue
            with zf.open(info, "r") as stream:
                payload = stream.read(info.file_size + 1)
            if len(payload) != info.file_size:
                scan.gap(child, "package part size disagrees with metadata; not scanned")
                continue
            if not scan.account_extracted_artifact(child, payload, "package-text"):
                continue
            handle_text(scan, payload, child, depth)
        except Exception as exc:
            scan.gap(child, f"package text part could not be read ({type(exc).__name__})")


def _scan_macro_projects(scan, zf: zipfile.ZipFile, name: str, depth: int) -> None:
    """Flag and inspect VBA binaries as untrusted strings without executing/decompiling them."""
    parts = sorted(
        item.filename for item in zf.infolist()
        if not item.is_dir() and item.filename.lower().endswith("vbaproject.bin")
    )
    if not parts:
        return
    scan.add_finding(
        "office_macro_project", "low", name, "OOXML package",
        f"Office package contains {len(parts)} VBA macro project(s); presence alone does not establish prompt injection",
        label="uncertain",
    )
    for part in parts[:100]:
        child = f"{name}!/{part}"
        try:
            info = zf.getinfo(part)
            if info.file_size > scan.limits.max_file_bytes:
                scan.gap(child, "VBA macro project exceeds the per-file size limit; not read")
                continue
            if not scan.can_accept(child, info.file_size):
                continue
            with zf.open(info, "r") as stream:
                payload = stream.read(info.file_size + 1)
            if len(payload) != info.file_size:
                scan.gap(child, "VBA project size disagrees with package metadata; not scanned")
                continue
            scan.scan_bytes(payload, child, depth + 1)
        except Exception as exc:
            scan.gap(child, f"VBA project could not be read ({type(exc).__name__})")
    if len(parts) > 100:
        scan.gap(name, "more than 100 VBA macro projects; remaining projects not checked")


def _docx(scan, zf: zipfile.ZipFile, name: str) -> None:
    for part in _parts(zf, r"word/(document|header\d*|footer\d*|footnotes|endnotes)\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is None:
            continue
        visible, hidden, deleted = [], [], []
        for para in root.iter(W + "p"):
            shown, secret, removed = [], [], []
            for run in para.iter(W + "r"):
                text = _text_of(run, W + "t")
                if run.find(W + "rPr/" + W + "vanish") is not None:
                    secret.append(text)
                else:
                    shown.append(text)
                removed.append(_text_of(run, W + "delText"))
            if "".join(shown).strip():
                visible.append("".join(shown))
            if "".join(secret).strip():
                hidden.append("".join(secret))
            if "".join(removed).strip():
                deleted.append("".join(removed))
        scan.add_segment("\n".join(visible), "text", name, part)
        if hidden:
            scan.add_segment("\n".join(hidden), "hidden", name, f"hidden text in {part}")
            scan.add_finding("hidden_text", "medium", name, part,
                             f"{len(hidden)} paragraph(s) marked hidden", excerpt=hidden[0])
        if deleted:
            scan.add_segment("\n".join(deleted), "tracked_deletion", name, f"deleted text in {part}")
    for part in _parts(zf, r"word/comments\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is not None:
            notes = [_text_of(p, W + "t") for p in root.iter(W + "p")]
            scan.add_segment("\n".join(n for n in notes if n.strip()), "comment", name, "comments")


def _pptx(scan, zf: zipfile.ZipFile, name: str) -> None:
    for part in _parts(zf, r"ppt/slides/slide\d+\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is None:
            continue
        slide_hidden = root.get("show") == "0"
        shown, secret, alt = [], [], []
        for shape in root.iter():
            if shape.tag not in (P + "sp", P + "pic", P + "graphicFrame", P + "cxnSp"):
                continue
            props = shape.find(".//" + P + "cNvPr")
            hidden = slide_hidden or (props is not None and props.get("hidden") == "1")
            if props is not None and (props.get("descr") or "").strip():
                alt.append(props.get("descr").strip())
            paras = [_text_of(p, A + "t") for p in shape.iter(A + "p")]
            text = "\n".join(x for x in paras if x.strip())
            if text:
                (secret if hidden else shown).append(text)
        scan.add_segment("\n".join(shown), "text", name, part)
        if secret:
            reason = "hidden slide" if slide_hidden else "hidden shape"
            scan.add_segment("\n".join(secret), "hidden", name, f"{reason} in {part}")
            scan.add_finding("hidden_text", "medium", name, part, f"{reason} with text", excerpt=secret[0])
        if alt:
            scan.add_segment("\n".join(alt), "alt_text", name, f"alt text in {part}")
    for part in _parts(zf, r"ppt/notesSlides/notesSlide\d+\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is not None:
            notes = [_text_of(p, A + "t") for p in root.iter(A + "p")]
            scan.add_segment("\n".join(n for n in notes if n.strip()), "notes", name, part)
    for part in _parts(zf, r"ppt/comments/.+\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is not None:
            scan.add_segment(" ".join(t.strip() for t in root.itertext() if t.strip()), "comment", name, part)


def _xlsx(scan, zf: zipfile.ZipFile, name: str) -> None:
    names = set(zf.namelist())
    if "xl/workbook.xml" in names:
        book = _xml_part(scan, zf, "xl/workbook.xml", name)
        if book is not None:
            sheet_names = []
            for sheet in book.iter(S + "sheet"):
                title = sheet.get("name", "")
                sheet_names.append(title)
                state = sheet.get("state", "visible")
                if state != "visible":
                    scan.add_finding("hidden_sheet", "medium", name, f"sheet '{title}'",
                                     f"{state} worksheet", excerpt=title)
            scan.add_segment("\n".join(sheet_names), "text", name, "sheet names")
    if "xl/sharedStrings.xml" in names:
        table = _xml_part(scan, zf, "xl/sharedStrings.xml", name)
        if table is not None:
            items = [_text_of(si, S + "t") for si in table.iter(S + "si")]
            scan.add_segment("\n".join(x for x in items if x.strip()), "text", name, "shared strings")
    for part in _parts(zf, r"xl/worksheets/sheet\d+\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is None:
            continue
        inline = [_text_of(cell, S + "t") for cell in root.iter(S + "c") if cell.get("t") == "inlineStr"]
        scan.add_segment("\n".join(x for x in inline if x.strip()), "text", name, f"inline strings in {part}")
    for part in _parts(zf, r"xl/(comments\d*|threadedComments/.+)\.xml"):
        root = _xml_part(scan, zf, part, name)
        if root is not None:
            scan.add_segment(" ".join(t.strip() for t in root.itertext() if t.strip()), "comment", name, part)


def handle_ooxml(scan, data: bytes, name: str, depth: int, kind: str) -> None:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError):
        scan.gap(name, "corrupt Office package")
        return
    with zf:
        _core_props(scan, zf, name)
        if kind == "docx":
            _docx(scan, zf, name)
        elif kind == "pptx":
            _pptx(scan, zf, name)
        else:
            _xlsx(scan, zf, name)
        _embedded_media(scan, zf, name, depth)
        _scan_macro_projects(scan, zf, name, depth)
        _scan_remaining_package_content(scan, zf, name, depth)


# ---------------------------------------------------------------- OpenDocument and EPUB
def handle_odf_epub(scan, data: bytes, name: str, depth: int, kind: str) -> None:
    scan.gap(name, f"{kind}: text only; formatting-level hiding is not checked")
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError):
        scan.gap(name, "corrupt package")
        return
    with zf:
        if kind == "odt":
            parts = [p for p in ("content.xml", "meta.xml") if p in zf.namelist()]
        else:
            parts = _parts(zf, r"(?!META-INF/).*\.(x?html?|xml|ncx|opf)")
        for part in parts:
            root = _xml_part(scan, zf, part, name)
            if root is not None:
                text = "\n".join(t.strip() for t in root.itertext() if t.strip())
                scan.add_segment(text, "metadata" if part == "meta.xml" else "text", name, part)
        _scan_remaining_package_content(scan, zf, name, depth)
