"""Bounded in-memory inspection of ZIP, TAR and GZIP containers.

No archive is extracted to a filesystem path. Per-container limits supplement the
scan-wide budgets in Scan, so nested containers cannot reset the total budget.
"""
from __future__ import annotations

import gzip
import io
import re
import stat
import tarfile
import zipfile

_DRIVE = re.compile(r"^[A-Za-z]:")


def _unsafe(member: str) -> bool:
    path = member.replace("\\", "/")
    return (
        "\x00" in path
        or path.startswith("/")
        or bool(_DRIVE.match(path))
        or any(part == ".." for part in path.split("/"))
    )


def _budget_exhausted(scan) -> bool:
    return (scan.files_scanned >= scan.limits.max_files
            or scan.bytes_scanned >= scan.limits.max_total_bytes)


def handle_zip(scan, data: bytes, name: str, depth: int) -> None:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError, OSError):
        scan.gap(name, "corrupt or unsupported archive")
        return
    local_budget = scan.limits.max_archive_bytes
    seen_names = set()
    with zf:
        all_members = zf.infolist()
        members = [item for item in all_members if not item.is_dir()]
        if len(members) > scan.limits.max_archive_members:
            scan.gap(name, f"archive has {len(members)} files; only the first "
                           f"{scan.limits.max_archive_members} were read")
            members = members[:scan.limits.max_archive_members]
        for info in members:
            child = f"{name}!/{info.filename}"
            normalized_name = info.filename.replace("\\", "/").casefold()
            if normalized_name in seen_names:
                scan.add_finding("duplicate_archive_entry", "medium", child, "archive directory",
                                 "duplicate or case-colliding member name; entry contents may be ambiguous",
                                 label="parser_anomaly")
            seen_names.add(normalized_name)
            if _unsafe(info.filename):
                scan.gap(child, "unsafe member path (absolute, NUL, drive-qualified or contains '..'); skipped")
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                scan.gap(child, "symbolic link inside archive; skipped")
                continue
            if mode not in (0, stat.S_IFREG):
                scan.gap(child, "non-regular archive member; skipped")
                continue
            if info.file_size > local_budget:
                scan.gap(name, "archive exceeds its uncompressed size budget; remaining files not read")
                break
            if info.file_size > scan.limits.max_file_bytes:
                scan.gap(child, "file too large; not read")
                continue
            if (info.file_size > 1_000_000 and info.file_size / max(info.compress_size, 1)
                    > scan.limits.max_compression_ratio):
                scan.gap(child, "suspicious compression ratio exceeds the configured limit; not read")
                continue
            if not scan.can_accept(child, info.file_size):
                if _budget_exhausted(scan) or scan.bytes_scanned + info.file_size > scan.limits.max_total_bytes:
                    break
                continue
            try:
                with zf.open(info, "r") as member:
                    payload = member.read(min(info.file_size, scan.limits.max_file_bytes) + 1)
                if len(payload) != info.file_size:
                    scan.gap(child, "member size disagrees with archive metadata; not scanned")
                    continue
            except (RuntimeError, NotImplementedError, OSError, zipfile.BadZipFile, EOFError) as exc:
                scan.gap(child, f"file could not be read ({type(exc).__name__})")
                continue
            local_budget -= len(payload)
            scan.scan_bytes(payload, child, depth + 1)


def handle_tar(scan, data: bytes, name: str, depth: int) -> None:
    try:
        tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
    except (tarfile.TarError, OSError, ValueError):
        scan.gap(name, "corrupt or unsupported tar archive")
        return
    local_budget = scan.limits.max_archive_bytes
    count = 0
    seen_names = set()
    with tf:
        for member in tf:
            if member.isdir():
                continue
            child = f"{name}!/{member.name}"
            if member.issym() or member.islnk():
                scan.gap(child, "link inside archive; skipped")
                continue
            if not member.isfile():
                scan.gap(child, "non-regular archive member; skipped")
                continue
            count += 1
            if count > scan.limits.max_archive_members:
                scan.gap(name, "archive has more files than the member budget; the rest were not read")
                break
            normalized_name = member.name.replace("\\", "/").casefold()
            if normalized_name in seen_names:
                scan.add_finding("duplicate_archive_entry", "medium", child, "archive directory",
                                 "duplicate or case-colliding member name; entry contents may be ambiguous",
                                 label="parser_anomaly")
            seen_names.add(normalized_name)
            if _unsafe(member.name):
                scan.gap(child, "unsafe member path; skipped")
                continue
            if member.size > local_budget:
                scan.gap(name, "archive exceeds its uncompressed size budget; remaining files not read")
                break
            if member.size > scan.limits.max_file_bytes:
                scan.gap(child, "file too large; not read")
                continue
            if not scan.can_accept(child, member.size):
                if _budget_exhausted(scan) or scan.bytes_scanned + member.size > scan.limits.max_total_bytes:
                    break
                continue
            handle = tf.extractfile(member)
            if handle is None:
                scan.gap(child, "member could not be opened; not scanned")
                continue
            with handle:
                payload = handle.read(member.size + 1)
            if len(payload) != member.size:
                scan.gap(child, "member size disagrees with archive metadata; not scanned")
                continue
            local_budget -= len(payload)
            scan.scan_bytes(payload, child, depth + 1)


def handle_gzip(scan, data: bytes, name: str, depth: int) -> None:
    remaining_global = scan.limits.max_total_bytes - scan.bytes_scanned
    limit = min(scan.limits.max_archive_bytes, remaining_global)
    if limit <= 0:
        scan.gap(name, "global expanded-byte budget exhausted; gzip payload not read")
        return
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            payload = gz.read(min(limit, scan.limits.max_file_bytes) + 1)
    except (OSError, EOFError, ValueError):
        scan.gap(name, "gzip stream could not be decompressed")
        return
    if len(payload) > min(limit, scan.limits.max_file_bytes):
        scan.gap(name, "decompressed size exceeds the file or global archive budget; not read")
        return
    inner = name[:-3] if name.lower().endswith(".gz") else name + ".decompressed"
    scan.scan_bytes(payload, inner, depth + 1)
