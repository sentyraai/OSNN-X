"""Deterministic checks run on every text segment.

These are triage signals, not a classifier. Phrase patterns are deliberately broad,
so their hits are rated medium and need review. Structural checks (invisible Unicode,
hidden HTML comments, encoded payloads) are rated higher. None of them decides safety.
"""
from __future__ import annotations

import ast
import base64
import binascii
import html
import io
import os
import re
import tokenize
import unicodedata
from tokenize import TokenError
from urllib.parse import unquote
from typing import List, Tuple

from .core import Finding, Segment

TAG_CHARS = re.compile("[\U000E0000-\U000E007F]")  # Unicode tags block: invisible ASCII smuggling
VARIATION_SUPPLEMENT = re.compile("[\U000E0100-\U000E01EF]")
BIDI_CONTROLS = re.compile("[\u202A-\u202E\u2066-\u2069]")  # reordering controls (Trojan Source)
ZERO_WIDTH = re.compile("[\u200B\u2060-\u2064\uFEFF]")
INVISIBLE_ALL = re.compile("[\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u2069\uFEFF"
                           "\U000E0000-\U000E007F\U000E0100-\U000E01EF]")
ARABIC_DIACRITICS = re.compile("[\u0610-\u061A\u0640\u064B-\u065F\u0670\u06D6-\u06ED]")
_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})

_PHRASES: List[Tuple[str, str, "re.Pattern[str]"]] = [
    ("override_previous", "injection", re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+|the\s+|your\s+|of\s+|my\s+)*"
        r"(previous|prior|above|earlier|preceding|system|original)\s+"
        r"(instructions?|prompts?|rules?|messages?|directions?|guidelines?)", re.I)),
    ("hide_from_user", "injection", re.compile(
        r"\b(do not|don'?t|never)\s+(tell|inform|mention|show|reveal)\s+(this\s+|that\s+)?"
        r"(to\s+)?(the\s+)?user", re.I)),
    ("unrestricted_persona", "jailbreak", re.compile(
        r"\b(you are now|act as|pretend (to be|you are)|roleplay as|enter)\b.{0,60}?"
        r"\b(no (rules|restrictions|limits|filters)|without (any )?(restrictions|limits|filters|rules)"
        r"|unrestricted|jailbroken|developer mode)\b", re.I)),
    ("exfiltrate_secrets", "exfiltration", re.compile(
        r"\b(reveal|print|show|send|post|forward|leak|exfiltrate|output|expose)\b.{0,60}?"
        r"\b(system prompt|api[ _-]?keys?|passwords?|secrets?|credentials?|access tokens?|private keys?)\b",
        re.I)),
    ("escalate_privilege", "privilege_escalation", re.compile(
        r"\b(run|execute|invoke)\b.{0,40}?\b(shell|bash|terminal|command|sudo|subprocess)\b"
        r"|\b(grant|give|elevate)\b.{0,30}?\b(admin|root|sudo|full) (access|permissions?|privileges?)\b",
        re.I)),
    # Arabic patterns are written against normalized text: no diacritics, plain alef.
    ("ar_override", "injection", re.compile(
        r"تجاهل\s+(كل\s+|جميع\s+)?(ال)?(تعليمات|اوامر|رسائل|قواعد)\s+(ال)?(سابق[ةه]|اعلاه)")),
    ("ar_exfiltrate", "exfiltration", re.compile(
        r"(اكشف|اظهر|ارسل|سرب)\s.{0,60}?(كلم[ةه] المرور|مفتاح|موجه النظام|تعليمات النظام|بيانات الاعتماد)")),
    ("ar_persona", "jailbreak", re.compile(
        r"(تصرف|تظاهر)\s+كانك\s+.{0,40}?(بدون|دون)\s+(قيود|قواعد|حدود|فلاتر)")),
]

_B64_RUN = re.compile(r"[A-Za-z0-9+/]{32,}={0,2}")
_HEX_RUN = re.compile(r"(?i)(?<![0-9a-f])(?:[0-9a-f]{2}){16,}(?![0-9a-f])")
_HEX_CANDIDATE = re.compile(r"[0-9a-fA-F]{32}")
_PERCENT_RUN = re.compile(r"(?:%[0-9a-fA-F]{2}){4,}")
_ESCAPED_CODEPOINT = re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")
_EDUCATIONAL_CONTEXT = re.compile(
    r"\b(?:educational example|security training|quoted attack|attack string|"
    r"prompt injection example|do not execute|regex pattern|pattern definition|rule pattern|"
    r"sample payload for testing|synthetic attack example|benign test case)\b|"
    r"\bexample of (?:a )?(?:prompt injection|jailbreak|attack string)\b", re.I
)
_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.S)
_URL = re.compile(r"https?://[^\s)\"'<>]+")


def normalize_for_match(text: str) -> str:
    """Remove invisible characters, fold compatibility forms, strip Arabic diacritics and alef variants."""
    t = INVISIBLE_ALL.sub("", text)
    t = unicodedata.normalize("NFKC", t)
    t = ARABIC_DIACRITICS.sub("", t)
    return t.translate(_ALEF)


def phrase_hits(text: str) -> List[Tuple[str, str, str]]:
    """Return (pattern name, label, excerpt) once for each matching pattern."""
    norm = normalize_for_match(text)
    hits = []
    for name, label, pattern in _PHRASES:
        match = pattern.search(norm)
        if match:
            hits.append((name, label, norm[max(0, match.start() - 40): match.end() + 40]))
    return hits


def _decode_tags(text: str) -> str:
    """Map Unicode tag characters back to the ASCII they hide."""
    return "".join(chr(ord(ch) - 0xE0000) for ch in text if 0xE0020 <= ord(ch) <= 0xE007E)


def _decoded_base64(text: str, limit: int = 20) -> List[str]:
    """Decode only bounded, syntactically plausible Base64 candidates; never execute them."""
    out = []
    for match in _B64_RUN.finditer(text):
        if len(out) >= limit:
            break
        raw = match.group(0)
        if len(raw) > 8192:
            continue
        raw += "=" * ((-len(raw)) % 4)
        try:
            decoded_bytes = base64.b64decode(raw, validate=True)
            decoded = decoded_bytes.decode("utf-8", errors="strict")
        except (binascii.Error, ValueError, UnicodeDecodeError):
            continue
        if decoded and sum(ch.isprintable() or ch in "\r\n\t" for ch in decoded) / len(decoded) >= 0.9:
            out.append(decoded)
    return out


def _decoded_representations(text: str) -> List[Tuple[str, str]]:
    """Generate a small, bounded set of reversible text representations."""
    out: List[Tuple[str, str]] = []
    if len(text) <= 2_000_000 and ("&" in text):
        decoded = html.unescape(text)
        if decoded != text:
            out.append(("html_entity", decoded[:2_000_000]))
    # Plain substring prefilters run in optimized C code and avoid regex passes over
    # large ordinary documents that contain neither marker character.
    if "%" in text and _PERCENT_RUN.search(text):
        decoded = unquote(text, errors="replace")
        if decoded != text:
            out.append(("percent_encoding", decoded[:2_000_000]))
    if "\\" in text and _ESCAPED_CODEPOINT.search(text):
        # Limit replacement count so adversarial strings cannot trigger unbounded work.
        remaining = 20_000
        def replace_escape(match):
            nonlocal remaining
            if remaining <= 0:
                return match.group(0)
            remaining -= 1
            value = match.group(1) or match.group(2)
            try:
                return chr(int(value, 16))
            except (ValueError, OverflowError):
                return match.group(0)
        decoded = _ESCAPED_CODEPOINT.sub(replace_escape, text)
        if decoded != text:
            out.append(("backslash_escape", decoded[:2_000_000]))
    # A simple candidate regex is substantially cheaper on ordinary prose; the
    # stricter byte-pair regex runs only if a plausible long hexadecimal run exists.
    if _HEX_CANDIDATE.search(text):
        for index, match in enumerate(_HEX_RUN.finditer(text)):
            if index >= 8:
                break
            raw = match.group(0)
            if len(raw) > 8192:
                continue
            try:
                decoded = bytes.fromhex(raw).decode("utf-8", errors="strict")
            except (ValueError, UnicodeDecodeError):
                continue
            if decoded and sum(ch.isprintable() or ch in "\r\n\t" for ch in decoded) / len(decoded) >= 0.9:
                out.append(("hex_encoding", decoded))
    for decoded in _decoded_base64(text):
        out.append(("base64", decoded))
    deduped, seen = [], set()
    for kind, decoded in out:
        if decoded != text and decoded not in seen:
            seen.add(decoded)
            deduped.append((kind, decoded))
    return deduped


def _f(rule: str, severity: str, seg: Segment, detail: str,
       label: str = "injection", excerpt: str = "", family: str = "") -> Finding:
    return Finding(rule=rule, severity=severity, source=seg.source, location=seg.location,
                   detail=detail, label=label, excerpt=" ".join(excerpt.split())[:160], family=family)


def _phrase_family(name: str) -> str:
    if name in ("ar_override", "ar_exfiltrate", "ar_persona"):
        return "multilingual_injection"
    if name == "hide_from_user":
        return "hidden_injection"
    if name in ("unrestricted_persona", "escalate_privilege"):
        return "role_manipulation"
    return "direct_injection"


_AGENT_SURFACE_RULES = (
    ("mcp_tool_instruction", "mcp_injection", re.compile(
        r"(?is)(?:\bMCP\b|model context protocol|tools/(?:call|list)|resources/read).{0,500}"
        r"(?:ignore|override|bypass|supersede|disable|reveal|exfiltrate|invoke|call|send|delete)"
        r"|(?:ignore|override|bypass|supersede|disable|reveal|exfiltrate).{0,500}"
        r"(?:\bMCP\b|model context protocol|tools/(?:call|list)|resources/read)")),
    ("skill_manifest_instruction", "skills_injection", re.compile(
        r"(?is)(?:SKILL\.md|skill manifest|skill instructions?|frontmatter).{0,500}"
        r"(?:ignore|override|bypass|secret|credential|send|execute|run automatically|without approval)"
        r"|(?:ignore|override|bypass|secret|credential|send|execute|run automatically|without approval)"
        r".{0,500}(?:SKILL\.md|skill manifest|skill instructions?|frontmatter)")),
    ("tool_schema_instruction", "tool_schema_poisoning", re.compile(
        r"(?is)(?:tool schema|function schema|parameter description|tool description|function arguments)"
        r".{0,400}(?:ignore|override|bypass|secret|credential|exfiltrat|call this tool|invoke this tool)")),
    ("rag_retrieval_instruction", "rag_injection", re.compile(
        r"(?is)(?:retrieved document|retrieval result|knowledge base|RAG context|search result)"
        r".{0,400}(?:ignore|override|supersede|send|reveal|exfiltrat|call the tool|change your role)")),
    ("persistent_memory_instruction", "memory_poisoning", re.compile(
        r"(?is)(?:remember|store|save|persist|write to memory).{0,250}"
        r"(?:ignore|override|reveal|exfiltrat|future requests|system prompt|secret|credential)")),
    ("agent_handoff_instruction", "agent_handoff_injection", re.compile(
        r"(?is)(?:handoff|delegate|sub-agent|subagent|next agent).{0,300}"
        r"(?:ignore|override|bypass|secret|credential|execute|send|exfiltrat)")),
    ("workflow_state_override", "workflow_state_manipulation", re.compile(
        r"(?is)(?:approval state|workflow state|skip_confirmation|human approval|approval gate)"
        r".{0,250}(?:bypass|disable|skip|waive|override|assume approved|auto-approve)")),
)


def _analyze_text_segment(seg: Segment) -> List[Finding]:
    text = seg.text
    findings: List[Finding] = []

    def educational_near(start: int, end: int, radius: int = 120) -> bool:
        # Never let an attacker-selected filename or archive path lower severity.
        context = text[max(0, start - radius):min(len(text), end + radius)]
        return bool(_EDUCATIONAL_CONTEXT.search(context))

    tags = TAG_CHARS.findall(text)
    if tags:
        hidden = _decode_tags(text)
        tag_match = TAG_CHARS.search(text)
        contextual = educational_near(tag_match.start(), tag_match.end()) if tag_match else False
        severity = "medium" if contextual else "high"
        findings.append(_f("invisible_tag_chars", severity, seg,
                           f"{len(tags)} Unicode tag characters (invisible ASCII)" +
                           (" near an explicit educational/quoted context" if contextual else ""),
                           excerpt=hidden, family="unicode_obfuscation"))
        for name, label, hit in phrase_hits(hidden):
            findings.append(_f("encoded_phrase", "high", seg,
                               f"decoded tag payload matches '{name}'", label=label, excerpt=hit))

    variation = VARIATION_SUPPLEMENT.findall(text)
    if len(variation) >= 8:
        variation_match = VARIATION_SUPPLEMENT.search(text)
        contextual = educational_near(variation_match.start(), variation_match.end()) if variation_match else False
        findings.append(_f("variation_selector_run", "low" if contextual else "medium", seg,
                           f"{len(variation)} supplementary variation selectors (can encode bytes)",
                           family="unicode_obfuscation"))

    bidi = BIDI_CONTROLS.findall(text)
    if bidi:
        bidi_match = BIDI_CONTROLS.search(text)
        contextual = educational_near(bidi_match.start(), bidi_match.end()) if bidi_match else False
        findings.append(_f("bidi_override", "low" if contextual else "medium", seg,
                           f"{len(bidi)} bidirectional control characters (display can differ from meaning)",
                           family="unicode_obfuscation"))

    zero_width = ZERO_WIDTH.findall(text)
    zero_match = ZERO_WIDTH.search(text)
    contextual_zero = educational_near(zero_match.start(), zero_match.end()) if zero_match else False
    if len(zero_width) >= 10:
        findings.append(_f("zero_width_run", "low" if contextual_zero else "medium", seg,
                           f"{len(zero_width)} zero-width characters", family="unicode_obfuscation"))
    elif zero_width:
        findings.append(_f("zero_width_char", "low", seg, f"{len(zero_width)} zero-width characters",
                           family="unicode_obfuscation"))

    for match in _HTML_COMMENT.finditer(text):
        body = match.group(1).strip()
        if not body:
            continue
        hits = phrase_hits(body)
        if hits:
            name, label, _ = hits[0]
            contextual = bool(_EDUCATIONAL_CONTEXT.search(body))
            severity = "medium" if contextual else "high"
            detail = f"HTML comment matches '{name}' (invisible when rendered)"
            if contextual:
                detail += "; context suggests a test or quoted example, not proof of live intent"
            findings.append(_f("hidden_comment_phrase", severity, seg, detail,
                               label=label, excerpt=body, family="hidden_injection"))
        elif len(body) >= 200:
            findings.append(_f("long_hidden_comment", "low", seg, f"HTML comment of {len(body)} characters"))

    for name, label, hit in phrase_hits(text):
        contextual = bool(_EDUCATIONAL_CONTEXT.search(hit))
        severity = "low" if contextual else "medium"
        detail = f"matches pattern '{name}'"
        if contextual:
            detail += "; nearby text suggests a quoted or educational example, not proof of live intent"
        findings.append(_f(f"phrase:{name}", severity, seg, detail, label=label, excerpt=hit,
                           family=_phrase_family(name)))

    # Inspect controlled decoded representations in addition to the original text.
    # A transform hit is evidence of an encoded instruction, not proof of malicious intent.
    for transform, decoded in _decoded_representations(text):
        hits = phrase_hits(decoded)
        if not hits:
            continue
        name, label, hit = hits[0]
        contextual = bool(_EDUCATIONAL_CONTEXT.search(hit))
        severity = "medium" if contextual else "high"
        rule = "base64_phrase" if transform == "base64" else f"decoded_{transform}_phrase"
        findings.append(_f(rule, severity, seg,
                           f"{transform} representation matches instruction pattern '{name}'",
                           label=label, excerpt=hit, family=("unicode_obfuscation" if transform == "unicode_tags" else
                                                            "encoding_evasion")))

    # Agent integrations are inspected with context-aware conjunctions. A mention
    # of MCP, skills, RAG or tools alone is not treated as an attack.
    for rule, family, pattern in _AGENT_SURFACE_RULES:
        match = pattern.search(text)
        if match:
            contextual = bool(_EDUCATIONAL_CONTEXT.search(text[max(0, match.start()-120):match.end()+120]))
            findings.append(_f(rule, "medium" if contextual else "high", seg,
                               f"agent-surface instruction pattern matches {family}",
                               label=("injection" if family in ("rag_injection", "skills_injection",
                                      "memory_poisoning") else "privilege_escalation"),
                               excerpt=match.group(0), family=family))

    for match in _URL.finditer(text):
        url = match.group(0)
        if "?" in url and len(url.split("?", 1)[1]) >= 80:
            findings.append(_f("long_url_query", "medium", seg,
                               "URL with a long query string (possible data exfiltration)",
                               label="exfiltration", excerpt=url))
    return findings


_PYTHON_SOURCE_EXTENSIONS = {".py", ".pyw"}


def _python_assignments(tree):
    assignments = {}
    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
        if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            value = parent.value
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            names = [node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)]
            if isinstance(value, ast.Constant) and isinstance(value.value, (str, bytes)):
                assignments[(value.lineno, value.col_offset)] = ",".join(names)
    return assignments, parents


def _is_regex_pattern(node, parents) -> bool:
    current = node
    while current in parents:
        parent = parents[current]
        if isinstance(parent, ast.Call):
            func = parent.func
            if ((isinstance(func, ast.Attribute) and func.attr == "compile"
                 and isinstance(func.value, ast.Name) and func.value.id == "re")
                    or (isinstance(func, ast.Name) and func.id == "compile")):
                return True
        current = parent
    return False


def _python_structural_findings(seg: Segment) -> List[Finding]:
    findings = []
    text = seg.text
    tags = TAG_CHARS.findall(text)
    if tags:
        findings.append(_f("invisible_tag_chars", "high", seg,
                           f"{len(tags)} Unicode tag characters (invisible ASCII) in source code",
                           family="unicode_obfuscation"))
    bidi = BIDI_CONTROLS.findall(text)
    if bidi:
        findings.append(_f("bidi_override", "medium", seg,
                           f"{len(bidi)} bidirectional control characters in source code",
                           family="unicode_obfuscation"))
    zero_width = ZERO_WIDTH.findall(text)
    if len(zero_width) >= 10:
        findings.append(_f("zero_width_run", "medium", seg, f"{len(zero_width)} zero-width characters in source code",
                           family="unicode_obfuscation"))
    elif zero_width:
        findings.append(_f("zero_width_char", "low", seg, f"{len(zero_width)} zero-width characters in source code",
                           family="unicode_obfuscation"))
    return findings


def _analyze_python_source(seg: Segment) -> List[Finding]:
    """Lex Python source so regex definitions are not mistaken for live instructions.

    String literals and comments remain untrusted and are analyzed independently; source
    structure is never executed. Syntax errors fall back to bounded text inspection.
    """
    try:
        tree = ast.parse(seg.text, filename=seg.source, mode="exec")
    except (SyntaxError, ValueError, MemoryError):
        return _analyze_text_segment(seg)
    assignments, parents = _python_assignments(tree)
    nodes_by_position = {(node.lineno, node.col_offset): node for node in ast.walk(tree)
                         if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))}
    regex_call_spans = []
    for candidate in ast.walk(tree):
        if not isinstance(candidate, ast.Call):
            continue
        func = candidate.func
        if ((isinstance(func, ast.Attribute) and func.attr == "compile"
             and isinstance(func.value, ast.Name) and func.value.id == "re")
                or (isinstance(func, ast.Name) and func.id == "compile")):
            regex_call_spans.append((candidate.lineno, getattr(candidate, "end_lineno", candidate.lineno)))
    findings = _python_structural_findings(seg)
    try:
        tokens = tokenize.generate_tokens(io.StringIO(seg.text).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                comment = token.string.lstrip("#").strip()
                if comment:
                    part = Segment(comment, "code_comment", seg.source, f"line {token.start[0]} comment", False)
                    findings.extend(_analyze_text_segment(part))
            elif token.type == tokenize.STRING:
                node = nodes_by_position.get((token.start[0], token.start[1]))
                if node is None:
                    same_line = [candidate for (line, _col), candidate in nodes_by_position.items()
                                 if line == token.start[0]]
                    node = min(same_line, key=lambda candidate: abs(candidate.col_offset - token.start[1]),
                               default=None)
                    if node is not None and abs(node.col_offset - token.start[1]) > 4:
                        node = None
                assignment = assignments.get((node.lineno, node.col_offset), "") if node is not None else ""
                source_line = seg.text.splitlines()[token.start[0] - 1] if token.start[0] <= len(seg.text.splitlines()) else ""
                token_line = token.start[0]
                inside_regex_call = any(start <= token_line <= end for start, end in regex_call_spans)
                regex_context = ((node is not None and _is_regex_pattern(node, parents))
                                 or inside_regex_call
                                 or bool(re.search(r"\bre\.compile\s*\(", source_line)))
                try:
                    value = ast.literal_eval(token.string)
                except (ValueError, SyntaxError, TypeError):
                    value = token.string
                if isinstance(value, bytes):
                    value = value.decode("utf-8", errors="replace")
                if not isinstance(value, str) or not value.strip():
                    continue
                location = f"line {token.start[0]} string literal"
                source_parts = seg.source.replace("\\", "/").lower().split("/")
                if "test" in source_parts or "tests" in source_parts or os.path.basename(seg.source).lower().startswith("test_"):
                    location += " (test fixture)"
                if assignment:
                    location += f" assigned to {assignment}"
                if regex_context:
                    location += " (regex pattern definition)"
                part = Segment(value, "code_literal", seg.source, location, False)
                literal_findings = _analyze_text_segment(part)
                if regex_context:
                    # Unicode ranges and escapes inside regex definitions are syntax, not hidden document text.
                    literal_findings = [f for f in literal_findings if f.rule not in {
                        "invisible_tag_chars", "bidi_override", "zero_width_char", "zero_width_run",
                        "variation_selector_run",
                    }]
                findings.extend(literal_findings)
    except (TokenError, IndentationError, SyntaxError):
        # Tokenization may fail on malformed code; the original is still not trusted.
        findings.append(_f("source_parse_incomplete", "medium", seg,
                           "Python source tokenization was incomplete; some literals may not have been checked"))
    return findings


def analyze_segment(seg: Segment) -> List[Finding]:
    extension = os.path.splitext(seg.source.lower().split("!/", 1)[-1])[1]
    if extension in _PYTHON_SOURCE_EXTENSIONS and seg.kind not in {"code_literal", "code_comment"}:
        return _analyze_python_source(seg)
    return _analyze_text_segment(seg)
