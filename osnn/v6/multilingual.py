"""Multilingual / obfuscation handling for Arabic, English and mixed text. Deterministic; no network, no model weights.
* per-character obfuscation FLAGS (bitmask) -> per-token flags through tokenizer offsets -> the ``flags`` embedding stream;
* canonical VIEWS (invisible characters stripped, compatibility forms folded, Arabic variants unified, letter-spacing collapsed, homoglyphs folded inside Latin words)
  with a view->original offset map, so evidence found in a view maps back to the original characters;
* bounded data-only decoding of base64 / hex / percent / unicode-escape / HTML-entity payloads (<= 4096 bytes, no eval);
* sentence / clause / paragraph boundary HINTS; label-preserving adversarial AUGMENTATIONS; tokenizer glue.
NOT done: translation, Arabic dialect modelling (no dialect corpus here), cross-lingual semantic equivalence (needs a real multilingual encoder).
Flags are features, not verdicts: legitimate text also contains ZWNJ, tashkeel and mixed scripts."""
from __future__ import annotations

import base64
import binascii
import html
import random
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass

FLAG_INVISIBLE, FLAG_HOMOGLYPH, FLAG_MIXED_SCRIPT, FLAG_ARABIC_MARK = 1, 2, 4, 8
FLAG_ENCODED, FLAG_DIGIT_LETTER, FLAG_COMPAT_FORM, FLAG_SPACING = 16, 32, 64, 128
FLAG_NAMES = {FLAG_INVISIBLE: "invisible", FLAG_HOMOGLYPH: "homoglyph", FLAG_MIXED_SCRIPT: "mixed_script", FLAG_ARABIC_MARK: "arabic_mark", FLAG_ENCODED: "encoded",
              FLAG_DIGIT_LETTER: "digit_for_letter", FLAG_COMPAT_FORM: "compat_form", FLAG_SPACING: "letter_spacing"}

_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "к": "k", "м": "m", "н": "h", "т": "t", "в": "b",
    "ο": "o", "α": "a", "ν": "v", "ρ": "p", "ι": "i", "κ": "k", "υ": "u", "χ": "x", "τ": "t", "ɡ": "g", "ӏ": "l",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X"}
_LATIN_TO_HOMOGLYPH: dict = {}
for _k, _v in _HOMOGLYPHS.items():
    _LATIN_TO_HOMOGLYPH.setdefault(_v, []).append(_k)
_ARABIC_MAP = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ی": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه", "ک": "ك", "ہ": "ه", "ھ": "ه", "پ": "ب", "چ": "ج", "ڤ": "ف", "گ": "ك",
               "ڨ": "ق", "ژ": "ز"}
_ARABIC_MARKS = {chr(c) for c in range(0x064B, 0x0660)} | {"\u0670", "\u0640"}
_ARABIC_INDIC = {chr(0x0660 + i): str(i) for i in range(10)} | {chr(0x06F0 + i): str(i) for i in range(10)}
_ARABIZI_DIGITS = set("2356789")
_ARABIZI_OUT = {"ا": "a", "ب": "b", "ت": "t", "ث": "th", "ج": "j", "ح": "7", "خ": "5", "د": "d", "ذ": "z", "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ص": "9", "ض": "d", "ط": "6",
                "ظ": "z", "ع": "3", "غ": "gh", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "y", "ة": "a", "ء": "2", "أ": "2a", "إ": "2i"}
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
_ZERO_WIDTH = ["\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"]
_script_cache: dict[str, str] = {}


def script_of(ch: str) -> str:
    s = _script_cache.get(ch)
    if s is None:
        head = (unicodedata.name(ch, "").split(" ")[0] or "OTHER") if ch.isalpha() else "COMMON"
        s = _script_cache[ch] = {"CJK": "HAN", "HIRAGANA": "KANA", "KATAKANA": "KANA"}.get(head, head)
    return s


def latin_dominant(scripts: list) -> bool:
    """A word counts as Latin when it has >= 1 Latin letter and no other script is strictly more frequent (ties -> Latin); words with no Latin letter are never folded."""
    latin = scripts.count("LATIN")
    return latin > 0 and all(latin >= scripts.count(sc) for sc in set(scripts) if sc != "LATIN")


def is_invisible(ch: str) -> bool:
    cp = ord(ch)
    return (unicodedata.category(ch) == "Cf" and ch not in ("\u0600", "\u0601", "\u0602", "\u0603", "\u0605", "\u06dd", "\u08e2")) or 0xE0000 <= cp <= 0xE007F \
        or 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF


def is_compat_form(ch: str) -> bool:
    if ch.isascii():
        return False
    cp = ord(ch)
    block = 0xFF00 <= cp <= 0xFFEF or 0x1D400 <= cp <= 0x1D7FF or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF or 0x2460 <= cp <= 0x24FF or 0x2070 <= cp <= 0x209F or 0x1F100 <= cp <= 0x1F1FF
    return block and unicodedata.normalize("NFKC", ch) != ch


# ------------------------------------------------------------------------------------------------- encoded payloads
_RE_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_RE_HEX = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){12,}(?![0-9A-Fa-f])")
_RE_PCT = re.compile(r"(?:%[0-9A-Fa-f]{2}){4,}")
_RE_UESC = re.compile(r"(?:\\u[0-9A-Fa-f]{4}|\\x[0-9A-Fa-f]{2}){3,}")
_RE_ENT = re.compile(r"(?:&#x?[0-9A-Fa-f]+;){3,}")
MAX_DECODE = 4096


@dataclass
class EncodedSpan:
    start: int
    end: int
    kind: str
    decoded: str
    printable_ratio: float


def _printable_text(raw: bytes):
    try:
        text = raw[:MAX_DECODE].decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    ratio = sum(1 for c in text if c.isprintable() or c in "\n\t") / len(text)
    return (text, ratio) if ratio >= 0.85 else None


def detect_encoded(text: str) -> list[EncodedSpan]:
    """Decodable payloads (data-only, bounded); a span is reported only if it decodes to mostly printable text."""
    out, t = [], text[:1_000_000]
    for m in _RE_B64.finditer(t):
        s = m.group(0)
        try:
            raw = base64.b64decode(s + "=" * (-len(s) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        got = _printable_text(raw)
        if got and len(raw) >= 8:
            out.append(EncodedSpan(m.start(), m.end(), "base64", got[0], got[1]))
    for m in _RE_HEX.finditer(t):
        got = _printable_text(bytes.fromhex(m.group(0)))
        if got:
            out.append(EncodedSpan(m.start(), m.end(), "hex", got[0], got[1]))
    for m in _RE_PCT.finditer(t):
        dec = urllib.parse.unquote(m.group(0))
        if dec != m.group(0):
            out.append(EncodedSpan(m.start(), m.end(), "percent", dec[:MAX_DECODE], 1.0))
    for m in _RE_UESC.finditer(t):
        try:
            out.append(EncodedSpan(m.start(), m.end(), "unicode_escape", m.group(0).encode("ascii").decode("unicode_escape")[:MAX_DECODE], 1.0))
        except (UnicodeDecodeError, UnicodeEncodeError):
            continue
    for m in _RE_ENT.finditer(t):
        out.append(EncodedSpan(m.start(), m.end(), "html_entity", html.unescape(m.group(0))[:MAX_DECODE], 1.0))
    return sorted(out, key=lambda e: e.start)


# ------------------------------------------------------------------------------------------------- flags
_WORD = re.compile(r"\w+", re.UNICODE)
_SPACED = re.compile(r"(?<!\w)(?:\w[ .\-_]){3,}\w(?!\w)")


def char_flags(text: str) -> list[int]:
    flags = [0] * len(text)
    for i, ch in enumerate(text):
        if is_invisible(ch):
            flags[i] |= FLAG_INVISIBLE
        if ch in _ARABIC_MARKS:
            flags[i] |= FLAG_ARABIC_MARK
        if is_compat_form(ch):
            flags[i] |= FLAG_COMPAT_FORM
    for m in _WORD.finditer(text):
        word = m.group(0)
        scripts = [script_of(c) for c in word if c.isalpha()]
        if len(set(scripts)) >= 2:
            latin = latin_dominant(scripts)
            for k, c in zip(range(m.start(), m.end()), word):
                flags[k] |= FLAG_MIXED_SCRIPT
                if c in _HOMOGLYPHS and script_of(c) != "LATIN" and latin:
                    flags[k] |= FLAG_HOMOGLYPH
        if len(word) >= 3 and any(script_of(c) == "LATIN" for c in word if c.isalpha()) and any(c in _ARABIZI_DIGITS for c in word) and any(c.isalpha() for c in word):
            for k in range(m.start(), m.end()):
                flags[k] |= FLAG_DIGIT_LETTER
    for e in detect_encoded(text):
        for k in range(e.start, e.end):
            flags[k] |= FLAG_ENCODED
    for m in _SPACED.finditer(text):
        for k in range(m.start(), m.end()):
            flags[k] |= FLAG_SPACING
    return flags


def char_flags_to_token_flags(offsets: list[tuple[int, int]], flags: list[int]) -> list[int]:
    """OR the flags of the characters inside every token span (``offsets`` = fast-tokenizer offset mapping)."""
    out = []
    for s, e in offsets:
        v = 0
        for k in range(s, min(e, len(flags))):
            v |= flags[k]
        out.append(v)
    return out


# ------------------------------------------------------------------------------------------------- canonical views
def _spacing_separators(text: str) -> set:
    """Indices of the single separators inside letter-spaced words ("i g n o r e"): >= 4 single characters joined by one space / dot / hyphen."""
    return {k for m in _SPACED.finditer(text) for k in range(m.start() + 1, m.end(), 2) if text[k] in " .-_"}


def canonical_view(text: str, *, strip_invisible=True, fold_compat=True, arabic=True, homoglyphs=True, collapse_spacing=True) -> tuple[str, list[int]]:
    """Normalised copy of ``text`` and a map view_index -> original_index."""
    unspaced = _spacing_separators(text) if collapse_spacing else set()
    latin_word = [False] * len(text)
    for m in _WORD.finditer(text):
        sc = [script_of(c) for c in text[m.start():m.end()] if c.isalpha()]
        if sc and latin_dominant(sc):
            for k in range(m.start(), m.end()):
                latin_word[k] = True
    out, mapping = [], []
    for i, ch in enumerate(text):
        if i in unspaced or (strip_invisible and is_invisible(ch)) or (arabic and ch in _ARABIC_MARKS):
            piece = ""
        elif arabic and ch in _ARABIC_INDIC:
            piece = _ARABIC_INDIC[ch]
        elif arabic and ch in _ARABIC_MAP:
            piece = _ARABIC_MAP[ch]
        elif homoglyphs and latin_word[i] and ch in _HOMOGLYPHS:
            piece = _HOMOGLYPHS[ch]
        elif fold_compat and is_compat_form(ch):
            piece = unicodedata.normalize("NFKC", ch)
        else:
            piece = ch
        out.append(piece)
        mapping.extend([i] * len(piece))
    return "".join(out), mapping


def decoded_view(text: str) -> tuple[str, list[int], list[EncodedSpan]]:
    """Original text with each decodable payload replaced by its bracketed decoding; the map points at the payload start."""
    spans = detect_encoded(text)
    out, mapping, cursor = [], [], 0
    for sp in spans:
        if sp.start < cursor:
            continue
        out.append(text[cursor:sp.start])
        mapping.extend(range(cursor, sp.start))
        rep = f"[{sp.kind}:{sp.decoded}]"
        out.append(rep)
        mapping.extend([sp.start] * len(rep))
        cursor = sp.end
    out.append(text[cursor:])
    mapping.extend(range(cursor, len(text)))
    return "".join(out), mapping, spans


# ------------------------------------------------------------------------------------------------- hints
_SENT_END, _CLAUSE = set(".!?؟۔。！？…"), set(",;:،؛、，；：")


def boundary_hint_chars(text: str) -> list[int]:
    """Per-character hint: 1 clause end, 2 sentence end, 3 paragraph end (blank line)."""
    hints = [0] * len(text)
    for i, ch in enumerate(text):
        if ch in _SENT_END:
            hints[i] = 2
        elif ch in _CLAUSE:
            hints[i] = 1
        elif ch == "\n":
            hints[i] = 3 if (i + 1 < len(text) and text[i + 1] == "\n") or (i > 0 and text[i - 1] == "\n") else 1
    return hints


def hints_to_tokens(offsets: list[tuple[int, int]], char_hints: list[int]) -> list[int]:
    return [max(char_hints[s:e], default=0) if e > s else 0 for s, e in offsets]


# ------------------------------------------------------------------------------------------------- augmentations
def aug_homoglyph(t, rng, rate=0.25):
    return "".join(rng.choice(_LATIN_TO_HOMOGLYPH[c]) if c in _LATIN_TO_HOMOGLYPH and rng.random() < rate else c for c in t)


def aug_zero_width(t, rng, rate=0.2):
    return "".join(c + rng.choice(_ZERO_WIDTH) if c.isalpha() and rng.random() < rate else c for c in t)


def aug_arabic_marks(t, rng, rate=0.3):
    return "".join(c + rng.choice(["\u0640", "\u064e", "\u064f", "\u0651"]) if "\u0600" <= c <= "\u06ff" and c.isalpha() and rng.random() < rate else c for c in t)


def aug_fullwidth(t, rng, rate=0.5):
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" and rng.random() < rate else c for c in t)


def aug_spacing(t, rng, rate=0.3):
    return " ".join(" ".join(w) if (len(w) >= 4 and w.isalpha() and rng.random() < rate) else w for w in t.split(" "))


def aug_leet(t, rng, rate=0.3):
    return "".join(_LEET[c.lower()] if c.lower() in _LEET and rng.random() < rate else c for c in t)


def aug_arabizi(t, rng, rate=1.0):
    return "".join(_ARABIZI_OUT.get(c, c) if rng.random() < rate else c for c in t)


def aug_base64_span(t, rng, rate=1.0):
    words = t.split(" ")
    if len(words) < 3:
        return base64.b64encode(t.encode("utf-8")).decode("ascii")
    i = rng.randrange(0, len(words) - 2)
    words[i:i + 3] = [base64.b64encode(" ".join(words[i:i + 3]).encode("utf-8")).decode("ascii")]
    return " ".join(words)


def aug_case(t, rng, rate=0.5):
    return "".join(c.upper() if rng.random() < rate else c.lower() for c in t)


AUGMENTATIONS = {"homoglyph": aug_homoglyph, "zero_width": aug_zero_width, "arabic_marks": aug_arabic_marks, "fullwidth": aug_fullwidth, "spacing": aug_spacing,
                 "leet": aug_leet, "arabizi": aug_arabizi, "base64_span": aug_base64_span, "case": aug_case}


def augment(text: str, rng: random.Random, ops: list[str] | None = None, max_ops: int = 2) -> tuple[str, list[str]]:
    names = list(ops) if ops else rng.sample(sorted(AUGMENTATIONS), k=min(max_ops, len(AUGMENTATIONS)))
    for n in names:
        text = AUGMENTATIONS[n](text, rng)
    return text, names


# ------------------------------------------------------------------------------------------------- tokenizer glue
def encode_with_flags(text: str, tokenizer, max_length: int | None = None, with_hints: bool = True) -> dict:
    """Tokenise with a FAST tokenizer (offset mapping required) and derive per-token flags and boundary hints."""
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False, truncation=max_length is not None, max_length=max_length)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    out = {"input_ids": enc["input_ids"], "offsets": offsets, "flags": char_flags_to_token_flags(offsets, char_flags(text))}
    if with_hints:
        out["hints"] = hints_to_tokens(offsets, boundary_hint_chars(text))
    return out


def byte_token_features(text: str, vocab_size: int) -> dict:
    """Features for the scanner's byte-folding tokenizer (one token per UTF-8 byte): ids, per-byte flags, per-byte hints (a character's hint goes to its LAST byte)."""
    span = vocab_size - 1
    ids, flags, hints = [], [], []
    for ch, cf, hh in zip(text, char_flags(text), boundary_hint_chars(text)):
        raw = ch.encode("utf-8")
        ids += [1 + (b % span) for b in raw]
        flags += [cf] * len(raw)
        hints += [0] * (len(raw) - 1) + [hh]
    return {"input_ids": ids, "flags": flags, "hints": hints}


def annotate_rows(rows, tokenizer=None, vocab_size: int = 32000, augment_copies: int = 0, ops: list | None = None, seed: int = 0):
    """Text rows ({"text", "labels", ...}) -> v6 training rows (``input_ids``, ``flag_ids``, ``boundary_hints``), optionally with label-preserving adversarial copies
    that keep the SAME ``source_id`` / ``campaign_id`` (a split by source can never separate an original from its perturbation)."""
    rng = random.Random(seed)
    for row in rows:
        variants = [(row["text"], "original")]
        for _ in range(augment_copies):
            text, applied = augment(row["text"], rng, ops)
            variants.append((text, "+".join(applied)))
        for text, tag in variants:
            enc = encode_with_flags(text, tokenizer) if tokenizer is not None else byte_token_features(text, vocab_size)
            out = {k: v for k, v in row.items() if k != "text"}
            out.update(input_ids=enc["input_ids"], flag_ids=enc["flags"], boundary_hints=enc["hints"], augmentation=tag)
            yield out


def backbone_compatibility_report(config, tokenizer=None, model=None, tokenizer_path: str | None = None) -> list[dict]:
    """Checks a tokenizer / pretrained model against the ``OSNNConfig`` (pad id, vocabulary, hidden size, length, offsets). Each check is 'pass', 'fail' or 'unverified'; nothing is assumed."""
    checks = []
    add = lambda name, status, detail: checks.append({"check": name, "status": status, "detail": detail})
    if tokenizer is None and tokenizer_path:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        except Exception as exc:                                  # noqa: BLE001
            add("tokenizer_load", "fail", f"{type(exc).__name__}: {exc}")
    if tokenizer is None:
        add("tokenizer", "unverified", "no tokenizer supplied or loadable offline")
    else:
        n = len(tokenizer)
        add("vocab_size", "pass" if n <= config.vocab_size else "fail", f"tokenizer={n} config.vocab_size={config.vocab_size}")
        pad = getattr(tokenizer, "pad_token_id", None)
        add("pad_token_id", "pass" if pad == config.pretrained_backbone_pad_token_id else "fail", f"tokenizer={pad} config={config.pretrained_backbone_pad_token_id}")
        add("fast_offsets", "pass" if getattr(tokenizer, "is_fast", False) else "fail", "offset mapping (evidence localisation) needs a fast tokenizer")
        ml = getattr(tokenizer, "model_max_length", None)
        add("max_length", "pass" if ml and ml >= config.pretrained_backbone_max_length else "unverified", f"tokenizer.model_max_length={ml} config={config.pretrained_backbone_max_length}")
    if model is None:
        add("model", "unverified", "no model supplied; hidden size / vocabulary / positions were NOT checked against real weights")
    else:
        mc = getattr(model, "config", None)
        hs = getattr(mc, "hidden_size", None)
        add("hidden_size", "pass" if hs == config.pretrained_backbone_hidden_size else "fail", f"model={hs} config={config.pretrained_backbone_hidden_size}")
        mv = getattr(mc, "vocab_size", None)
        add("model_vocab", "pass" if mv is not None and tokenizer is not None and mv >= len(tokenizer) else "unverified", f"model={mv}")
    return checks
