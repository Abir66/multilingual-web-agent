"""Per-unit gates on a model answer (the rules the released data was made with). No model calls.

A rejected unit goes to one retry pass; if it fails again it stays English.
Repairs, not rejections: native digits -> 0-9, NFC, "name kept" -> the English source.
"""
import collections
import functools
import html
import re
import unicodedata

from .prompts import LANG_NAMES

# Script a translation must use (bn hi ru zh only).
SCRIPTS = {
    "bn": (0x0980, 0x09FF, "Bengali"),
    "hi": (0x0900, 0x097F, "Devanagari"),
    "ru": (0x0400, 0x04FF, "Cyrillic"),
    "zh-Hans": (0x3400, 0x9FFF, "Han"),
}

FENCE = re.compile(r"^```[a-zA-Z]*\n?|\n?```$")
_PREFIXES = ("Translation:", "translation:", "Output:", "Result:")


def clean(raw):
    """Strip code fences, 'Translation:' style prefixes and wrapping quotes."""
    text = (raw or "").strip()
    text = FENCE.sub("", text).strip()
    for prefix in _PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    for name in LANG_NAMES.values():
        label = name.split(" (")[0] + ":"
        if text.startswith(label):
            text = text[len(label):].strip()
    for opener, closer in (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")):
        if len(text) > 1 and text.startswith(opener) and text.endswith(closer):
            text = text[1:-1].strip()
            break
    return text


_ORDINAL_RE = re.compile(r"\d+(?:ST|ND|RD|TH)", re.I)
_MEASURE_LIKE = re.compile(r"\d[\d.,]*[A-Za-z]{1,3}")
_EXACT_LITERALS = re.compile(
    r'https?://\S+|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}'
    r'|\b(?=[A-Z0-9\-]{4,}\b)(?=[A-Z0-9\-]*\d)(?=[A-Z0-9\-]*[A-Z])[A-Z0-9\-]+\b'
)
_MONEY_NUMBER = re.compile(r'[$€£¥₹]\s?(\d+(?:[.,  ]\d+)*)')
_NUMBER = re.compile(r'\d+(?:[.,  ]\d+)*')
_THOUSANDS_SPACE = re.compile(r'(?<=\d)[\s  ](?=\d{3}(?!\d))')

# Devanagari, Bengali, Arabic-Indic, Persian and full-width digits -> ASCII.
_TO_ASCII = {}
for _base in (0x0966, 0x09E6, 0x0660, 0x06F0, 0xFF10):
    for _d in range(10):
        _TO_ASCII[chr(_base + _d)] = chr(48 + _d)


def to_ascii_digits(text: str) -> str:
    if not any(ch in _TO_ASCII for ch in text):
        return text
    return "".join(_TO_ASCII.get(ch, ch) for ch in text)


def _digits_only(token: str) -> str:
    return "".join(_TO_ASCII.get(c, c) for c in token if c.isdigit() or c in _TO_ASCII)


def numbers_in(text: str):
    collapsed = _THOUSANDS_SPACE.sub("", text)
    return [d for d in (_digits_only(m.group(0)) for m in _NUMBER.finditer(collapsed)) if d]


def _skeleton(text: str) -> str:
    stripped = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in stripped if not unicodedata.combining(c))
    return "".join(c for c in stripped.casefold() if c.isalnum())


CURRENCY = "$€£¥₹₽¢₩"
CURRENCY_HARD_MAX_CHARS = 40


def currency_changed(source: str, target: str):
    """True when a short string (up to 40 chars) does not keep the same currency symbols."""
    count = lambda t: collections.Counter(ch for ch in t if ch in CURRENCY)  # noqa: E731
    return len(source.strip()) <= CURRENCY_HARD_MAX_CHARS and count(source) != count(target)


_IDENT = re.compile(
    r"(?<![0-9A-Za-z_.])("
    r"[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+"
    r"|[a-z][a-z0-9]*[0-9][a-z0-9]*"
    r"|[A-Za-z][a-z]*[A-Z][A-Za-z]*[0-9]+"
    r"|[A-Z]{4,}[0-9]+"
    r")"
    r"(?![0-9A-Za-z_])(?!\.\d)"
)
_NOT_IDENT = {"covid19", "mp3", "mp4", "pdf2", "html5", "css3", "3d", "2d", "4k", "8k",
              "f150", "f250", "f350", "x5", "q7", "a4", "m3", "s500", "cx5", "rav4"}


def identifiers_in(text: str):
    """Handles, snake_case names and promo codes that must survive verbatim."""
    out = []
    for match in _IDENT.finditer(text):
        token = match.group(1)
        if token.casefold() in _NOT_IDENT:
            continue
        if len(token) < 6 and "_" not in token:
            continue
        out.append(token)
    return out


def check(text, source, pieces, lang, tagged):
    """(ok, reason). Accepted with reason "name_normalised_keep_source": the caller keeps the English."""
    if not text or not text.strip():
        return False, "empty"
    if len(text) > 6 * len(source) + 120:
        return False, "output far longer than source (runaway generation)"
    if tagged:
        ids = re.findall(r'<g id="(\d+)">', text)
        if ids != [str(i) for i in range(pieces)]:
            return False, f"marker ids {ids} != 0..{pieces - 1}"
        if text.count("</g>") != pieces:
            return False, "unbalanced </g>"
    elif re.search(r'<g id=', text):
        return False, "segment markers in an untagged request"
    missing = []
    for lit in set(_EXACT_LITERALS.findall(source)):
        if lit in text:
            continue
        if _MEASURE_LIKE.fullmatch(lit) or _ORDINAL_RE.fullmatch(lit):
            digits = "".join(ch for ch in lit if ch.isdigit())
            if digits and digits in text:
                continue          # 256GB -> 256 জিবি: the data survived
        missing.append(lit)
    if missing:
        return False, f"protected literal dropped: {missing[:3]}"
    dropped = [t for t in set(identifiers_in(source)) if t not in text]
    if dropped:
        return False, f"identifier dropped: {sorted(dropped)[:3]}"
    if currency_changed(source, text):
        return False, "currency symbol changed"
    out_numbers = numbers_in(text)
    money = [_digits_only(m.group(1)) for m in _MONEY_NUMBER.finditer(
        _THOUSANDS_SPACE.sub("", source))]
    money_lost = [n for n in money if n and n not in out_numbers]
    if money_lost:
        return False, f"price changed or dropped: {money_lost[:3]}"
    if text.strip() == source.strip():
        return True, ""                  # unchanged (a name, a code): accepted
    if _skeleton(text) == _skeleton(source) and _skeleton(source):
        return True, "name_normalised_keep_source"
    span = SCRIPTS.get(lang)
    if span and sum(c.isascii() and c.isalpha() for c in source) >= 2:
        lo, hi, name = span
        has_target = any(lo <= ord(c) <= hi for c in text)
        ordinary = [w for w in re.findall(r"[A-Za-z]{2,}", text) if not w[0].isupper()]
        if not has_target and ordinary:  # English words but no target script
            return False, f"no {name} characters in output"
    return True, ""


_WORD = re.compile(r"[A-Za-z]{3,}")
_MIN_RATIO = {"zh-Hans": 0.10, "ja": 0.10}
_DEFAULT_MIN_RATIO = 0.34
_RATIO_MIN_SOURCE_CHARS = 28


def _content_words(text):
    return [w.casefold() for w in _WORD.findall(text)]


def _visible(text):
    return len(html.unescape(text).strip())


def conservation(source_fragments, out_fragments, locale):
    """(ok, reason): same fragment count, no blank fragment, no fragment losing content
    (a fragment may shrink when the unit as a whole keeps its length)."""
    if len(source_fragments) != len(out_fragments):
        return False, f"fragment count {len(out_fragments)} != {len(source_fragments)}"
    ratio = _MIN_RATIO.get(locale, _DEFAULT_MIN_RATIO)
    source_total = sum(_visible(f) for f in source_fragments)
    out_total = sum(_visible(f) for f in out_fragments)
    unit_conserved = out_total >= ratio * source_total
    for index, (source, out) in enumerate(zip(source_fragments, out_fragments)):
        if source.strip() and not out.strip():
            return False, f"fragment {index} blanked"
        source_len = _visible(source)
        if (len(_content_words(source)) >= 2
                and source_len >= _RATIO_MIN_SOURCE_CHARS
                and _visible(out) < ratio * source_len):
            if unit_conserved and len(source_fragments) > 1:
                return True, ""          # the content moved to a neighbouring fragment
            return False, f"fragment {index} lost content: {_visible(out)} chars from {source_len}"
    return True, ""


# --- glossary enforcement --------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def whole_word(name, ignore_case=False):
    """A regex for `name` standing as a whole word."""
    return re.compile(r"(?<![0-9A-Za-z])" + re.escape(name) + r"(?![0-9A-Za-z])",
                      re.IGNORECASE if ignore_case else 0)


def name_applies(text, name):
    return whole_word(name).search(text) is not None


def _stem(text):
    return text[:max(3, int(len(text) * 0.7))]


ALWAYS_ENFORCED = {"handle", "code", "calendar"}


def glossary_check(source, target, entries):
    """(ok, reason). Enforced only for a whole-string name, a handle/code, or a calendar word."""
    for name, entry in entries.items():
        if not name_applies(source, name):
            continue
        if name.strip() != source.strip() and entry.get("category") not in ALWAYS_ENFORCED:
            continue
        if entry["keep_latin"]:
            if name not in target:
                return False, f"glossary: {name!r} must stay as written"
            continue
        rendering = entry["rendering"]
        if rendering in target or _stem(rendering) in target:
            continue        # endings are the language's business
        if name in target:
            return False, f"glossary: {name!r} must be written {rendering!r}"
    return True, ""
