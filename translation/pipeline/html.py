"""Read a page's HTML and remember where (at which byte) each tag, text and attribute sits.

Also finds inline phrases, labels each text with where it sits on the page (its context),
and writes translations back. A page is never re-generated from a parse tree: every change
replaces a stretch of the original bytes, so everything else stays exactly as it was.
"""
import re
import unicodedata
from html.parser import HTMLParser

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}

# Tags that do not start a new block. Text inside a run of these siblings is one phrase.
INLINE_TAGS = {
    "text", "a", "span", "b", "i", "em", "strong", "small", "sup", "sub", "u",
    "s", "strike", "mark", "abbr", "acronym", "cite", "code", "q", "time",
    "br", "font", "img", "svg", "picture", "source", "wbr", "nobr", "big",
    "tt", "var", "kbd", "samp", "ins", "del", "bdi", "bdo", "ruby", "rt",
    "rp", "data", "output", "meter", "progress", "label", "dfn", "path", "g",
    "use", "defs", "circle", "rect", "line", "polygon", "polyline", "ellipse",
    "title_", "noscript",
}

MAX_GROUP_FRAGMENTS = 12
MAX_GROUP_CHARS = 1200


class Node:
    __slots__ = ("tag", "attrs", "parent", "children", "text_span", "attr_spans",
                 "index", "backend_node_id", "open_span", "close_span")

    def __init__(self, tag, index):
        self.tag = tag
        self.attrs = {}
        self.attr_spans = {}      # name -> (start, end, quote) of the raw value bytes
        self.parent = None
        self.children = []
        self.text_span = None     # [start, end] of a <text> body
        self.index = index
        self.backend_node_id = None
        self.open_span = None     # (start, end) of "<a href=...>"
        self.close_span = None    # (start, end) of "</a>", None if void


_ATTR_RE = re.compile(r'([^\s=/>]+)\s*=\s*(["\'])')


class SpanIndexer(HTMLParser):
    """Parses Mind2Web `cleaned_html` while recording exact source offsets."""

    # Python >= 3.13 also treats iframe/xmp/noembed/noframes as CDATA; Mind2Web iframes hold text.
    CDATA_CONTENT_ELEMENTS = ("script", "style")
    RCDATA_CONTENT_ELEMENTS = ()

    def __init__(self, html: str):
        super().__init__(convert_charrefs=False)
        self.html = html
        self._line_start = [0]
        for i, ch in enumerate(html):
            if ch == "\n":
                self._line_start.append(i + 1)
        self.root = Node("#root", -1)
        self.stack = [self.root]
        self.nodes = []
        self._counter = 0
        self.feed(html)
        self.close()

    def _offset(self):
        line, col = self.getpos()
        return self._line_start[line - 1] + col

    def _attr_value_spans(self, raw: str, base: int):
        spans = {}
        pos = 0
        while True:
            m = _ATTR_RE.search(raw, pos)
            if not m:
                break
            quote = m.group(2)
            end = raw.find(quote, m.end())
            if end == -1:
                break
            spans[m.group(1)] = (base + m.end(), base + end, quote)
            pos = end + 1
        return spans

    def _open(self, tag, attrs, self_closing):
        start = self._offset()
        raw = self.get_starttag_text() or ""
        node = Node(tag, self._counter)
        self._counter += 1
        node.attrs = {k: v for k, v in attrs}
        node.attr_spans = self._attr_value_spans(raw, start)
        node.backend_node_id = node.attrs.get("backend_node_id")
        node.parent = self.stack[-1]
        self.stack[-1].children.append(node)
        self.nodes.append(node)
        if not self_closing and tag not in VOID_TAGS:
            self.stack.append(node)
        node.open_span = (start, start + len(raw))
        if tag == "text":
            node.text_span = [start + len(raw), start + len(raw)]
        return node

    def handle_starttag(self, tag, attrs):
        self._open(tag, attrs, False)

    def handle_startendtag(self, tag, attrs):
        self._open(tag, attrs, True)

    def handle_endtag(self, tag):
        for depth in range(len(self.stack) - 1, 0, -1):
            if self.stack[depth].tag == tag:
                node = self.stack[depth]
                end_start = self._offset()
                if node.tag == "text" and node.text_span is not None:
                    node.text_span[1] = end_start
                node.close_span = (end_start, end_start + len(tag) + 3)
                del self.stack[depth:]
                return
        # Stray close tag: ignored, as a browser does.


def index_html(html: str):
    return SpanIndexer(html)


# --- inline runs and phrase segments --------------------------------------------------------
def _text_descendants(node, out):
    if node.tag == "text":
        out.append(node)
        return
    for child in node.children:
        _text_descendants(child, out)


def _is_inline(node) -> bool:
    return node.tag in INLINE_TAGS


def _split_oversized(texts):
    """Keep one segment within MAX_GROUP_FRAGMENTS nodes and MAX_GROUP_CHARS characters."""
    chunks = []
    current = []
    size = 0
    for node, text in texts:
        if current and (len(current) >= MAX_GROUP_FRAGMENTS or size + len(text) > MAX_GROUP_CHARS):
            chunks.append(current)
            current, size = [], 0
        current.append((node, text))
        size += len(text)
    if current:
        chunks.append(current)
    return chunks


# A fragment ending on one of these words continues into the next fragment.
_CONTINUATION_WORDS = {
    "a", "an", "and", "or", "but", "nor", "the", "of", "to", "in", "on", "at",
    "by", "for", "with", "from", "into", "onto", "over", "under", "about",
    "as", "is", "are", "was", "were", "be", "been", "being", "your", "our",
    "my", "their", "its", "his", "her",
    "if", "when", "while", "than", "per", "via",
}
_TERMINAL_PUNCT = ".!?"
_CONTINUING_START = ",;:.!?)]}'’”…-–—&/"
_LETTER_RE = re.compile(r'[A-Za-z]')


def _nearest_link(node):
    cur = node.parent
    while cur is not None and cur.tag != "#root":
        if cur.tag in ("a", "button", "option"):
            return id(cur)
        cur = cur.parent
    return None


def _continues(previous: str, nxt: str, same_link: bool = True) -> bool:
    """Boundary rule between two adjacent inline fragments (True = same phrase)."""
    a = previous.strip()
    b = nxt.strip()
    if not a or not b:
        return True
    first = b[0]
    if first in _CONTINUING_START:
        return True
    last_word_prev = re.split(r"[^A-Za-z']+", a)[-1].lower() if _LETTER_RE.search(a) else ""
    strong = a[-1] in ",-–—&/(" or last_word_prev in _CONTINUATION_WORDS
    if first.islower():
        # Two separate links continue one phrase only on a strong signal.
        return True if same_link else strong
    last_word = re.split(r"[^A-Za-z']+", a)[-1].lower() if _LETTER_RE.search(a) else ""
    if a[-1] in ",-–—&/(" or last_word in _CONTINUATION_WORDS:
        return True
    if a[-1] in _TERMINAL_PUNCT:
        return False
    return False


def _inline_runs(index):
    """Maximal runs of inline siblings, in document order."""
    out = []

    def visit(node):
        run = []
        for child in node.children:
            if _is_inline(child):
                run.append(child)
            else:
                if run:
                    out.append(run)
                    run = []
                visit(child)
        if run:
            out.append(run)

    visit(index.root)
    return [r for r in out if any(n.tag == "text" or n.children for n in r)]


def _root_link(node):
    if node.tag in ("a", "button", "option"):
        return id(node)
    return _nearest_link(node)


def run_text(node, html):
    found = []
    _text_descendants(node, found)
    return "".join(html[t.text_span[0]:t.text_span[1]] for t in found if t.text_span)


def subtree_segments(index, html):
    """Inline runs split into phrase segments, each a list of top-level nodes."""
    out = []
    for run in _inline_runs(index):
        pairs = [(node, run_text(node, html)) for node in run]
        segments, current = [], []
        for node, text in pairs:
            if current and not _continues(
                    current[-1][1], text,
                    same_link=_root_link(current[-1][0]) == _root_link(node)):
                segments.append(current)
                current = []
            current.append((node, text))
        if current:
            segments.append(current)
        for segment in segments:
            for chunk in _split_oversized(segment):
                out.append([node for node, _ in chunk])
    return out


# --- context label (part of the dedup key and of the prompt) --------------------------------
CONTEXT_TAGS = [
    ("nav", "navigation label"),
    ("header", "site header"),
    ("footer", "page footer"),
    ("select", "dropdown option"),
    ("option", "dropdown option"),
    ("button", "button label"),
    ("form", "web form"),
    ("table", "data table"),
    ("th", "table header"),
    ("h1", "page heading"),
    ("h2", "section heading"),
    ("h3", "section heading"),
    ("label", "form field label"),
    ("li", "list item"),
]


def context_label(node) -> str:
    chain = []
    cur = node.parent
    while cur is not None and cur.tag != "#root":
        chain.append(cur.tag)
        cur = cur.parent
    for tag, label in CONTEXT_TAGS:
        if tag in chain:
            return label
    return "page text"


def context_signature(label: str, kind: str, field: str) -> str:
    return f"{kind}|{field}|{label}"


# --- write-back -------------------------------------------------------------------------------
_VALID_ENTITY = re.compile(r'&(?:#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});')


def split_ws(raw: str):
    """(leading whitespace, core, trailing whitespace); all-space text is all 'leading'."""
    start = len(raw) - len(raw.lstrip())
    end = len(raw.rstrip())
    if start >= end:
        return raw, "", ""
    return raw[:start], raw[start:end], raw[end:]


def escape_for_html(text: str, quote=None) -> str:
    """Escape only what must be escaped, leaving valid entities untouched."""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "&":
            match = _VALID_ENTITY.match(text, i)
            if match:
                out.append(match.group(0))
                i = match.end()
                continue
            out.append("&amp;")
        elif ch == "<":
            out.append("&lt;")
        elif ch == ">":
            out.append("&gt;")
        elif quote and ch == quote:
            out.append("&quot;" if quote == '"' else "&#39;")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def apply_replacements(html: str, replacements) -> str:
    """Patch (start, end, value) spans in the original string, last offset first."""
    ordered = sorted(replacements, key=lambda r: -r[0])
    last_start = None
    out = html
    for start, end, value in ordered:
        if last_start is not None and end > last_start:
            raise ValueError(f"overlapping replacement spans at {start}:{end}")
        out = out[:start] + value + out[end:]
        last_start = start
    return out


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)
