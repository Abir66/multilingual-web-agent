"""Turn a Mind2Web `cleaned_html` page into the observation text shown to the model.

Steps: inline `<text>` wrapper nodes into their parent, keep only a few attributes, collapse
whitespace, then renumber the ids of interactive elements as 1..N in document order. The
model never sees the dataset's backend_node_id; `render` returns the map back to it.
"""
import re
import unicodedata

from lxml import etree

# Attributes that name a control or give it form semantics.
KEEP_ATTRS = {"role", "aria_label", "title", "placeholder", "alt",
              "type", "value", "input_value", "name"}
ID_ATTR = "i"                      # shown id attribute
SRC_ID_ATTR = "backend_node_id"    # dataset id attribute
MIN_LABEL = 1                      # first shown id

# Text runs and attribute values are cut at this many characters (as in Mind2Web's clean_tree).
MAX_TEXT_CHARS = 200
MAX_ATTR_CHARS = 200

# Only these elements get an id.
INTERACTIVE_TAGS = {"a", "button", "input", "select", "textarea", "option", "label", "summary"}
INTERACTIVE_ROLES = {"button", "link", "textbox", "searchbox", "checkbox", "radio", "combobox",
                     "listbox", "option", "menuitem", "menuitemcheckbox", "menuitemradio",
                     "tab", "switch", "slider", "spinbutton"}

_WS = re.compile(r"\s+")
# Control bytes that lxml parses but cannot serialise.
_C0_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _is_interactive(node):
    return node.tag in INTERACTIVE_TAGS or node.attrib.get("role") in INTERACTIVE_ROLES


def _squash(s, limit=0):
    """Collapse whitespace; cut to `limit` characters (without a stranded combining mark)."""
    s = _WS.sub(" ", s).strip()
    if limit and len(s) > limit:
        cut = s[:limit]
        while cut and unicodedata.category(cut[-1]) in ("Mn", "Mc", "Me"):
            cut = cut[:-1]
        s = cut + "…"
    return s


def _inline_text_nodes(tree):
    """Fold `<text backend_node_id=N>words</text>` into the parent's text/tail."""
    for node in tree.xpath("//text"):
        parent = node.getparent()
        if parent is None:
            continue
        text = " ".join(x for x in (_squash(node.text or ""), _squash(node.tail or "")) if x)
        prev = node.getprevious()
        if prev is not None:
            prev.tail = _squash((prev.tail or "") + " " + text)
        else:
            parent.text = _squash((parent.text or "") + " " + text)
        parent.remove(node)


def _strip_attrs(tree):
    """Drop attributes outside KEEP_ATTRS, rename the id attribute, squash whitespace."""
    for node in tree.xpath("//*"):
        node_id = node.attrib.get(SRC_ID_ATTR)
        for attr in list(node.attrib):
            if attr not in KEEP_ATTRS:
                node.attrib.pop(attr)
            else:
                node.attrib[attr] = _squash(node.attrib[attr], MAX_ATTR_CHARS)
        if node_id is not None:
            node.attrib[ID_ATTR] = node_id
        if node.text is not None:
            node.text = _squash(node.text, MAX_TEXT_CHARS) or None
        if node.tail is not None:
            node.tail = _squash(node.tail, MAX_TEXT_CHARS) or None


def _relabel(tree):
    """Give interactive nodes the ids MIN_LABEL, +1, ... in document order; remove other ids.
    Returns {shown id: backend_node_id}."""
    label_map = {}
    for node in tree.iter():
        if not isinstance(node.tag, str):
            continue
        src = node.attrib.pop(ID_ATTR, None)
        if src is None or not _is_interactive(node):
            continue
        label = str(MIN_LABEL + len(label_map))
        label_map[label] = src
        node.attrib[ID_ATTR] = label
    return label_map


def render(cleaned_html):
    """`cleaned_html` (str) -> (observation HTML, label_map).

    label_map maps each shown id (str, 1..N) to the dataset's backend_node_id; N = len(label_map)
    is what the prompt states as the id range.
    """
    src = cleaned_html.encode("utf-8", errors="ignore").decode("utf-8")
    tree = etree.HTML(_C0_RE.sub("", src))
    if tree is None:
        return "", {}
    _inline_text_nodes(tree)
    _strip_attrs(tree)
    label_map = _relabel(tree)
    return etree.tostring(tree, encoding="unicode"), label_map
