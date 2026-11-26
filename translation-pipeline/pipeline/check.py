"""Check that a translated page has the same structure as its English page. No model calls.

`compare_page` blanks out every translated piece (a text, an attribute value, a whole inline
phrase) on both pages and requires everything else to be byte-identical. Inside an inline
phrase every tag must keep its attributes and its parent; only the order of its parts may
change, and parts that are never translated (numbers, codes) must stay English. It also
reads each translation back from the page, so the page can be rebuilt from it to compare.
"""
import html as _html
import json
from pathlib import Path

from .extract import ATTR_ALLOW_SET, page_occurrences, unit_key
from .html import escape_for_html, index_html
from .tree import _outer, order_spec, parse


def _keys(root):
    """A stable key per node: (backend id, n-th time seen) or (parent key, tag, rank)."""
    keys, seen = {}, {}

    def walk(node, parent_key):
        ranks = {}
        for child in node.children:
            if child.backend_node_id:
                n = seen.get(child.backend_node_id, 0)
                seen[child.backend_node_id] = n + 1
                key = (child.backend_node_id, n)
            else:
                r = ranks.get(child.tag, 0)
                ranks[child.tag] = r + 1
                key = (parent_key, child.tag, r)
            keys[id(child)] = key
            walk(child, key)

    walk(root, None)
    return keys


def _root_of(node):
    while node.parent is not None:
        node = node.parent
    return node


def _mask(html, spans):
    """Replace each outermost span with one NUL byte."""
    out, pos = [], 0
    for start, end in sorted(spans):
        if start < pos:
            continue                      # inside a span already masked
        out.append(html[pos:start])
        out.append("\x00")
        pos = end
    out.append(html[pos:])
    return "".join(out)


def _open_tag_masked(node, html):
    start, end = node.open_span
    spans = [(s - start, e - start) for name, (s, e, _q) in node.attr_spans.items()
             if name in ATTR_ALLOW_SET]
    return _mask(html[start:end], spans)


def compare_page(en_html, l_html, occurrences=None):
    """{"status": exact|reordered|fail, "why", "readback": {key: entry}, "english": n}."""
    occurrences = occurrences if occurrences is not None else page_occurrences(en_html)
    l_index = index_html(l_html)
    l_keys = _keys(l_index.root)
    l_by_key = {l_keys[id(n)]: n for n in l_index.nodes}
    en_keys = {}
    if occurrences:
        first = occurrences[0]
        en_root = _root_of(first["_tree"][1][0].node if "_tree" in first else first["_node"])
        en_keys = _keys(en_root)
    readback, en_spans, l_spans, reordered, english = {}, [], [], False, 0

    def l_node(en_node):
        node = l_by_key.get(en_keys.get(id(en_node)))
        if node is None:
            raise LookupError(f"node {en_node.backend_node_id} not found on the translated page")
        return node

    try:
        for occ in occurrences:
            if occ["route"] == "subtree":
                by_uid, roots = occ["_tree"]
                texts = {}

                def walk(pieces):
                    nodes = []
                    for piece in pieces:
                        node = l_node(piece.node)
                        if _open_tag_masked(node, l_html) != _open_tag_masked(piece.node, en_html):
                            raise LookupError("open tag changed inside a segment")
                        if piece.text is not None:
                            texts[piece.uid] = l_html[node.text_span[0]:node.text_span[1]]
                            nodes.append((node, (piece.uid, [], [texts[piece.uid]])))
                        else:
                            kids = walk(piece.children)
                            if any(k.parent is not node for k, _ in kids):
                                raise LookupError("a node changed parent inside a segment")
                            nodes.append((node, (piece.uid, [t for _, t in kids], [])))
                    return sorted(nodes, key=lambda pair: pair[0].open_span[0])

                tops = walk(roots)
                tree = [t for _, t in tops]
                spec = order_spec(tree)
                reordered |= spec != order_spec(parse(occ["sent"]))
                for uid in occ["pinned"]:
                    if texts[uid] not in (by_uid[uid].text, escape_for_html(_html.unescape(by_uid[uid].text))):
                        raise LookupError("a copy-class slot changed")
                values = [occ["pinned"].get(uid, texts[uid]) for uid in occ["slot_uids"]]
                english += all(texts[u] == by_uid[u].text for u in occ["slot_uids"])
                readback[unit_key(occ)] = {"text": values, "order": spec}
                en_spans.append(tuple(occ["spans"][0]))
                # A moved last sibling brings its own trailing gap into the segment.
                last_uid = tree[-1][0]
                l_end = _outer(tops[-1][0])[1] + (len(by_uid[last_uid].tail) if
                                                  last_uid != roots[-1].uid else 0)
                l_spans.append((_outer(tops[0][0])[0], l_end))
                continue
            node = l_node(occ["_node"])
            if occ["kind"] == "attribute":
                if occ["_attr"] not in node.attr_spans:
                    raise LookupError("attribute missing on the translated page")
                start, end, _q = node.attr_spans[occ["_attr"]]
            else:
                start, end = node.text_span
            raw, lead, trail = l_html[start:end], occ["leading"][0], occ["trailing"][0]
            if not (raw.startswith(lead) and raw.endswith(trail) and len(raw) >= len(lead) + len(trail)):
                raise LookupError("outer whitespace changed")
            core = raw[len(lead):len(raw) - len(trail)]
            english += core == occ["raw_texts"][0]
            readback[unit_key(occ)] = {"text": [core]}
            en_spans.append(tuple(occ["spans"][0]))
            l_spans.append((start, end))
    except LookupError as exc:
        return {"status": "fail", "why": str(exc), "readback": readback, "english": english}
    if _mask(en_html, en_spans) != _mask(l_html, l_spans):
        return {"status": "fail", "why": "bytes outside the units differ", "readback": readback,
                "english": english}
    return {"status": "reordered" if reordered else "exact", "why": "", "readback": readback,
            "english": english}


def run(out_dir, langs):
    """Count pages of out/{lang}.json whose structure differs from out/en.json."""
    out_dir = Path(out_dir)
    en = json.load(open(out_dir / "en.json", encoding="utf-8"))
    for lang in langs:
        tasks = json.load(open(out_dir / f"{lang}.json", encoding="utf-8"))
        if [t["annotation_id"] for t in tasks] != [t["annotation_id"] for t in en]:
            raise SystemExit(f"{lang}.json and en.json do not hold the same tasks")
        status, units, english, select, in_page = {}, 0, 0, 0, 0
        for en_task, task in zip(en, tasks):
            for en_a, a in zip(en_task["actions"], task["actions"]):
                occs = page_occurrences(en_a["cleaned_html"])
                result = compare_page(en_a["cleaned_html"], a["cleaned_html"], occs)
                status[result["status"]] = status.get(result["status"], 0) + 1
                units += len(occs)
                english += result["english"]
                if a["operation"].get("op") == "SELECT":
                    select += 1
                    in_page += (a["operation"].get("value") or "") in a["cleaned_html"]
        steps = sum(status.values())   # exact = same order; reordered = parts of a phrase moved
        print(f"check {lang}: pages of {steps}: {status}; units left in English {english:,} of "
              f"{units:,}; SELECT value found in its page {in_page} of {select}")
