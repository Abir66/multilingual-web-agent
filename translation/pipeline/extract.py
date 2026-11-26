"""Find what to translate on each English page and in each task. No model calls.

A "unit" is one piece of text sent to the model. There are three kinds:
  * `text` (route `plain`): the text of one HTML element, with its outer spaces set aside;
  * `subtree` (route `subtree`): an inline phrase that spans several tags, e.g. a sentence
    with a link inside, sent as a `[N ...]` tree so the words can be reordered across tags;
  * `attribute` (route `plain`): aria-label, aria-description, aria-valuetext, placeholder,
    alt or title.
A task "bundle" holds the task sentence (part 0) and every typed/selected value (parts 1..n),
so they are translated together and agree. Each place a unit appears on a page is an
"occurrence"; the same unit is sent only once, keyed by (kind, field, context, text, route).
"""
import html as _html
import json
import re

from .html import (_VALID_ENTITY, context_label, context_signature, index_html, split_ws,
                   subtree_segments)
from .tree import build_subtree, parse

ATTR_ALLOW_SET = {"aria_label", "aria_description", "placeholder", "alt", "title",
                  "aria-label", "aria-description", "aria-valuetext", "aria_valuetext"}

_URL_RE = re.compile(
    r'(?:https?://|www\.)[^\s<>"\']+'
    r'|(?<![A-Za-z0-9])/[A-Za-z0-9_\-.]+(?:/[A-Za-z0-9_\-.]+)+'
)
_EMAIL_RE = re.compile(r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}')
_VAR_RE = re.compile(r'\{\{[^{}]{1,60}\}\}|\{[^{}\s]{1,40}\}|\$\{[^{}]{1,40}\}|%[sdif]\b|%\d+\$[sdif]')
_MONEY_RE = re.compile(r'[$€£¥₹]\s?\d[\d,.]*(?:\s?[-–]\s?[$€£¥₹]?\s?\d[\d,.]*)?')
_CODE_RE = re.compile(r'\b(?=[A-Z0-9\-]{4,}\b)(?=[A-Z0-9\-]*\d)[A-Z0-9\-]+\b')
_TIME_RE = re.compile(r'\b\d{1,2}:\d{2}(?::\d{2})?\s?(?:[AaPp]\.?[Mm]\.?)?\b')
_DATE_RE = re.compile(r'\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b')
_WORDY_RE = re.compile(r'[A-Za-z]{2,}')
LITERAL_PATTERNS = [_URL_RE, _EMAIL_RE, _VAR_RE, _MONEY_RE, _TIME_RE, _DATE_RE, _CODE_RE]


def classify(text: str) -> str:
    """`copy` (never sent), `translate`, or `human_review` (over 3,000 characters: left English)."""
    core = text.strip()
    if not core or not _WORDY_RE.search(core):
        return "copy"
    if _EMAIL_RE.fullmatch(core) or _URL_RE.fullmatch(core):
        return "copy"
    stripped = _VALID_ENTITY.sub("", core)
    if not _WORDY_RE.search(stripped):
        return "copy"
    probe = stripped
    for pattern in LITERAL_PATTERNS:   # a string of nothing but literals carries no language
        probe = pattern.sub(" ", probe)
    if not _WORDY_RE.search(probe):
        return "copy"
    if len(core) > 3000:
        return "human_review"
    return "translate"


def unit_key(occ):
    return (occ["kind"], occ["field"], occ["context_signature"], occ["source_key"], occ["route"])


def page_occurrences(html):
    """Every place on one page with text to translate, in page order (as for the released data).

    Keys starting with "_" hold parsed nodes for in-process use (never written to disk)."""
    out = []
    index = index_html(html)
    for segment in subtree_segments(index, html):
        sent, by_uid, roots, span = build_subtree(segment, html)
        slots = [uid for uid in sorted(by_uid) if by_uid[uid].text is not None]
        raw_sources, pinned, translatable = [], {}, 0
        for uid in slots:
            raw = by_uid[uid].text
            raw_sources.append(raw)
            if classify(split_ws(raw)[1]) == "translate":
                translatable += 1
            else:
                pinned[uid] = raw      # sent for context, put back to English afterwards
        if not translatable:
            continue
        sources = [_html.unescape(raw) for raw in raw_sources]
        nodes = [by_uid[uid].node for uid in slots]
        movable = len(roots) > 1 or any(len(p.children) > 1 for p in by_uid.values())
        # A literal "]" in page text breaks the skeleton: such segments go node by node.
        if parse(sent) is not None and (movable or len(slots) > 1):
            label = context_label(nodes[0])
            out.append({
                "kind": "subtree", "field": "text", "route": "subtree",
                "context_label": label,
                "context_signature": context_signature(label, "subtree", "text"),
                "spans": [list(span)], "leading": [""] * len(slots), "trailing": [""] * len(slots),
                "source_texts": sources, "raw_texts": raw_sources, "quote": None,
                "slot_spans": [list(by_uid[uid].node.text_span) for uid in slots],
                "slot_uids": slots, "sent": sent, "source_key": sent,
                "pinned": {uid: _html.unescape(text) for uid, text in pinned.items()},
                "node_ids": [n.backend_node_id for n in nodes], "_tree": (by_uid, roots)})
            continue
        for position, uid in enumerate(slots):
            if uid in pinned:
                continue
            node = by_uid[uid].node
            lead, core, trail = split_ws(raw_sources[position])
            if not core:
                continue
            label = context_label(node)
            text = _html.unescape(core)
            out.append({
                "kind": "text", "field": "text", "route": "plain",
                "context_label": label, "context_signature": context_signature(label, "text", "text"),
                "spans": [list(node.text_span)], "leading": [lead], "trailing": [trail],
                "source_texts": [text], "raw_texts": [core], "quote": None,
                "source_key": text, "node_ids": [node.backend_node_id], "_node": node})
    for node in index.nodes:
        for name, (start, end, quote) in node.attr_spans.items():
            if name not in ATTR_ALLOW_SET:
                continue
            lead, core, trail = split_ws(html[start:end])
            if classify(core) != "translate":
                continue
            canonical = name.replace("-", "_")
            label = f"{canonical} of {node.tag}"
            text = _html.unescape(core)
            out.append({
                "kind": "attribute", "field": canonical, "route": "plain",
                "context_label": label,
                "context_signature": context_signature(label, "attribute", canonical),
                "spans": [[start, end]], "leading": [lead], "trailing": [trail],
                "source_texts": [text], "raw_texts": [core], "quote": quote,
                "source_key": text, "node_ids": [node.backend_node_id], "_node": node, "_attr": name})
    return out


def task_bundle(task):
    """Segment 0 = the task sentence; then each non-empty, translatable operation value."""
    items = [{"role": "confirmed_task", "action_index": None,
              "source": task["confirmed_task"].strip()}]
    for action_index, action in enumerate(task["actions"]):
        value = (action.get("operation") or {}).get("value", "")
        if value.strip() and classify(value.strip()) == "translate":
            items.append({"role": "operation_value", "action_index": action_index,
                          "source": value.strip(), "op": action["operation"].get("op")})
    return {"annotation_id": task["annotation_id"], "items": items,
            "key": ["task_bundle", "confirmed_task",
                    context_signature("instruction", "task_bundle", "confirmed_task"),
                    "\x1f".join(i["source"] for i in items), "bundle"]}


def distinct_units(occurrences):
    """One unit per key, in first-seen order, with how many times it occurs."""
    table = {}
    for occ in occurrences:
        key = unit_key(occ)
        if key not in table:
            unit = {k: occ[k] for k in ("kind", "field", "route", "context_label",
                                        "context_signature", "source_key", "source_texts")}
            if occ["route"] == "subtree":
                unit.update(sent=occ["sent"], slot_uids=occ["slot_uids"], pinned=occ["pinned"])
            unit["key"] = list(key)
            unit["count"] = 0
            table[key] = unit
        table[key]["count"] += 1
    return list(table.values())


def run(tasks, work):
    """Write work/units.jsonl and work/bundles.jsonl from the English tasks."""
    occurrences = [occ for task in tasks for action in task["actions"]
                   for occ in page_occurrences(action["cleaned_html"])]
    units = distinct_units(occurrences)
    with open(work / "units.jsonl", "w", encoding="utf-8") as f:
        for unit in units:
            f.write(json.dumps(unit, ensure_ascii=False) + "\n")
    with open(work / "bundles.jsonl", "w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task_bundle(task), ensure_ascii=False) + "\n")
    routes = {}
    for unit in units:
        routes[unit["route"]] = routes.get(unit["route"], 0) + 1
    print(f"extract: {len(occurrences):,} occurrences -> {len(units):,} distinct units {routes}; "
          f"{len(tasks)} task bundles")
