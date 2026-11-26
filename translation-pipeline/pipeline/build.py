"""Write out/{lang}.json from the English tasks, the saved translations and the glossary. No model calls.

1. put the translations into each English page: a text or attribute is replaced in place;
   a translated inline phrase (e.g. a sentence with a link inside) is rebuilt from the English
   bytes, so tags and attributes stay the same and only the order of its parts may change;
2. make the typed/selected values and the task sentence match the translated page;
3. fixes.json (base64, so no test text is stored in plain text): 8 typed-value fixes;
4. action_reprs (the "[tag] label -> ACTION" lines): the label is re-read from this page;
5. write the release format (the last step's action_repr is left out, as in the release).
"""
import base64
import collections
import json
import re
from pathlib import Path

from lxml import html as lxml_html

from .checks import whole_word as boundary
from .extract import page_occurrences, unit_key
from .glossary import MONTH_ABBR, MONTHS
from .html import apply_replacements, escape_for_html
from .tree import rebuild, tree_from_spec, validate

FIXES = Path(__file__).resolve().parent.parent / "fixes.json"


def splice_page(html, occurrences, results):
    """The translated page. `results` maps a unit key to {"text": [...], "order"?: spec}."""
    patches, runs = [], []
    for occ in occurrences:
        entry = results.get(unit_key(occ))
        if entry is None:
            continue                              # left in English
        if occ["route"] == "subtree":
            runs.append((occ, entry))
            continue
        for i, (start, end) in enumerate(occ["spans"]):
            value = escape_for_html(entry["text"][i], quote=occ.get("quote"))
            patches.append((start, end, occ["leading"][i] + value + occ["trailing"][i]))
    if runs:
        ranges = sorted(tuple(occ["spans"][0]) for occ, _ in runs)
        outside, inner = [], {span: [] for span in ranges}
        for patch in patches:                     # attribute patches inside a segment go to it
            home = next((r for r in ranges if r[0] <= patch[0] and patch[1] <= r[1]), None)
            (inner[home] if home else outside).append(patch)
        patches = outside
        for occ, entry in runs:
            span = tuple(occ["spans"][0])
            by_uid, roots = occ["_tree"]
            texts = {uid: escape_for_html(v) for uid, v in zip(occ["slot_uids"], entry["text"])}
            tree = tree_from_spec(entry["order"], texts)
            ok, why = validate(tree, by_uid, roots)
            if not ok:
                raise ValueError(f"segment {span}: {why}")
            patches.append((span[0], span[1], rebuild(tree, by_uid, html, roots, inner[span])))
    return apply_replacements(html, patches) if patches else html


# --- value and task-sentence fix --------------------------------------------------------------
WORDS = re.compile(r"[A-Za-z][A-Za-z \-']*")
_NOT_LETTER = r"[ঀ-৿ऀ-ॿЀ-ӿA-Za-z]"


def fix_task(lang, en_task, task, table, lookup, memory, overrides):
    """Fix one translated task in place. Every rule reads the page; none edits it."""
    ops = [(a.get("operation") or {}, ((e.get("operation") or {}).get("value") or "").strip(),
            a["cleaned_html"]) for a, e in zip(task["actions"], en_task["actions"])]
    for op, source, page in ops:                  # SELECT := the option as it reads on the page
        value = (op.get("value") or "").strip()
        if not value or not source:
            continue
        if op.get("op") == "SELECT" and value not in page:
            rendering = str((table.get(source) or {}).get("rendering", "")).strip()
            for candidate in (lookup.get(source), rendering, source):
                if candidate and candidate in page:
                    op["value"] = candidate
                    break
        elif op.get("op") == "TYPE":
            entry = table.get(source)
            rendering = str((entry or {}).get("rendering", "")).strip()
            if entry and not entry.get("keep_latin") and rendering and rendering != value:
                op["value"] = rendering
    english, text = en_task["confirmed_task"], task["confirmed_task"]
    names = sorted(((n, str(e.get("rendering", "")).strip()) for n, e in table.items()
                    if not e.get("keep_latin")
                    and len(n) >= (3 if e.get("category") == "calendar" else 4)
                    and str(e.get("rendering", "")).strip() not in ("", n)), key=lambda p: -len(p[0]))
    applicable = [(n, r) for n, r in names if boundary(n, True).search(english)]
    for name, rendering in applicable:            # glossary names in the task, whole words
        if any(name != o and name.lower() in o.lower() for o, _ in applicable):
            continue
        if boundary(name, True).search(text) and rendering not in text:
            text = boundary(name, True).sub(rendering, text)
    if lang in ("bn", "hi"):                      # months written out in full
        for abbr, full in zip(MONTH_ABBR, MONTHS):
            if not (boundary(abbr, True).search(english) or boundary(full, True).search(english)):
                continue
            long_form = str((table.get(full) or {}).get("rendering", "")).strip()
            if not long_form or long_form in (abbr, full):
                continue
            short_form = str((table.get(abbr) or {}).get("rendering", "")).strip()
            for c in sorted({short_form} | {long_form[:n] for n in range(2, len(long_form))},
                            key=len, reverse=True):
                pattern = re.compile(f"(?<!{_NOT_LETTER})" + re.escape(c) + f"(?!{_NOT_LETTER})")
                if c and c != long_form and pattern.search(text):
                    text = pattern.sub(long_form, text)
    for op, source, _ in ops:                     # the task names the value the way the key does
        value = (op.get("value") or "").strip()
        if (value and source and value != source and boundary(source).search(english)
                and boundary(source).search(text) and value not in text):
            text = re.sub(boundary(source), value, text)
    by_lower = {n.lower(): e for n, e in table.items()}
    for op, source, _ in ops:                     # a TYPE value left English: take the task's word
        value = (op.get("value") or "").strip()
        if (op.get("op") != "TYPE" or not value or value != source or not WORDS.fullmatch(source)
                or not boundary(source, True).search(english) or boundary(source, True).search(text)):
            continue
        entry = by_lower.get(source.lower())
        candidates = [overrides.get((lang, source)) or overrides.get((lang, source.lower()))]
        if entry and not entry.get("keep_latin"):
            candidates.append(str(entry.get("rendering", "")).strip())
        candidates += memory.get(source.lower(), [])
        found = next((c for c in candidates if c and c in text), None)
        if found:
            op["value"] = found
    task["confirmed_task"] = text
    for op, source, page in ops:                  # a whole-name value gets the page's rendering
        value = (op.get("value") or "").strip()
        entry = table.get(source)
        if value and source and value == source and entry and not entry.get("keep_latin"):
            rendering = str(entry.get("rendering", "")).strip()
            if rendering and rendering != source and rendering in page:
                op["value"] = rendering


def load_fixes(path=FIXES):
    """{(lang, English typed value): its translation}, decoded from base64."""
    raw = json.loads(path.read_text("utf-8"))
    dec = lambda s: base64.b64decode(s).decode("utf-8")  # noqa: E731
    return {(lang, dec(a)): dec(b) for lang, a, b in raw["type_overrides"]}


# --- action_reprs (node rule) -------------------------------------------------------------------
REPR = re.compile(r'^\[(.*?)\] (.*?) -> (\w+)(?:: (.*))?$', re.S)
LABEL_FIELDS = ("aria_label", "title", "placeholder", "alt", "value")


def node_label(page, node_id):
    """First non-empty of aria_label, title, placeholder, alt, value, whole subtree text."""
    doc = lxml_html.fromstring(page)
    node = next((n for n in doc.iter() if isinstance(n.tag, str)
                 and n.get("backend_node_id") == node_id), None)
    if node is None:
        return None
    for field in LABEL_FIELDS:
        if (node.get(field) or "").strip():
            return node.get(field).strip()
    return " ".join(" ".join(node.itertext()).split()) or None


def localise_reprs(en_task, task):
    """EN reprs with the label re-read from this page and the value from this operation."""
    out = []
    for en_repr, action in zip(en_task["action_reprs"], task["actions"]):
        tag, raw_label, op, en_val = REPR.match(en_repr).groups()
        lead = raw_label[:len(raw_label) - len(raw_label.lstrip())]
        trail = raw_label[len(raw_label.rstrip()):]
        target = action.get("target")
        label = node_label(action["cleaned_html"], target["backend_node_id"]) if target else None
        s = f"[{tag}] {lead}{label if label is not None else raw_label.strip()}{trail} -> {op}"
        if en_val is not None:
            v = action["operation"].get("value")
            s += f": {v if v not in (None, '') else en_val}"
        out.append(s)
    return out


def release_record(task, reprs):
    return {"annotation_id": task["annotation_id"], "website": task["website"],
            "domain": task["domain"], "subdomain": task["subdomain"], "split": task["split"],
            "confirmed_task": task["confirmed_task"], "action_reprs": reprs[:len(task["actions"]) - 1],
            "actions": [{k: a[k] for k in ("action_uid", "cleaned_html", "operation", "target",
                                           "pos_candidates")} for a in task["actions"]]}


def build_language(lang, en_tasks, cache, table, overrides):
    """Translated tasks (before reprs) for one language."""
    lookup, memory, out = {}, collections.defaultdict(collections.Counter), []
    for key, entry in cache.items():               # every plain translation of a string
        if key[4] == "plain":
            memory[key[3].lower()][entry["text"][0]] += 1
    memory = {k: [t for t, _ in c.most_common()] for k, c in memory.items()}
    for en_task in en_tasks:
        bundle = cache.get(tuple(en_task["_bundle_key"]))
        values = {}
        if bundle:
            for item, value in zip(en_task["_bundle_items"], bundle["text"]):
                values[item["action_index"]] = value
        task = {**en_task, "confirmed_task": values.get(None, en_task["confirmed_task"]), "actions": []}
        for action_index, action in enumerate(en_task["actions"]):
            occs = page_occurrences(action["cleaned_html"])
            for occ in occs:                       # first translation of each page text
                entry = cache.get(unit_key(occ))
                if entry and occ["kind"] != "attribute":
                    for raw, value in zip(occ["raw_texts"], entry["text"]):
                        if value.strip() and raw.strip() not in lookup:
                            lookup[raw.strip()] = value.strip()
            operation = dict(action["operation"])
            if action_index in values:
                operation["value"] = values[action_index]
            task["actions"].append({**action, "operation": operation,
                                    "cleaned_html": splice_page(action["cleaned_html"], occs, cache)})
        out.append(task)
    for en_task, task in zip(en_tasks, out):
        fix_task(lang, en_task, task, table, lookup, memory, overrides)
    return out


def run(en_tasks, langs, work, out_dir):
    from .extract import task_bundle
    from .translate import load_cache
    overrides = load_fixes()
    for task in en_tasks:
        bundle = task_bundle(task)
        task["_bundle_key"], task["_bundle_items"] = bundle["key"], bundle["items"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        if lang == "en":
            tasks, reprs = en_tasks, [t["action_reprs"] for t in en_tasks]
        else:
            path = work / "glossary" / f"{lang}.json"
            table = json.loads(path.read_text("utf-8")) if path.exists() else {}
            tasks = build_language(lang, en_tasks, load_cache(work / "cache" / f"{lang}.jsonl"),
                                   table, overrides)
            reprs = [localise_reprs(e, t) for e, t in zip(en_tasks, tasks)]
        records = [release_record(t, r) for t, r in zip(tasks, reprs)]
        with open(out_dir / f"{lang}.json", "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
        print(f"build: {lang} {len(records)} tasks, {sum(len(t['actions']) for t in records)} steps")
