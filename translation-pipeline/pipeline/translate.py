"""Send the page texts and task sentences of one language to the model, in parallel batches.

Each request holds up to 50 plain texts, 24 inline phrases, 4 tasks, or 16 retries. Texts
from the same part of a page go together, shortest first; a request that fails is split in
two. Every answer is checked (checks.py); a rejected text gets one retry that says why it was
rejected (a retried phrase may not reorder), then it stays English. Accepted answers are
appended to work/cache/{lang}.jsonl, so a re-run only sends what is missing.
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import prompts
from .checks import check, clean, conservation, glossary_check, to_ascii_digits
from .glossary import as_prompt_field, entries_for
from .html import nfc
from .llm import Fatal, SpendCapReached
from .tree import order_spec, parse, shape_of, slot_texts, validate_shape

PLAIN_BATCH, SUBTREE_BATCH, BUNDLE_BATCH, RETRY_BATCH = 50, 24, 4, 16


def load_cache(path):
    """{tuple(key): entry} from an append-only JSON-lines file (later lines win)."""
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                out[tuple(row["key"])] = row
    return out


def context_jobs(pending, batch_size, size_of, min_group=None):
    """Full context groups keep one shared context; leftovers are packed with none."""
    if min_group is None:
        min_group = max(2, batch_size // 4)
    by_context = {}
    for unit in pending:
        by_context.setdefault(unit["context_label"], []).append(unit)
    jobs, leftovers = [], []
    for context, group in by_context.items():
        group.sort(key=size_of)
        if len(group) < min_group:
            leftovers.extend(group)
            continue
        for start in range(0, len(group), batch_size):
            chunk = group[start:start + batch_size]
            if len(chunk) < min_group:
                leftovers.extend(chunk)
            else:
                jobs.append((context, chunk))
    leftovers.sort(key=size_of)
    for start in range(0, len(leftovers), batch_size):
        jobs.append((None, leftovers[start:start + batch_size]))
    return jobs


def unit_items(units, table, reasons=None):
    """The `items` list sent for plain and subtree units (same as for the released data)."""
    items = []
    for i, unit in enumerate(units):
        entry = {"i": i, "text": unit["sent"] if unit["route"] == "subtree" else unit["source_texts"][0]}
        if unit.get("context_label"):
            entry["context"] = unit["context_label"]
        names = entries_for(" ".join(unit["source_texts"]), table) if table else {}
        if names:
            entry["names"] = as_prompt_field(names)
        if reasons:
            why = reasons.get(tuple(unit["key"]))
            if why:
                entry["rejected_because"] = prompts._explain(why)
        items.append(entry)
    return items


def judge_plain(unit, raw, locale, table):
    """(fragments, None) if accepted, else (None, reason)."""
    text = clean(raw)
    source = unit["source_texts"][0]
    names = entries_for(" ".join(unit["source_texts"]), table) if table else {}
    ok, why = check(text, source, 1, locale, tagged=False)
    if not ok:
        return None, why
    names_ok, names_why = glossary_check(" ".join(unit["source_texts"]), text, names)
    if not names_ok:
        return None, names_why
    fragments = list(unit["source_texts"]) if why == "name_normalised_keep_source" else [text]
    fragments = [to_ascii_digits(f) for f in fragments]
    kept, why_kept = conservation(unit["source_texts"], fragments, locale)
    if not kept:
        return None, why_kept
    return [nfc(f) for f in fragments], None


def judge_subtree(unit, raw, locale, table):
    """(slot texts in slot order, order spec) if accepted, else (None, reason)."""
    text = clean(raw)
    tree = parse(text)
    if tree is None:
        return None, "subtree malformed"
    shape = shape_of(unit["sent"])
    ok, why = validate_shape(tree, shape)
    if not ok:
        return None, f"subtree {why}"
    slots = slot_texts(tree, shape[1])
    for uid, source_text in unit["pinned"].items():
        slots[uid] = source_text          # copy-class slots go back to English
    ordered = [to_ascii_digits(nfc(slots.get(uid, ""))) for uid in unit["slot_uids"]]
    kept, why_kept = conservation(unit["source_texts"], ordered, locale)
    if not kept:
        return None, why_kept
    joined_source, joined_out = "\x1f".join(unit["source_texts"]), "\x1f".join(ordered)
    ok, why = check(joined_out, joined_source, 1, locale, tagged=False)
    if not ok:
        return None, why
    names = entries_for(" ".join(unit["source_texts"]), table) if table else {}
    names_ok, names_why = glossary_check(joined_source, joined_out, names)
    if not names_ok:
        return None, names_why
    return (ordered, order_spec(tree)), None


class Run:
    """Translation state for one language."""

    def __init__(self, lang, client, table, cache_path, workers):
        self.lang, self.locale = lang, prompts.LOCALE[lang]
        self.client, self.table, self.workers = client, table, workers
        self.cache_path = cache_path
        self.cache = load_cache(cache_path)
        self.lock = threading.Lock()

    def save(self, key, **entry):
        row = {"key": list(key), **entry}
        with self.lock:
            self.cache[tuple(key)] = row
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _batches(self, jobs, send):
        """Run jobs; a failed batch is halved; the spend cap or a refused request stops everything."""
        def handle(job):
            context, group = job
            try:
                send(context, group)
            except (SpendCapReached, Fatal):
                raise
            except Exception as exc:
                if len(group) == 1:
                    return [(group[0], f"api:{type(exc).__name__}")]
                middle = len(group) // 2
                return handle((context, group[:middle])) + handle((context, group[middle:]))
            return []
        failed = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(handle, job) for job in jobs]
            try:
                for future in as_completed(futures):
                    failed += future.result()
            except BaseException:
                pool.shutdown(cancel_futures=True)   # drop the queued batches; only running ones finish
                raise
        return failed

    def units(self, units, subtree, retry=False, reasons=None):
        """One pass over plain or subtree units; writes rejection reasons into `reasons`."""
        reasons = {} if reasons is None else reasons
        pending = [u for u in units if tuple(u["key"]) not in self.cache]
        size_of = (lambda u: len(u["sent"])) if subtree else (lambda u: sum(len(t) for t in u["source_texts"]))
        if retry:
            ordered = sorted(pending, key=size_of)
            jobs = [(None, ordered[s:s + RETRY_BATCH]) for s in range(0, len(ordered), RETRY_BATCH)]
        else:
            jobs = context_jobs(pending, SUBTREE_BATCH if subtree else PLAIN_BATCH, size_of)
        if subtree:
            instruction = prompts.build_subtree_instruction(self.locale, allow_reorder=not retry)
            instruction += prompts.RETRY_RULE if retry else ""
        else:
            instruction = prompts.build_instruction(self.locale, False, with_context=True, retry=retry)
        incoming = dict(reasons) if reasons else None
        schema = prompts.TranslationBatch

        def send(context, group):
            items = unit_items(group, self.table, incoming)
            returned = self.client.generate_indexed(items, instruction, schema, context=context)
            for i, unit in enumerate(group):
                raw = (returned.get(i) or {}).get("text", "")
                judge = judge_subtree if subtree else judge_plain
                result, why = judge(unit, raw, self.locale, self.table)
                with self.lock:
                    if result is None:
                        reasons[tuple(unit["key"])] = why
                    else:
                        reasons.pop(tuple(unit["key"]), None)
                if result is not None and subtree:
                    self.save(unit["key"], text=result[0], order=result[1])
                elif result is not None:
                    self.save(unit["key"], text=result)
        for unit, why in self._batches(jobs, send):
            reasons[tuple(unit["key"])] = why

    def with_retry(self, units, subtree):
        reasons = {}
        self.units(units, subtree, reasons=reasons)
        missing = [u for u in units if tuple(u["key"]) not in self.cache]
        if missing:
            self.units(missing, subtree, retry=True, reasons=reasons)
        left = sum(1 for u in units if tuple(u["key"]) not in self.cache)
        print(f"  {self.lang} {'subtree' if subtree else 'plain'}: {len(units):,} units, "
              f"{len(missing):,} retried, {left:,} left in English")

    def bundles(self, bundles):
        """Each task sentence with its typed/selected values, 4 tasks per request, no retry."""
        pending = [b for b in bundles if tuple(b["key"]) not in self.cache]
        instruction = prompts.build_bundle_instruction(self.locale)

        def send(_context, group):
            items = [{"i": i, "text": prompts.tag_fragments([it["source"] for it in b["items"]])}
                     for i, b in enumerate(group)]
            returned = self.client.generate_indexed(items, instruction, prompts.TranslationBatch)
            for i, bundle in enumerate(group):
                sources = [it["source"] for it in bundle["items"]]
                text = clean((returned.get(i) or {}).get("text", ""))
                ok, _ = check(text, items[i]["text"], len(sources), self.locale, tagged=True)
                fragments = prompts.untag(text, len(sources)) if ok else None
                if fragments is None:
                    continue
                fragments = [nfc(to_ascii_digits(f)) for f in fragments]
                if conservation(sources, fragments, self.locale)[0]:
                    self.save(bundle["key"], text=fragments)
        jobs = [(None, pending[s:s + BUNDLE_BATCH]) for s in range(0, len(pending), BUNDLE_BATCH)]
        self._batches(jobs, send)
        left = sum(1 for b in bundles if tuple(b["key"]) not in self.cache)
        print(f"  {self.lang} bundles: {len(bundles)} tasks, {left} left in English")


def run(units, bundles, langs, client, work, workers):
    (work / "cache").mkdir(parents=True, exist_ok=True)
    for unit in units:
        if unit["route"] == "subtree":
            unit["pinned"] = {int(k): v for k, v in unit["pinned"].items()}
    for lang in langs:
        path = work / "glossary" / f"{lang}.json"
        table = json.loads(path.read_text("utf-8")) if path.exists() else {}
        state = Run(lang, client, table, work / "cache" / f"{lang}.jsonl", workers)
        try:
            state.with_retry([u for u in units if u["route"] == "plain"], subtree=False)
            state.with_retry([u for u in units if u["route"] == "subtree"], subtree=True)
            state.bundles(bundles)
        finally:
            print(f"  spend so far ${client.spent:.4f} over {client.calls} calls")
