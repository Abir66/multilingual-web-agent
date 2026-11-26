"""Pick one spelling per name and per language, so a name is written the same way everywhere.

1. find names: capitalised phrases (and CamelCase words) seen in 2 or more different strings;
2. ask the model what kind of name each one is (person, band, work, place, brand, product,
   handle, code, or a common word, which is dropped);
3. ask the model how to write people, bands, works and places in each language's script;
   brands, products, handles and codes stay as written. Month and weekday names are asked too.
Each text sent for translation carries up to 6 of these names and 3 calendar words.
"""
import collections
import json
import re

from . import prompts
from .checks import name_applies
from .llm import Fatal, SpendCapReached

TRANSLITERATE = {"person", "band", "work", "place"}
KEEP_LATIN = {"brand", "product", "handle", "code"}

CAP_PHRASE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+(?:[A-Z][a-z]{2,}|of|and|the|de|la)){0,3})\b")
UI_STOPWORDS = set("""From This That These Those The With And For Your You New All More
See Add Get Show Save Free Best Top Sign View Next Back Home Search Filter Sort Price
Date Time Book Find Select Change Clear Close Open Read Learn Track Listen Watch Play
Buy Shop Help About Contact Terms Privacy Policy Cookie Cookies Menu Login Logout
Submit Cancel Continue Guest Room Rooms Adult Adults Child Children Night Nights Day
Days Week Month Year Hour Hours Min Max Any None Other Please Sorry Error Loading
Results Result Page Pages Item Items Total Subtotal Details Detail Info Available Sold
Out Now Soon Only Left Right Yes Okay Done Edit Delete Remove Update Upload Download
Share Follow Like Comment Comments Reply Post Posted News Sports Music Video Videos
Photo Photos Image Images Game Games Shipping Returns Account Cart Checkout Order
Orders Review Reviews Rating Ratings Sale Deal Deals Offer Offers Gift Cards Card
Size Color Colour Style Brand Brands Category Categories Department Store Stores
Location Locations Address Phone Email Name First Last Enter Type Choose Apply
Reset Refine Compare Wishlist Favorites Favourites Recently Viewed Popular Featured
Trending Recommended Similar Related Sponsored Advertisement""".split())

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
              "Oct", "Nov", "Dec"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAY_ABBR = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CALENDAR = MONTHS + MONTH_ABBR + WEEKDAYS + WEEKDAY_ABBR


def _subphrases(phrase):
    """Every run of words in a captured phrase, longest first, minus UI-word edges."""
    words = phrase.split()
    out = []
    for length in range(len(words), 0, -1):
        for start in range(0, len(words) - length + 1):
            run = words[start:start + length]
            leads_a_name = (len(run) > 1 and run[0] in UI_STOPWORDS
                            and run[1] not in UI_STOPWORDS and run[1][:1].isupper())
            if (run[0] in UI_STOPWORDS and not leads_a_name) or run[-1] in UI_STOPWORDS:
                continue
            if length == 1 and (len(run[0]) < 4 or run[0] in UI_STOPWORDS):
                continue
            out.append(" ".join(run))
    return out


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z]{2,}")


def _camel_names(text):
    """Single tokens with an inner capital: BoardGameGeek, RPGGeek."""
    for token in _TOKEN_RE.findall(text):
        if (token[0].isupper() and any(c.islower() for c in token)
                and any(c.isupper() for c in token[1:])):
            yield token


def harvest(sources, minimum_occurrences=2):
    counts = collections.Counter()
    for text in sources:
        found = set()
        for phrase in CAP_PHRASE.findall(text):
            for candidate in _subphrases(phrase.strip()):
                if candidate and candidate not in CALENDAR:
                    found.add(candidate)
        for token in _camel_names(text):
            if token not in CALENDAR:
                found.add(token)
        counts.update(found)
    kept = {name: n for name, n in counts.items() if n >= minimum_occurrences}
    redundant = set()   # a sub-phrase never seen apart from a longer one adds nothing
    for name, n in kept.items():
        for other, m in kept.items():
            if name != other and len(other) > len(name) and name in other and m >= n:
                redundant.add(name)
                break
    return sorted(name for name in kept if name not in redundant)


def _ask(client, names, instruction, schema, field, keep, batch_size=100):
    """Ask about `names` 100 at a time and call keep(name, answer) for each answer at once,
    so answers already paid for are kept if the spend cap stops the run. A failed batch is skipped."""
    for s in range(0, len(names), batch_size):
        chunk = names[s:s + batch_size]
        items = [{"i": i, "text": name} for i, name in enumerate(chunk)]
        try:
            returned = client.generate_indexed(items, instruction, schema)
        except (SpendCapReached, Fatal):
            raise
        except Exception as exc:
            print(f"  glossary batch failed ({type(exc).__name__}); {len(chunk)} names undecided")
            continue
        for i, name in enumerate(chunk):
            value = ((returned.get(i) or {}).get(field) or "").strip()
            if value:
                keep(name, value)


def date_terms(text):
    """Calendar words that belong to a date (a day number beside them, or chained to one)."""
    spots = []
    for match in _CALENDAR_OCCURRENCE.finditer(text):
        before = _DAY_BEFORE.search(text[max(0, match.start() - 5):match.start()])
        after = _DAY_AFTER.match(text[match.end():match.end() + 5])
        anchored = (_is_day(before.group(1) if before else None)
                    or _is_day(after.group(1) if after else None))
        spots.append([match.start(), match.end(), match.group(1), anchored])
    changed = True
    while changed:
        changed = False
        for i, spot in enumerate(spots):
            if spot[3]:
                continue
            for j in (i - 1, i + 1):
                if not 0 <= j < len(spots) or not spots[j][3]:
                    continue
                gap = (text[spot[1]:spots[j][0]] if j > i else text[spots[j][1]:spot[0]])
                if len(gap) <= 3 and not re.search(r"[0-9A-Za-z]", gap):
                    spot[3] = changed = True
                    break
    return {spot[2] for spot in spots if spot[3]}


_CALENDAR_OCCURRENCE = re.compile(
    r"(?<![0-9A-Za-z])(" + "|".join(sorted(CALENDAR, key=len, reverse=True)) +
    r")(?![0-9A-Za-z])", re.I)
_DAY_BEFORE = re.compile(r"(?<![0-9A-Za-z])(\d{1,2})(?:st|nd|rd|th)?[\s,./-]{0,2}$", re.I)
_DAY_AFTER = re.compile(r"^[\s,./-]{0,2}(\d{1,2})(?:st|nd|rd|th)?(?![0-9A-Za-z])", re.I)


def _is_day(value):
    return value is not None and 1 <= int(value) <= 31


def entries_for(text, table, limit=6, calendar_limit=3):
    """The glossary entries that apply to one source string (longest names first)."""
    hits = [(name, entry) for name, entry in table.items()
            if entry.get("category") != "calendar" and name_applies(text, name)]
    hits.sort(key=lambda pair: -len(pair[0]))
    chosen = hits[:limit]
    dated = date_terms(text)
    if dated:
        by_name = {name.lower(): entry for name, entry in table.items()
                   if entry.get("category") == "calendar"}
        calendar = []
        for term in sorted(dated, key=len, reverse=True):
            entry = by_name.get(term.lower())
            if entry is not None and name_applies(text, term):
                calendar.append((term, entry))
        chosen += calendar[:calendar_limit]
    return dict(chosen)


def as_prompt_field(entries):
    return [{"name": name, "write_as": entry["rendering"]} for name, entry in entries.items()]


def run(units, bundles, langs, client, work):
    """Write work/glossary/categories.json, common.json and {lang}.json (adding to what is there)."""
    folder = work / "glossary"
    folder.mkdir(parents=True, exist_ok=True)
    load = lambda p, empty: json.loads(p.read_text("utf-8")) if p.exists() else empty  # noqa: E731
    sources = {u["source_key"] for u in units}
    for bundle in bundles:
        sources.update(item["source"] for item in bundle["items"])
    names = harvest(sources)
    categories = load(folder / "categories.json", {})
    common = set(load(folder / "common.json", []))
    fresh = [n for n in names if n not in categories and n not in common]
    if fresh:
        answers = {}
        try:
            _ask(client, fresh, prompts.CLASSIFY_INSTRUCTION, prompts.CategoryBatch, "category",
                 answers.__setitem__)
        finally:                   # also when stopped: keep what was paid for
            for name in fresh:
                category = answers.get(name, "").lower()
                if category in TRANSLITERATE | KEEP_LATIN:
                    categories[name] = category
                elif name in answers:
                    common.add(name)   # a failed batch is retried next time, not marked common
            (folder / "categories.json").write_text(json.dumps(categories, ensure_ascii=False, indent=1), "utf-8")
            (folder / "common.json").write_text(json.dumps(sorted(common), ensure_ascii=False, indent=1), "utf-8")
    print(f"glossary: {len(names):,} names harvested, {len(categories):,} are names")
    for lang in langs:
        locale = prompts.LOCALE[lang]
        path = folder / f"{lang}.json"
        table = load(path, {})
        for name, category in categories.items():
            if category in KEEP_LATIN and name not in table:
                table[name] = {"category": category, "rendering": name, "keep_latin": True}
        needs = sorted(n for n, c in categories.items() if c in TRANSLITERATE and n not in table)

        def keep_name(name, rendering):
            table[name] = {"category": categories[name], "rendering": rendering, "keep_latin": False}

        def keep_calendar(term, rendering):
            table[term] = {"category": "calendar", "rendering": rendering, "keep_latin": False}
        try:
            _ask(client, needs, prompts.render_instruction(locale), prompts.RenderBatch, "rendering",
                 keep_name)
            missing = [t for t in CALENDAR if t not in table]
            if missing:
                _ask(client, missing, prompts.calendar_instruction(locale), prompts.RenderBatch,
                     "rendering", keep_calendar, batch_size=len(missing))
        finally:                   # also when stopped: keep what was paid for
            path.write_text(json.dumps(table, ensure_ascii=False, indent=1), "utf-8")
        print(f"  {lang}: {len(table):,} entries")
