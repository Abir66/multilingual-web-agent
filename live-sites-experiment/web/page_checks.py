"""Checks that need no model, and the final verdict rule.

1. url_verdict(): a second verdict from the URLs a run visited (deterministic_verdict.json).
   Kept as a record next to the grader; it does not change the final verdict.
2. Page checks on the page the agent acted on (its saved messages.json):
     YT04  the clicked video is the 20th entry (filter applied first)     - works in every language
     WK01  the clicked revision is row 25 of the history page, newest first - works in every language
     YT02  the clicked video has the most views of the first 10 (Hindi counts only)
     GN02  the clicked card is the youngest on the page (en / zh / ru age words only)
3. final_verdict(): YT04 and WK01 checks, when they decide, set the verdict for every run of the
   family. YT02 and GN02 checks read only some languages, so they are used only when the task
   grader said "unjudgeable". Otherwise the task grader's verdict stands. Anything that is not
   success or failure counts as "not sure".
"""
import html
import json
import os
import re
from urllib.parse import unquote

from lxml import etree

# Talk namespace in each wiki language (matched against a percent-decoded URL).
TALK_NS = "|".join(["Talk:", "Discusión:", "Discussão:", "আলাপ:",
                    "वार्ता:", "Обсуждение:",
                    "讨论:", "File_talk:"])

# family -> (regex over the visited URLs, what it proves, strength).
#   sufficient: the URL is the requested end state.  necessary: it only proves a precondition.
URL_EVIDENCE = {
    "FL01": (r"tfu=EgYIBRAAGAA",             "sort-by-duration applied",        "sufficient"),
    "WK01": (r"[?&]oldid=\d+",               "a specific revision was opened",  "sufficient"),
    "BB01": (r"bbc\.com/[a-z-]+/articles/",  "a BBC article page was opened",   "sufficient"),
    "GN03": (r"news\.google\.com/(read|articles|stories)/", "a news article was opened", "sufficient"),
    "GN04": (r"news\.google\.com/(read|articles)/|^https?://(?!news\.google\.com)[^/]*/.+",
             "an article page was opened, not a story cluster", "necessary"),
    "FL03": (r"tfu=Eg[a-zA-Z0-9]+",          "some flights filter is set",      "necessary"),
    "FL06": (r"tfu=Eg[a-zA-Z0-9]+",          "some flights filter is set",      "necessary"),
    "YT01": (r"youtube\.com/watch\?v=",      "a video page was opened",         "necessary"),
    "YT02": (r"youtube\.com/watch\?v=",      "a video page was opened",         "necessary"),
    "YT03": (r"youtube\.com/(@[^/]+|channel/[^/]+|c/[^/]+)/videos", "the channel's Videos tab was opened", "sufficient"),
    "YT04": (r"youtube\.com/watch\?v=",      "a video page was opened",         "necessary"),
    "WK03": (r"#",                           "a fragment was reached",          "necessary"),
    "CM01": (r"commons\.wikimedia\.org/(?:wiki/|w/index\.php\?[^ ]*title=)File:", "a Commons file page was opened", "necessary"),
    "CM02": (r"commons\.wikimedia\.org/(?:wiki/|w/index\.php\?[^ ]*title=)File:", "a Commons file page was opened", "necessary"),
    "CM03": (r"upload\.wikimedia\.org/|commons\.wikimedia\.org/(?:wiki/|w/index\.php\?[^ ]*title=)File:",
             "a file page or the full-resolution asset was reached", "necessary"),
    "CM04": (r"commons\.wikimedia\.org/(?:wiki/|w/index\.php\?[^ ]*title=)File:", "a Commons file page was opened", "necessary"),
    "CM05": (r"commons\.wikimedia\.org/(?:wiki/|w/index\.php\?[^ ]*title=)File_talk:", "the file's talk page was opened", "sufficient"),
    "WD01": (r"wikidata\.org/.*action=history", "the item's history was opened", "sufficient"),
    "WD02": (r"wikidata\.org/.*(Talk:|action=edit&section=new)", "the item's talk page was opened", "sufficient"),
    "WD03": (r"\.(wikipedia|wikiquote|wikisource|wikivoyage|wiktionary)\.org/",
             "a sitelink was followed off Wikidata", "necessary"),
    "WD04": (r"wikidata\.org/wiki/Q\d+",  "a linked item was opened",        "necessary"),
    "WT01": (r"wiktionary\.org/.*action=history", "the entry's history was opened", "sufficient"),
    "WT02": (r"wiktionary\.org/.*(" + TALK_NS + r")", "the entry's talk page was opened", "sufficient"),
    "WT03": (r"wiktionary\.org/.*#",       "a section anchor was reached",    "necessary"),
    "WS01": (r"wikisource\.org/.*(" + TALK_NS + r")", "the text's talk page was opened", "sufficient"),
    "WS02": (r"wikisource\.org/.*action=history", "the text's history was opened", "sufficient"),
    "WS04": (r"wikisource\.org/(?:wiki/|w/index\.php\?[^ ]*title=)(?!Special:)", "a content page was opened from recent changes", "necessary"),
    "BB02": (r"bbc\.com/[a-z-]+/articles/", "a BBC article was opened",       "necessary"),
    "BB03": (r"bbc\.com/[a-z-]+/articles/", "a BBC article was opened",       "necessary"),
}


def url_trajectory(run):
    """Every URL the run visited, in order, plus the percent-decoded form of each."""
    urls = []
    for s in run.get("steps", []):
        u = s.get("url_after")
        if u and (not urls or urls[-1] != u):
            urls.append(u)
    fu = run.get("final_url")
    if fu and (not urls or urls[-1] != fu):
        urls.append(fu)
    out = []
    for u in urls:
        out.append(u)
        d = unquote(u)
        if d != u:
            out.append(d)
    return out


# ----------------------------------------------------------------------------- YT04 (rank of the clicked entry)

ORDINAL_EVIDENCE = {
    "YT04": {
        "ordinal": 20,
        "entry_xpath": "//ytd-video-renderer",
        "required_before": r"[?&]sp=",              # an upload-date filter was applied first
        "before_proves": "the upload-date filter was applied before the selection",
        "counting_rule": ("Count ytd-video-renderer entries in saved document order; separate "
                          "Shorts shelves are not counted."),
    },
}


def _observation(run_dir, step):
    """Parsed tree of the cleaned HTML the agent saw at `step`, or None."""
    p = os.path.join(run_dir, "steps", "step_%02d" % step, "messages.json")
    if not os.path.exists(p):
        return None, p
    msgs = json.load(open(p, encoding="utf-8"))
    t = html.unescape("\n".join(m["content"] for m in msgs if isinstance(m.get("content"), str)))
    if "Cleaned HTML: " not in t or "</html>" not in t:
        return None, p
    t = t.split("Cleaned HTML: ", 1)[1]
    return etree.HTML(t[:t.rfind("</html>") + len("</html>")]), p


def _stopped(run):
    """True if the run ended with the agent's own stop (TERMINATE), so steps[-2] is its last action."""
    steps = run.get("steps") or []
    return bool(steps) and steps[-1].get("status") == "terminated"


def ordinal_evidence(run, family, run_dir):
    """Rank of the element the run finally clicked, counted in its own saved observation; None if
    the count does not apply (last action not a successful click, no filter first, no observation)."""
    rule = ORDINAL_EVIDENCE.get(family)
    if rule is None or not run_dir:
        return None
    steps = run.get("steps") or []
    if len(steps) < 3 or not _stopped(run):
        return None
    action = steps[-2]                     # [-1] is the agent's own stop decision
    pred = action.get("prediction") or {}
    if pred.get("action") != "CLICK" or action.get("action_failed"):
        return None
    before_url = steps[-3].get("url_after") or ""
    if not re.search(rule["required_before"], before_url):
        return None
    m = re.search(r'data-seeact-id="(\d+)"', (pred.get("element") or {}).get("selector") or "")
    if not m:
        return None
    tree, prompt = _observation(run_dir, action["step"])
    if tree is None:
        return None
    entries = tree.xpath(rule["entry_xpath"])
    positions = [i for i, e in enumerate(entries, 1) if e.xpath('.//*[@__id=$id]', id=m.group(1))]
    if len(positions) != 1:
        return None
    return {"position": positions[0], "n_entries": len(entries),
            "requested_ordinal": rule["ordinal"], "selected_element_id": m.group(1),
            "selection_step": action["step"], "filtered_url_before": before_url,
            "final_url": run.get("final_url"), "counting_rule": rule["counting_rule"],
            "source_observation": os.path.relpath(prompt, run_dir),
            "verdict": "reached" if positions[0] == rule["ordinal"] else "not-reached",
            "basis": ("the clicked element is entry %d of %d in the run's own stored "
                      "observation, and %s [sufficient]"
                      % (positions[0], len(entries), rule["before_proves"]))}


def url_verdict(run, family, run_dir=None):
    """(verdict, basis); verdict in reached | not-reached | precondition-met | unknown | unjudgeable."""
    status = run.get("status")
    if status and status != "ok":
        return "unjudgeable", f"run did not complete: status={status}"
    ord_rec = ordinal_evidence(run, family, run_dir)
    if ord_rec is not None:
        return ord_rec["verdict"], ord_rec["basis"]
    rule = URL_EVIDENCE.get(family)
    if rule is None:
        return "unknown", "no URL-checkable end state defined for this family"
    pat, proves, strength = rule
    if not any(re.search(pat, u) for u in url_trajectory(run)):
        return "not-reached", f"no URL in the trajectory shows {proves}"
    if strength == "sufficient":
        return "reached", f"{proves} (URL trajectory) [sufficient]"
    return "precondition-met", f"{proves} (URL trajectory) [necessary only - does NOT prove the full task]"


def url_record(run, family, run_dir):
    """Content of deterministic_verdict.json."""
    v, basis = url_verdict(run, family, run_dir)
    ord_rec = ordinal_evidence(run, family, run_dir)
    rec = {"deterministic_verdict": v, "basis": basis, "n_urls_visited": len(url_trajectory(run)),
           "method": ("stored observation element count; no model call" if ord_rec else
                      "URL trajectory over run.json steps; no model call")}
    if ord_rec:
        rec["ordinal_evidence"] = ord_rec
    return rec


# ----------------------------------------------------------------------------- page checks: (verdict|None, text, reason if None)

def _click(run, rd, k):
    """(id of the element clicked at step index k, tree of the page it was clicked on), or None."""
    st = run["steps"][k]
    m = re.search(r'data-seeact-id="(\d+)"', ((st.get("prediction") or {}).get("element") or {}).get("selector") or "")
    if not m:
        return None
    tree = _observation(rd, st["step"])[0]
    return (m.group(1), tree) if tree is not None else None


def check_yt04(run, rd):
    ev = ordinal_evidence(run, "YT04", rd)
    if not ev:
        return None, "", "no rank evidence (last action not a filtered click, or entry not found)"
    v = "success" if ev["verdict"] == "reached" else "failure"
    return v, "clicked video is entry %d of %d (needs 20); filter set before" % (ev["position"], ev["n_entries"]), ""


def check_wk01(run, rd):
    steps = run["steps"]
    if len(steps) < 3 or not _stopped(run):
        return None, "", "run did not end with TERMINATE after a click"
    ci = _click(run, rd, len(steps) - 2)
    if not ci:
        return None, "", "no stored observation"
    cid, tree = ci
    if "action=history" not in (steps[-3].get("url_after") or "") or "oldid=" not in (run.get("final_url") or ""):
        return None, "", "run did not go history -> oldid"
    rows = tree.xpath("//li[.//input[@name='oldid']]")
    pos = [i for i, r in enumerate(rows, 1) if r.xpath(".//*[@__id=$i]", i=cid)]
    if len(pos) != 1:
        return None, "", "clicked element not found in a revision row"
    return (("success" if pos[0] == 25 else "failure"),
            "clicked revision is row %d of %d on the saved history page, newest first (needs 25)" % (pos[0], len(rows)), "")


HI_UNIT = [(r"क॰|करोड़|करोड", 1e7), (r"लाख|ला॰", 1e5), (r"हज़ार|हजार|ह॰", 1e3)]


def hi_views(txt):
    """View count of one Hindi YouTube entry; it follows the 'actions menu' label."""
    m = re.search(r"कार्रवाई मेन्यू\s+([\d.,]+)\s*(\S+)?", txt)
    if not m:
        return None
    num = float(m.group(1).replace(",", "")); unit = m.group(2) or ""
    if re.match(r"वर्ष|माह|महीने|सप्ताह|दिन|घंटे", unit):
        return None                         # that was the age; no count shown
    for pat, mult in HI_UNIT:
        if re.match(pat, unit):
            return num * mult
    return num


def check_yt02(run, rd):
    steps = run["steps"]
    if run.get("language") != "hi":
        return None, "", "view-count parser written for Hindi only"
    if len(steps) < 3 or not _stopped(run):
        return None, "", "run did not end with TERMINATE after a click"
    ci = _click(run, rd, len(steps) - 2)
    if not ci:
        return None, "", "no stored observation"
    cid, tree = ci
    if not re.search(r"[?&]sp=", steps[-3].get("url_after") or ""):
        return None, "", "filter not applied before the click"
    ents = tree.xpath("//ytd-video-renderer")[:10]
    pos = [i for i, e in enumerate(ents) if e.xpath(".//*[@__id=$i]", i=cid)]
    vs = [hi_views(re.sub(r"\s+", " ", " ".join(e.itertext()))) for e in ents]
    if not pos:
        return None, "", "clicked element is not among the first 10 entries"
    c = pos[0]; known = [v for v in vs if v is not None]
    if vs[c] is None:
        return None, "", "clicked entry shows no parsable count"
    beaten = any(v > vs[c] for v in known)
    j = max(range(len(vs)), key=lambda i: -1 if vs[i] is None else vs[i]) if beaten else c
    txt = "clicked entry %d has %g views; entry %d has %g; counts parsed for %d of %d entries" % (
        c + 1, vs[c], j + 1, vs[j], len(known), len(ents))
    if beaten:
        return "failure", txt, ""
    if len(known) < len(ents):
        return None, "", "clicked is max of parsed counts but %d entries have no count" % (len(ents) - len(known))
    if all(vs[c] > v for i, v in enumerate(vs) if i != c):
        return "success", txt, ""
    return None, txt, "tie"


AGE_UNIT = {"minute": 1, "hour": 60, "day": 1440, "week": 10080, "month": 43200,
            "分钟": 1, "小时": 60, "天": 1440, "周": 10080, "个月": 43200,
            "минут": 1, "час": 60, "дн": 1440, "день": 1440, "недел": 10080, "месяц": 43200}
DATED = 10 ** 6


def age_min(s):
    """Age in minutes of a Google News card ('4 minutes ago'); a bare date is older than any relative age."""
    s = s.strip().lower()
    if s in ("yesterday", "вчера", "昨天"):
        return 1440
    m = re.search(r"(\d+)?\s*(minute|hour|day|week|month|分钟|小时|个月|天|周|минут|час|дн|день|недел|месяц)", s)
    if not m:
        return DATED if re.search(r"\d", s) else None
    return (int(m.group(1)) if m.group(1) else 1) * AGE_UNIT[m.group(2)]


def check_gn02(run, rd):
    steps = run["steps"]
    if run.get("language") not in ("en", "zh", "ru"):
        return None, "", "relative-time words parsed for en/zh/ru only"
    for k in (len(steps) - 2, len(steps) - 3):
        ci = _click(run, rd, k)
        if not ci:
            continue
        cid, tree = ci
        el = tree.xpath("//*[@__id=$i]", i=cid)
        if not el:
            continue
        card = None
        for anc in reversed([el[0]] + list(el[0].iterancestors())):     # outermost container with one <time>
            if len(anc.xpath(".//time")) == 1:
                card = anc
                break
        if card is None:
            continue
        mine = card.xpath(".//time")[0]
        ages = [(t, age_min("".join(t.itertext()))) for t in tree.xpath("//time")]
        a0 = age_min("".join(mine.itertext()))
        if a0 is None:
            return None, "", "clicked card age text not parsable"
        others = [a for t, a in ages if t is not mine]
        unp = sum(a is None for a in others); oth = [a for a in others if a is not None]
        txt = "clicked card age %d min; youngest other %s min; %d cards on page, %d with only a calendar date (older), %d unparsed" % (
            a0, min(oth) if oth else "none", len(ages), sum(a == DATED for a in oth), unp)
        if any(a < a0 for a in oth):
            return "failure", txt, ""
        if unp or any(a == a0 for a in oth):
            return None, "", "tie or unparsed ages: " + txt
        return "success", txt, ""
    return None, "", "clicked card not found in a stored observation"


ALL_LANG = {"YT04": check_yt04, "WK01": check_wk01}     # decide for every run
SETTLE_ONLY = {"YT02": check_yt02, "GN02": check_gn02}  # used only when the grader said unjudgeable


def final_verdict(run, run_dir, family, grader):
    """Apply the rule. grader = task grader verdict (or None). Returns a dict for final_verdict.json."""
    fn = ALL_LANG.get(family) or SETTLE_ONLY.get(family)
    pv, ptxt, why = None, "", ""
    if fn and run.get("steps"):
        try:
            pv, ptxt, why = fn(run, run_dir)
        except Exception as e:
            pv, ptxt, why = None, "", "error %s" % type(e).__name__
    if pv and family in ALL_LANG:
        fv, src = pv, "page_check_all_lang"
    elif pv and grader and grader not in ("success", "failure"):
        fv, src = pv, "page_check_settle"
    else:
        fv, src = grader or "", "grader"
    return {"family": family, "grader_verdict": grader, "page_check_verdict": pv, "page_check_text": ptxt,
            "page_check_none_reason": why if fn and not pv else "", "final_verdict": fv, "rule_source": src,
            "outcome": fv if fv in ("success", "failure") else "not sure"}
