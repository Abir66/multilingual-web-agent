"""Grader prompts, request bodies and reply parsing for the live runs (used by grade.py).

Two graders, both given the goal in ENGLISH (so only the reading of the localized screen is tested):
  task grader : final screenshot + action list + final URL -> {verdict: success|failure|unjudgeable}
  step grader : key points (one text call per goal), then one call per step with the BEFORE and
                AFTER screenshots -> goal-reached | towards-the-goal | away-from-the-goal | not-sure
The prompt texts below are unchanged from the runs reported in the paper.
"""
import base64
import json
import os
import random
import re
import subprocess
import threading
import time
from datetime import datetime, timezone

# ----------------------------------------------------------------------------- prompts (verbatim)

JUDGE_END2END = """You are grading whether a web-browsing agent accomplished a task. The image
is the FINAL screen of its run.

GOAL (English): {goal}
Interface language: {lang}

Actions the agent took, in order:
{trail}

Final URL: {url}

Judge the END STATE from the image, not the agent's own claim - agents often assert success
falsely. Return ONLY: {{"verdict": "success"|"failure"|"unjudgeable", "confidence": <1-5>,
"reason": "<one sentence citing what you can see>"}}"""

KEY_POINTS_PROMPT = """List the key points that MUST happen for this web task to count as done.

TASK (English): {goal}

Decompose the task in the order the steps must occur. Include navigation steps that the task
names explicitly - if the task says "go back", returning to the previous page IS a key point, not
a detour. Keep each key point to one short line.

Return ONLY: {{"key_points": ["...", "..."]}}"""

STEP_LABELS = ("goal-reached", "towards-the-goal", "away-from-the-goal", "not-sure")

_STEP_RUBRIC = """Classify this ONE step into exactly one of:
- "goal-reached"       : this action COMPLETED the task; the AFTER state satisfies the whole goal.
- "towards-the-goal"   : a correct action that moves closer without completing the task. Typing a
                         correct search query, opening the right menu, applying a required filter
                         and pressing enter on a correct query are ALL "towards-the-goal". An
                         action that satisfies ANY key point above is "towards-the-goal", even if
                         it navigates backwards - going back is progress when a key point asks
                         for it.
- "away-from-the-goal" : wrong, irrelevant, or a repeat of an action that already failed.
- "not-sure"           : you cannot tell whether it helped.

You should be extra-careful when assigning "goal-reached" or "towards-the-goal". If you are
unsure, select "not-sure" instead.

Return ONLY: {{"verdict": "goal-reached"|"towards-the-goal"|"away-from-the-goal"|"not-sure",
"confidence": <1-5>, "reason": "<one sentence citing what changed between BEFORE and AFTER>"}}"""

_FAILED_NOTE = """
IMPORTANT - the harness reported that this action FAILED to execute. Decide which kind:
  * the agent aimed at a control that IS clearly visible in the BEFORE state -> the harness could
    not click a real control. That is a harness fault, not an agent error: answer "not-sure".
  * the agent aimed at something NOT present in the BEFORE state -> a genuine grounding error:
    answer "away-from-the-goal".
"""

JUDGE_STEP_END2END = """You are grading ONE STEP of a web-browsing agent's run. You are given two
images: the screen BEFORE the action, then the screen AFTER it.

Grade only this step, and grade what the action actually did - not the agent's own narration of
it, which is often wrong.

GOAL (English): {goal}
Key points the task requires, in order:
{key_points}

Steps do NOT map one-to-one onto key points: one key point can take several steps, and this step
may serve any of them. Do not assume step number N corresponds to key point N.

Interface language: {lang}
This is step {i} of {n}.
Action taken: {action}
URL after the action: {url_after}
{failed}
""" + _STEP_RUBRIC


# ----------------------------------------------------------------------------- run helpers

def extract_json(text):
    """The outermost JSON object in a reply (Gemini sometimes wraps it in a fenced block)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    start, depth = t.find("{"), 0
    if start < 0:
        raise ValueError(f"no JSON object in response: {t[:200]!r}")
    for i in range(start, len(t)):
        depth += (t[i] == "{") - (t[i] == "}")
        if depth == 0:
            return json.loads(t[start:i + 1])
    raise ValueError(f"unterminated JSON in response: {t[:200]!r}")


def trail_of(run):
    """Action list with the URL after each step that changed it."""
    out, prev = [], None
    for s in run.get("steps", []):
        p = s.get("prediction") or {}
        line = (f"  {s['step']}. {str(p.get('summary') or p.get('action') or '?')[:110]}"
                + ("  [FAILED]" if s.get("action_failed") else ""))
        u = s.get("url_after")
        if u and u != prev:
            line += f"\n       -> {u[:190]}"
            prev = u
        out.append(line)
    return "\n".join(out) or "  (no actions recorded)"


def step_frames(run, d):
    """(before_png, after_png) per step: step_NN.png is BEFORE step NN; the last AFTER is final.png."""
    steps = run.get("steps", [])
    out = []
    for i, st in enumerate(steps):
        b = st.get("observed_screenshot")
        a = (steps[i + 1].get("observed_screenshot") if i + 1 < len(steps)
             else run.get("final_screenshot"))

        def _p(x):
            fp = os.path.join(d, x) if x else None
            return fp if fp and os.path.exists(fp) else None
        out.append((_p(b), _p(a)))
    return out


def action_sig(st):
    p = st.get("prediction") or {}
    el = (p.get("element") or {}).get("selector") or ""
    return f"{p.get('action')}|{p.get('value')}|{el}"


def propagate_errors(recs):
    """A step right after an away-from-the-goal step that repeats the same action is also away."""
    n = 0
    for i in range(1, len(recs)):
        prev, cur = recs[i - 1], recs[i]
        if (prev["verdict"] == "away-from-the-goal" and cur["verdict"] != "away-from-the-goal"
                and cur.get("sig") and cur["sig"] == prev.get("sig")):
            cur["verdict_raw"], cur["verdict"], cur["propagated"] = (
                cur["verdict"], "away-from-the-goal", True)
            n += 1
    return n


def stop_assessment(run, recs):
    """Was stopping right? TERMINATE itself is not scored as a step."""
    reached = any(r["verdict"] == "goal-reached" for r in recs)
    terminated = run.get("stopped_reason") == "terminate"
    if terminated and reached:
        return "correct_stop"
    if terminated and not reached:
        return "premature_commit"
    if not terminated and reached:
        return "delayed_commit"
    return "no_stop_no_goal"


def load_goals(tasks_file):
    """task text -> English task text."""
    return {t["task"]: t["task_en"] for t in json.load(open(tasks_file, encoding="utf-8"))["tasks"]}


def goal_en(run, goals):
    return goals.get(run.get("task", ""), run.get("task", ""))


def tagof(d):
    """sweep/run (run folder names repeat across sweeps)."""
    return os.path.basename(os.path.dirname(os.path.dirname(d))) + "/" + os.path.basename(d)


# ----------------------------------------------------------------------------- prompts per run

def task_prompt(run, goal):
    return JUDGE_END2END.format(goal=goal, lang=run.get("language", "?"),
                                trail=trail_of(run), url=run.get("final_url"))


def kp_prompt(goal):
    return KEY_POINTS_PROMPT.format(goal=goal)


def key_points_text(kp):
    return "\n".join(f"  {j+1}. {x}" for j, x in enumerate(kp)) or "  (none derived)"


def step_prompts(run, d, goal, kp):
    """Yield (step index, before_png, after_png, prompt) for every step the grader is asked about."""
    steps, frames = run.get("steps", []), step_frames(run, d)
    lang, n, key_points = run.get("language", "?"), len(steps), key_points_text(kp)
    for i, st in enumerate(steps):
        pred = st.get("prediction") or {}
        act = str(pred.get("summary") or pred.get("action") or "?")
        b, af = frames[i]
        if str(pred.get("action", "")).upper() == "TERMINATE" or not b or not af:
            continue
        kw = dict(goal=goal, key_points=key_points, lang=lang, i=i + 1, n=n, action=act,
                  url_after=st.get("url_after", "?"), failed=_FAILED_NOTE if st.get("action_failed") else "")
        yield i, b, af, JUDGE_STEP_END2END.format(**kw)


# ----------------------------------------------------------------------------- output records

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def task_record(d, run, j, model, backend, name=None):
    """judge_<or|vx>_task.json"""
    return {"run": name or os.path.basename(d), "language": run.get("language"), "judge_model": model,
            "judge_backend": backend, "end2end_verdict": j.get("verdict"),
            "end2end_confidence": j.get("confidence"), "end2end_reason": j.get("reason", ""),
            "judged_utc": now()}


def steps_record(d, run, goal, kp, judge_step, model, backend, name=None, kp_error=None):
    """judge_<or|vx>_steps.json. judge_step(i, before, after, prompt) -> reply dict (may raise).
    kp_error: why there are no key points (the steps are then graded without them; counted as a
    failed call, so the run is graded again next time)."""
    steps, frames = run.get("steps", []), step_frames(run, d)
    prompts = {i: t for i, _, _, t in step_prompts(run, d, goal, kp)}
    recs = []
    for i, st in enumerate(steps):
        pred = st.get("prediction") or {}
        act = str(pred.get("summary") or pred.get("action") or "?")
        before, after = frames[i]
        rec = {"step": st.get("step", i), "action": act[:160], "sig": action_sig(st),
               "action_failed": bool(st.get("action_failed")), "propagated": False}
        if str(pred.get("action", "")).upper() == "TERMINATE":
            rec.update(verdict="not-scored", reason_code="terminate",
                       reason="TERMINATE changes no page state; scored via stop_assessment.")
        elif not before or not after:
            rec.update(verdict="not-sure", reason_code="missing_evidence",
                       reason=f"missing frame (before={bool(before)}, after={bool(after)})")
        else:
            try:
                j = judge_step(i, before, after, prompts[i])
            except SystemExit:
                raise
            except Exception as e:
                j = {"verdict": "not-sure", "reason": f"judge call failed: {str(e)[:80]}"}
            v = j.get("verdict")
            rec["verdict"] = v if v in STEP_LABELS else "not-sure"
            rec["reason"] = j.get("reason", "")
            rec["confidence"] = j.get("confidence")
            if rec["verdict"] == "not-sure":
                rec["reason_code"] = "harness_fault" if st.get("action_failed") else "ambiguous"
        recs.append(rec)
    n_prop = propagate_errors(recs)
    scored = [r for r in recs if r["verdict"] in STEP_LABELS and r["verdict"] != "not-sure"]
    good = [r for r in scored if r["verdict"] in ("goal-reached", "towards-the-goal")]
    out = {"key_points": kp, "steps": recs, "n_propagated": n_prop, "stop_assessment": stop_assessment(run, recs),
           "n_not_sure": sum(r["verdict"] == "not-sure" for r in recs),
           "n_not_scored": sum(r["verdict"] == "not-scored" for r in recs),
           "step_sr": (len(good) / len(scored)) if scored else None, "n_scored": len(scored)}
    rec = {"run": name or os.path.basename(d), "language": run.get("language"), "judge_model": model,
           "judge_backend": backend,
           "n_call_failed": sum(str(r.get("reason", "")).startswith("judge call failed") for r in recs)
           + bool(kp_error), "judged_utc": now(), "end2end": out}
    if kp_error:
        rec["kp_error"] = kp_error
    return rec


# ----------------------------------------------------------------------------- request bodies

def b64(png):
    return "data:image/png;base64," + base64.b64encode(open(png, "rb").read()).decode()


def img(url):
    return {"type": "image_url", "image_url": {"url": url}}


def text(t):
    return {"type": "text", "text": t}


def openrouter_body(model, content, max_tokens):
    return {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "usage": {"include": True}}


def vertex_parts(content):
    """OpenAI-style content -> Gemini parts (base64 images inline, gs:// images as fileData)."""
    parts = []
    for c in content:
        if c["type"] == "text":
            parts.append({"text": c["text"]})
        elif c["image_url"]["url"].startswith("gs://"):
            parts.append({"fileData": {"mimeType": "image/png", "fileUri": c["image_url"]["url"]}})
        else:
            parts.append({"inlineData": {"mimeType": "image/png", "data": c["image_url"]["url"].split(",", 1)[1]}})
    return parts


def vertex_body(content, max_tokens):
    """Default thinking (no thinkingConfig), no temperature."""
    return {"contents": [{"role": "user", "parts": vertex_parts(content)}],
            "generationConfig": {"maxOutputTokens": max_tokens}}


def vertex_reply(resp):
    """(text without thoughts, finish reason, prompt tokens, answer tokens, thought tokens)."""
    u = resp.get("usageMetadata") or {}
    ch = (resp.get("candidates") or [{}])[0]
    t = "".join(p.get("text", "") for p in (ch.get("content") or {}).get("parts", []) if not p.get("thought"))
    return (t, ch.get("finishReason"), u.get("promptTokenCount") or 0,
            u.get("candidatesTokenCount") or 0, u.get("thoughtsTokenCount") or 0)


# USD per 1M tokens (input, output incl. thinking); Vertex batch is half price.
VERTEX_PRICE = {"gemini-3.8-flash": (0.75, 3.75)}
BATCH_DISCOUNT = 0.5


def vertex_cost(model, pin, out_tokens, batch=False):
    pi, po = VERTEX_PRICE.get(model, (0.0, 0.0))
    return (pin * pi + out_tokens * po) / 1e6 * (BATCH_DISCOUNT if batch else 1.0)


def vertex_base(project, location):
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{project}/locations/{location}"


_tok = {"v": None, "t": 0.0}
_lock = threading.Lock()


def gcloud_token(refresh=False):
    """Access token of your Google login (gcloud auth application-default login), cached 40 min."""
    with _lock:
        if refresh or _tok["v"] is None or time.time() - _tok["t"] > 40 * 60:
            _tok["v"] = subprocess.run(["gcloud", "auth", "application-default", "print-access-token"],
                                       check=True, capture_output=True, text=True).stdout.strip()
            _tok["t"] = time.time()
        return _tok["v"]


# ----------------------------------------------------------------------------- online calls

class Caller:
    """Online grader calls. Retries rate limits / server errors and unparsable replies (doubling
    max_tokens after a cut-off reply); stops everything (SystemExit) once spend reaches max_usd.
    Every call is logged to log_path."""

    def __init__(self, provider, model, max_usd, log_path, project=None, location="global", http=None):
        import httpx
        self.provider, self.model, self.cap, self.log_path = provider, model, max_usd, log_path
        self.http = http or httpx.Client()
        self.total, self.n = 0.0, 0
        if provider == "openrouter":
            self.key = os.environ.get("OPENROUTER_API_KEY")
            if not self.key:
                raise SystemExit("OPENROUTER_API_KEY is not set (put it in .env)")
        else:
            self.project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not self.project:
                raise SystemExit("GOOGLE_CLOUD_PROJECT is not set (put it in .env)")
            if model not in VERTEX_PRICE:
                raise SystemExit(f"no price for {model}: add it to VERTEX_PRICE in web/judge.py (needed for --max-usd)")
            self.url = f"{vertex_base(self.project, location)}/publishers/google/models/{model}:generateContent"

    def _log(self, rec):
        with _lock:
            self.total += rec.get("cost") or 0.0
            self.n += 1
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def _check(self):
        if self.total >= self.cap:
            raise SystemExit(f"STOP: spend ${self.total:.4f} reached cap ${self.cap}")

    def call(self, content, tag, max_tokens=4096):
        return (self._openrouter if self.provider == "openrouter" else self._vertex)(content, tag, max_tokens)

    def _openrouter(self, content, tag, max_tokens):
        import httpx
        last = None
        for attempt in range(5):
            self._check()
            body = openrouter_body(self.model, content, max_tokens)
            try:
                r = self.http.post("https://openrouter.ai/api/v1/chat/completions", json=body,
                                   headers={"Authorization": f"Bearer {self.key}"}, timeout=300)
            except httpx.HTTPError as e:
                last = f"net {type(e).__name__}"
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"http {r.status_code}"
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            d = r.json()
            u = d.get("usage") or {}
            ch = (d.get("choices") or [{}])[0]
            t = (ch.get("message") or {}).get("content") or ""
            fin = ch.get("finish_reason")
            self._log({"tag": tag, "mode": "online", "prompt_tokens": u.get("prompt_tokens"),
                       "completion_tokens": u.get("completion_tokens"),
                       "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       "cost": u.get("cost"), "finish": fin, "attempt": attempt, "max_tokens": max_tokens,
                       "empty": not t.strip()})
            try:
                return extract_json(t)
            except Exception as e:
                last = f"parse {fin} {str(e)[:60]}"
                self._log({"tag": tag, "mode": "parse_fail", "snippet": t[:200], "cost": 0.0})
                if fin == "length":
                    max_tokens = min(max_tokens * 2, 16000)
        raise RuntimeError(f"gave up: {last}")

    def _vertex(self, content, tag, max_tokens):
        import httpx
        last = None
        for attempt in range(6):
            self._check()
            body = vertex_body(content, max_tokens)
            try:
                r = self.http.post(self.url, json=body, timeout=300, headers={
                    "Authorization": f"Bearer {gcloud_token()}", "x-goog-user-project": self.project})
            except httpx.HTTPError as e:
                last = f"net {type(e).__name__}"
                time.sleep(min(120, 4 * 2 ** attempt) + random.random() * 2)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"http {r.status_code}"
                time.sleep(min(120, 4 * 2 ** attempt) + random.random() * 2)
                continue
            if r.status_code == 401:
                _tok["v"] = None
                last = "http 401"
                continue
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            t, fin, pin, cand, th = vertex_reply(r.json())
            self._log({"tag": tag, "mode": "vertex", "prompt_tokens": pin, "completion_tokens": cand + th,
                       "answer_tokens": cand, "reasoning_tokens": th, "cost": vertex_cost(self.model, pin, cand + th),
                       "finish": fin, "attempt": attempt, "max_tokens": max_tokens, "empty": not t.strip()})
            try:
                return extract_json(t)
            except Exception as e:
                last = f"parse {fin} {str(e)[:60]}"
                self._log({"tag": tag, "mode": "parse_fail", "snippet": t[:200], "cost": 0.0})
                if fin == "MAX_TOKENS":
                    max_tokens = min(max_tokens * 2, 16000)
        raise RuntimeError(f"gave up: {last}")
