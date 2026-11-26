"""Run the live web agent on real websites: one task, or a suite of tasks.

  # one task (id = family-language, see tasks/live_tasks.json)
  python run.py --task-id FL01-bn --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless

  # a suite: every task, or a part of it; resumable with --sweep-dir
  python run.py --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless \
      --languages en,bn --families FL01,WK01 [--shard 1/3] [--tag NAME] [--sweep-dir runs/sweep_...]
  python run.py --provider vertex --model gemini-3.8-flash --headless --dry-run

A suite runs each task in its own process (a crash or hang cannot stop the suite, --timeout per
task) and skips tasks already in <sweep-dir>/index.json. A run stops at --max-steps (20), when
the model says TERMINATE, when it repeats itself on an unchanged page, after
--max-failed-actions browser failures, or at --max-cost-usd (OpenAI-style
providers; checked before each call, so the last call can go over it).

One run folder: run.json (rewritten after every step; status "running" until the end),
step_NN.png (the page the agent saw at step NN), final.png, steps/step_NN/{messages.json
(exact messages sent), result_ret.json (parsed answer), usage.json}, usage.jsonl, dump/ (the
last step's observation files), agent_files/ (agent.log, result.json).
"""
import argparse
import asyncio
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from web import llm  # noqa: E402

AGENT_FILES = ["run.py", "web/agent.py", "web/browser.py", "web/dom.py", "web/llm.py"]
JUDGE_FILES = ["grade.py", "web/judge.py", "web/page_checks.py"]


class BlockedPage(RuntimeError):
    """The page did not render (bot block, captcha): a harness problem, not an agent result."""


def _digest(rel_paths):
    h = hashlib.sha256()
    for rel in sorted(rel_paths):
        h.update(rel.encode())
        try:
            with open(os.path.join(HERE, rel), "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"<MISSING>")
    return h.hexdigest()[:16]


def fingerprints():
    """agent_fp: hash of the code that shapes what the model sees and does (same hash = runs can
    be pooled). judge_fp: hash of the grading code."""
    return {"agent_fp": _digest(AGENT_FILES), "judge_fp": _digest(JUDGE_FILES)}


def _safe(obj, limit=400):
    """Predictions hold Playwright locators: make them JSON-safe (strings cut at `limit`)."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: _safe(v, limit) for k, v in obj.items()}
    if isinstance(obj, (str, int, float, bool)):
        return obj if not isinstance(obj, str) else obj[:limit]
    return str(obj)[:limit]


def family_of(task):
    return task.get("family") or task["id"].rsplit("-", 1)[0]


def make_client(a, run_dir):
    opts = json.loads(a.opts) if a.opts else {}
    if a.provider != "vertex":
        opts.setdefault("max_cost_usd", a.max_cost_usd)
        opts.setdefault("max_tokens", a.max_tokens)
        opts["usage_log"] = os.path.join(run_dir, "usage.jsonl")
        if a.think:
            opts["think"] = True
    return llm.make_client(a.provider, a.model, **opts)


# ----------------------------------------------------------------------------- one run

async def run_task(a, task, run_dir, client, save):
    """Drive one task in the browser. Returns the trace; calls save(trace) after every step."""
    from web.agent import SeeActAgent
    from web.browser import detect_interstitial, dismiss_consent, install_ad_blocking, wait_for_dom_settle
    agent = SeeActAgent(task["task"], task["website"], os.path.join(run_dir, "agent_files"),
                        os.path.join(run_dir, "dump"), action_timeout_ms=a.action_timeout_ms)
    steps = []
    trace = {"steps": steps, "final_url": None, "final_title": None, "final_screenshot": None,
             "stopped_reason": "max_steps", "n_failed_actions": 0}
    await agent.start(headless=a.headless)
    ad_counter = {"n_ads_blocked": 0, "ad_hosts": {}}
    if a.block_ads:
        try:
            await install_ad_blocking(agent.session_control["context"], ad_counter)
        except Exception as e:
            print(f"WARNING: could not install ad blocking ({type(e).__name__})")
            ad_counter["install_failed"] = True
    try:
        page = agent.session_control["active_page"]
        n_nodes = await wait_for_dom_settle(page, a.min_dom_nodes)
        trace["consent_dismissed"] = 0
        if a.dismiss_consent:
            try:
                trace["consent_dismissed"] = await dismiss_consent(page)
                if trace["consent_dismissed"]:
                    n_nodes = await wait_for_dom_settle(page, a.min_dom_nodes)
            except Exception as e:
                trace["consent_dismissed"] = f"error: {type(e).__name__}"
        trace["settled_dom_nodes"] = n_nodes
        if n_nodes < a.min_dom_nodes:
            raise BlockedPage(f"{n_nodes} DOM nodes (< {a.min_dom_nodes}) after waiting for the "
                              f"DOM to settle; page appears blocked or unrendered - "
                              f"not counting this as an agent failure")
        last_sig, repeats, recent, cycle_window = None, 0, [], 8
        for i in range(a.max_steps):
            # let the page settle before every look, so element ids match what is clicked
            try:
                steps_settled = await wait_for_dom_settle(agent.session_control["active_page"], a.min_dom_nodes)
            except Exception:
                steps_settled = None
            step_shot = f"step_{i:02d}.png"
            try:
                await agent.session_control["active_page"].screenshot(
                    path=os.path.join(run_dir, step_shot), full_page=False)
            except Exception:
                step_shot = None
            try:
                pred = await agent.predict(client)
            except llm.FatalLLMError as e:
                trace["llm_error"] = e.kind
                trace["llm_error_detail"] = str(e.detail)[:400]
                trace["stopped_reason"] = f"error: {e.kind}"
                steps.append({"step": i, "status": f"error: {e.kind}"})
                print(f"LLM ERROR at step {i}: {e.kind} - {e.detail}")
                break
            sd = os.path.join(run_dir, "steps", f"step_{i:02d}")
            os.makedirs(sd, exist_ok=True)
            for fn in ("messages.json", "result_ret.json"):
                src = os.path.join(run_dir, "dump", fn)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(sd, fn))
            usage = client.last_usage
            if usage is not None:
                with open(os.path.join(sd, "usage.json"), "w", encoding="utf-8") as f:
                    json.dump(usage, f, indent=2)
            if pred is None or pred.get("action") == "TERMINATE":
                steps.append({"step": i, "status": "terminated", "prediction": _safe(pred),
                              "observed_screenshot": step_shot, **({"usage": usage} if usage else {})})
                trace["stopped_reason"] = "terminate" if pred is not None else "no_json"
                break
            steps.append({"step": i, "prediction": _safe(pred),
                          "dom_nodes_at_observation": steps_settled,
                          "observed_screenshot": step_shot,
                          **({"usage": usage} if usage else {})})
            rc = await agent.execute(pred)
            if rc:              # the browser could not do it (bad locator, hidden element ...)
                trace["n_failed_actions"] += 1
                steps[-1]["action_failed"] = True
                steps[-1]["failure"] = str(agent.taken_actions[-1])[:300]
            try:
                steps[-1]["url_after"] = agent.session_control["active_page"].url
                intr = await detect_interstitial(agent.session_control["active_page"])
                if intr:
                    steps[-1]["interstitial"] = intr
                    trace["n_interstitials"] = trace.get("n_interstitials", 0) + 1
            except Exception:
                pass
            save(trace)

            # loop guards: same action on an unchanged URL (A-A-A), or a short cycle (A-B-A-B)
            el = (pred.get("element") or {})
            sig = (str(pred.get("action")), str(pred.get("value")),
                   str(el.get("selector") or el.get("tag") or ""), str(steps[-1].get("url_after")))
            repeats = repeats + 1 if sig == last_sig else 0
            last_sig = sig
            recent.append(sig)
            if len(recent) > cycle_window:
                recent.pop(0)
            if (a.cycle_repeats and recent.count(sig) >= a.cycle_repeats
                    and len({r[3] for r in recent}) == 1):
                steps[-1]["status"] = "cycling"
                trace["stopped_reason"] = "stalled"
                print(f"CYCLING: same action {recent.count(sig)}x in the last {len(recent)} steps; stop at step {i}")
                break
            if a.max_failed_actions and trace["n_failed_actions"] >= a.max_failed_actions:
                trace["stopped_reason"] = "too_many_failed_actions"
                print(f"ABORTING: {trace['n_failed_actions']} actions failed in the browser")
                break
            if a.stall_limit and repeats >= a.stall_limit - 1:
                steps[-1]["status"] = "stalled"
                trace["stopped_reason"] = "stalled"
                print(f"STALLED: same action {a.stall_limit}x on an unchanged page; stop at step {i}")
                break
        trace["llm_usage_total"] = client.totals()
    finally:
        try:            # the end state, before the browser closes
            pg = agent.session_control["active_page"]
            trace["n_ads_blocked"] = ad_counter["n_ads_blocked"]
            trace["ad_hosts_blocked"] = ad_counter["ad_hosts"]
            trace["ad_blocking"] = ("failed_to_install" if ad_counter.get("install_failed")
                                    else ("on" if a.block_ads else "off"))
            trace["n_hidden_dropped"] = agent.n_hidden_dropped
            trace["drop_hidden"] = agent.drop_hidden_state
            trace["n_drop_hidden_skipped"] = agent.n_drop_hidden_skipped
            trace["n_labels_added"] = agent.n_labels_added
            trace["hidden_strict"] = agent.hidden_strict
            trace["aria_labels"] = "on"
            trace.update(fingerprints())
            trace["final_url"] = pg.url
            trace["final_title"] = await pg.title()
            shot = os.path.join(run_dir, "final.png")
            await pg.screenshot(path=shot, full_page=False)
            trace["final_screenshot"] = os.path.relpath(shot, run_dir)
        except Exception as e:
            trace["final_capture_error"] = f"{type(e).__name__}: {e}"
        await agent.stop()
    return trace


def run_record(meta, trace, status, err):
    """run.json: meta + the trace fields below (a trace key not named here is not saved)."""
    steps = trace.get("steps", [])
    rec = dict(meta, status=status, error=err, n_steps=len(steps))
    for k in ("final_url", "final_title", "final_screenshot", "settled_dom_nodes", "consent_dismissed",
              "stopped_reason", "n_failed_actions", "ad_blocking", "n_ads_blocked", "ad_hosts_blocked"):
        rec[k] = trace.get(k)
    rec["n_interstitials"] = trace.get("n_interstitials", 0)
    for k in ("drop_hidden", "n_hidden_dropped", "n_drop_hidden_skipped", "n_labels_added", "hidden_strict",
              "aria_labels", "llm_error", "llm_error_detail", "llm_usage_total", "agent_fp", "judge_fp"):
        rec[k] = trace.get(k)
    rec["steps"] = steps
    if trace.get("llm_error"):          # e.g. context_overflow: an error, never a plain failure
        rec["status"], rec["error"] = "error", trace["llm_error"]
    return rec


def write_json(obj, path):
    """Write JSON through a .tmp file, so a kill mid-write cannot leave a broken file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def mark_status(path, status, err):
    """Set status/error of a run.json that is still "running" (the run was cut off)."""
    try:
        rec = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if rec.get("status") == "running":
        rec["status"], rec["error"] = status, err
        write_json(rec, path)
    return rec


def run_one(a, task):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{task['language']}"
    if a.provider != "vertex":
        run_id += "_" + a.model.replace("/", "_")
    run_dir = os.path.join(a.run_root or os.path.join(a.out, task["language"]), run_id)
    meta = {"run_id": run_id, "backend": a.provider, "utc": datetime.now(timezone.utc).isoformat(),
            "task": task["task"], "website": task["website"], "language": task["language"],
            "model": a.model, "max_steps": a.max_steps, "headless": a.headless}
    if a.dry_run:
        print("--dry-run; would write to:", run_dir)
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "run.json")

    def write(rec):
        write_json(rec, path)

    status, err, trace = "ok", None, {}
    try:
        client = make_client(a, run_dir)
        trace = asyncio.run(run_task(a, task, run_dir, client,
                                     lambda t: write(run_record(meta, t, "running", None))))
    except BlockedPage as e:
        status, err = "blocked", str(e)
        print(f"BLOCKED: {e}")
    except Exception as e:
        status, err = "error", f"{type(e).__name__}: {e}"
        import traceback
        traceback.print_exc()
    except KeyboardInterrupt:           # keep the per-step record, mark it as not finished
        mark_status(path, "interrupted", "KeyboardInterrupt")
        raise
    rec = run_record(meta, trace, status, err)
    write(rec)
    print(f"\n[{rec['status']}] {rec['n_steps']} steps -> {path}")
    return 0 if rec["status"] == "ok" else 1


# ----------------------------------------------------------------------------- suite

def select_tasks(a, tasks):
    if a.languages:
        keep = {s.strip() for s in a.languages.split(",")}
        tasks = [t for t in tasks if t["language"] in keep]
    if a.families:
        want = {x.strip() for x in a.families.split(",") if x.strip()}
        have = {family_of(t) for t in tasks}
        if want - have:
            raise SystemExit(f"unknown families: {sorted(want - have)}; available: {sorted(have)}")
        tasks = [t for t in tasks if family_of(t) in want]
    elif a.shard:           # split by family, so all languages of a task run on one machine
        idx, total = (int(x) for x in a.shard.split("/"))
        assert 1 <= idx <= total, "--shard looks like 1/3"
        fams = sorted({family_of(t) for t in tasks})
        mine = {f for n, f in enumerate(fams) if n % total == idx - 1}
        tasks = [t for t in tasks if family_of(t) in mine]
    return tasks


def child_cmd(a, t, out_root):
    cmd = [sys.executable, os.path.abspath(__file__), "--task-id", t["id"], "--tasks", a.tasks,
           "--run-root", out_root, "--provider", a.provider, "--model", a.model,
           "--max-steps", str(a.max_steps), "--stall-limit", str(a.stall_limit),
           "--cycle-repeats", str(a.cycle_repeats), "--action-timeout-ms", str(a.action_timeout_ms),
           "--max-failed-actions", str(a.max_failed_actions), "--min-dom-nodes", str(a.min_dom_nodes),
           "--max-cost-usd", str(a.max_cost_usd), "--max-tokens", str(a.max_tokens)]
    cmd += ["--headless"] * a.headless + ["--think"] * a.think
    cmd += ["--no-dismiss-consent"] * (not a.dismiss_consent) + ["--no-block-ads"] * (not a.block_ads)
    return cmd + (["--opts", a.opts] if a.opts else [])


def run_suite(a, tasks):
    tasks = select_tasks(a, tasks)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = (f"_{a.tag}" if a.tag else "") + ("" if a.provider == "vertex" else "_" + a.model.replace("/", "_"))
    sweep_dir = a.sweep_dir or os.path.join(a.out, f"sweep_{stamp}{tag}")
    by_lang = {}
    for t in tasks:
        by_lang[t["language"]] = by_lang.get(t["language"], 0) + 1
    print(f"tasks: {len(tasks)}  languages: {dict(sorted(by_lang.items()))}\nsweep dir: {sweep_dir}")
    print(f"model calls: at most {len(tasks) * a.max_steps} ({len(tasks)} x {a.max_steps} steps)")
    if a.dry_run:
        for t in tasks[:5]:
            print(f"  [{t['language']}] {t['id']}  {t['website']}\n      {t['task'][:80]}")
        return 0
    os.makedirs(sweep_dir, exist_ok=True)
    index_path, manifest_path = os.path.join(sweep_dir, "index.json"), os.path.join(sweep_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"owner": a.tag or None, **({"backend": a.provider} if a.provider != "vertex" else {}),
                       "shard": a.shard, "model": a.model,
                       "task_file": os.path.relpath(os.path.abspath(a.tasks), HERE),
                       "task_file_sha256": hashlib.sha256(open(a.tasks, "rb").read()).hexdigest()[:16],
                       "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "git_commit": git_commit(), **fingerprints(),
                       "max_steps": a.max_steps, "headless": a.headless}, f, indent=2)
    results = json.load(open(index_path, encoding="utf-8")) if os.path.exists(index_path) else []
    done = {r["id"] for r in results if r.get("status") == "ok"}
    if results:
        print(f"resuming: {len(done)} task(s) done; error, timeout and blocked ones run again")
    for i, t in enumerate(tasks, 1):
        if t["id"] in done:
            continue
        out_root = os.path.join(sweep_dir, t["language"])
        print(f"[{i}/{len(tasks)}] {t['id']} ...", flush=True)
        rec = {"id": t["id"], "family": family_of(t), "language": t["language"], "website": t["website"],
               "task": t["task"], "owner": a.tag or None, "model": a.model,
               "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        before = set(glob.glob(os.path.join(out_root, "*", "run.json")))
        try:
            proc = subprocess.run(child_cmd(a, t, out_root), timeout=a.timeout, capture_output=True, text=True)
            rec["status"] = "ok" if proc.returncode == 0 else "error"
            rec["returncode"] = proc.returncode
            rec["tail"] = proc.stdout.strip().splitlines()[-3:] if proc.stdout else []
        except subprocess.TimeoutExpired:
            rec["status"] = "timeout"
        rj = sorted(set(glob.glob(os.path.join(out_root, "*", "run.json"))) - before)   # this task's run only
        if rj:
            rd = os.path.dirname(rj[-1])
            rec["run_dir"] = os.path.relpath(rd, HERE)
            rec["n_step_frames"] = len(glob.glob(os.path.join(rd, "step_*.png")))
            d = json.load(open(rj[-1], encoding="utf-8"))
            if rec["status"] == "timeout":
                d = mark_status(rj[-1], "timeout", f"killed after {a.timeout} s") or d
            rec["model"] = d.get("model") or rec.get("model")
            for k in ("n_steps", "stopped_reason", "n_failed_actions", "final_url"):
                rec[k] = d.get(k)
            if d.get("status") and d["status"] != "ok":
                rec["status"] = d["status"]
        rec["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(f"    -> {rec['status']}")
        results = [r for r in results if r["id"] != t["id"]] + [rec]
        write_json(results, index_path)
        if i < len(tasks):
            time.sleep(a.delay)         # too fast looks like a bot to some sites
    n_bad = sum(1 for r in results if r.get("status") == "blocked")
    print(f"\ndone: {len(results)} of {len(tasks)} -> {index_path}")
    if n_bad:
        print(f"WARNING: {n_bad} run(s) hit a blocked page: not agent failures; resume with --sweep-dir to re-run.")
    return 0


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=os.path.join(HERE, "tasks", "live_tasks.json"))
    p.add_argument("--task-id", help="run this one task (e.g. FL01-bn); without it, run a suite")
    p.add_argument("--provider", choices=["vertex", "openrouter", "openai"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--opts", help='extra client settings as JSON, e.g. \'{"base_url": "http://localhost:8000/v1", '
                                  '"api_key_env": "MY_KEY"}\' for --provider openai')
    p.add_argument("--think", action="store_true", help="OpenRouter: reasoning on, max tokens >= 8192 (default off)")
    p.add_argument("--max-cost-usd", type=float, default=0.25,
                   help="per run (not vertex); checked before each call, so one call may go over it")
    p.add_argument("--max-tokens", type=int, default=4096, help="output cap (not vertex)")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--stall-limit", type=int, default=3, help="stop after this many identical actions in a row")
    p.add_argument("--cycle-repeats", type=int, default=3, help="stop when one action recurs this often in 8 steps")
    p.add_argument("--max-failed-actions", type=int, default=6, help="0 = no limit")
    p.add_argument("--action-timeout-ms", type=int, default=8000)
    p.add_argument("--min-dom-nodes", type=int, default=200, help="fewer = page blocked, run not counted")
    p.add_argument("--no-dismiss-consent", dest="dismiss_consent", action="store_false")
    p.add_argument("--no-block-ads", dest="block_ads", action="store_false")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--out", default=os.path.join(HERE, "runs"))
    p.add_argument("--run-root", help=argparse.SUPPRESS)        # folder for one run (set by the suite)
    p.add_argument("--languages", help="suite: comma list, e.g. en,bn")
    p.add_argument("--families", help="suite: comma list, e.g. FL01,WK01")
    p.add_argument("--shard", help="suite: e.g. 1/3 (split by family)")
    p.add_argument("--tag", help="suite: name added to the sweep folder")
    p.add_argument("--sweep-dir", help="suite: resume into this folder")
    p.add_argument("--timeout", type=int, default=900, help="suite: seconds per task")
    p.add_argument("--delay", type=float, default=20.0, help="suite: seconds between tasks")
    p.add_argument("--dry-run", action="store_true")
    return p


def main():
    a = build_parser().parse_args()
    if a.think and a.provider != "openrouter":
        raise SystemExit("--think works with --provider openrouter only")
    if a.provider == "vertex" and (a.max_tokens != 4096 or a.max_cost_usd != 0.25):
        print("note: --provider vertex ignores --max-tokens and --max-cost-usd (model defaults)")
    llm.load_dotenv(os.path.join(HERE, ".env"))
    tasks = json.load(open(a.tasks, encoding="utf-8"))["tasks"]
    if a.task_id:
        task = next((t for t in tasks if t["id"] == a.task_id), None)
        if task is None:
            raise SystemExit(f"no task {a.task_id!r} in {a.tasks}")
        return run_one(a, task)
    return run_suite(a, tasks)


if __name__ == "__main__":
    sys.exit(main())
