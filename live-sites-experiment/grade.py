#!/usr/bin/env python3
"""Grade live run folders, then apply the page checks and write the final verdict.

  # 1. graders, online (OpenRouter or Vertex): writes judge_or_*.json / judge_vx_*.json next to run.json
  python grade.py online --runs-file runs.txt --grader both --provider openrouter --max-usd 1
  # 1b. or Vertex batch (half price), in three rounds: key points, then steps and task
  python grade.py batch prepare --part kp --runs-file runs.txt --work grading/b1   # also: submit, status, collect
  # 2. final verdict (no model calls): writes final_verdict.json per run + prints the counts
  python grade.py verdict --runs-file runs.txt --csv grading/b1/verdicts.csv

runs.txt: one run folder per line, optionally followed by the task id ("FL01-bn"). Without an id
the id is read from the sweep's index.json, else matched by task text in tasks/live_tasks.json.
Env (.env): OPENROUTER_API_KEY; GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION (default global) and a
gcloud login (gcloud auth application-default login) for Vertex; LIVE_GCS_BUCKET for batch.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from web import judge as J  # noqa: E402
from web import page_checks as PC  # noqa: E402
from web.llm import load_dotenv  # noqa: E402

TASKS = os.path.join(HERE, "tasks", "live_tasks.json")
MODELS = {"openrouter": "google/gemini-3.8-flash", "vertex": "gemini-3.8-flash"}
SUFFIX = {"openrouter": "or", "vertex": "vx"}
PARTS = ("kp", "steps", "task")


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jsave(obj, p):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ----------------------------------------------------------------------------- run list

def read_runs(a):
    """[(abs run dir, task id or None)]"""
    out = [(os.path.abspath(d), None) for d in (a.runs or [])]
    if a.runs_file:
        for line in open(a.runs_file, encoding="utf-8"):
            p = line.split()
            if p:
                out.append((os.path.abspath(p[0]), p[1] if len(p) > 1 else None))
    if not out:
        raise SystemExit("give --runs or --runs-file")
    return out


_TEXT_ID = None


def task_id(d, given):
    """Task id from the runs file, the sweep's index.json, or the task text."""
    global _TEXT_ID
    if given:
        return given
    idx = os.path.join(os.path.dirname(os.path.dirname(d)), "index.json")
    if os.path.exists(idx):
        for e in jload(idx):
            if e.get("run_dir") and os.path.basename(e["run_dir"]) == os.path.basename(d):
                return e["id"]
    if _TEXT_ID is None:
        _TEXT_ID = {(t["language"], t["task"]): t["id"] for t in jload(TASKS)["tasks"]}
    run = jload(os.path.join(d, "run.json"))
    return _TEXT_ID.get((run.get("language"), run.get("task")))


# ----------------------------------------------------------------------------- online

NO_FINAL = {"verdict": "unjudgeable", "confidence": None, "reason": "no final.png (run produced no final screenshot)"}


def cmd_online(a):
    model = a.model or MODELS[a.provider]
    suf, goals = SUFFIX[a.provider], J.load_goals(a.tasks)
    os.makedirs(a.out, exist_ok=True)
    caller = J.Caller(a.provider, model, a.max_usd, os.path.join(a.out, "calls.jsonl"),
                      location=os.environ.get("GOOGLE_CLOUD_LOCATION") or "global")
    graders = ["task", "steps"] if a.grader == "both" else [a.grader]

    def work(d):
        run, tag, res = jload(os.path.join(d, "run.json")), os.path.basename(d), {}
        goal = J.goal_en(run, goals)
        if "task" in graders:
            p = os.path.join(d, f"judge_{suf}_task.json")
            if a.force or not os.path.exists(p):
                if os.path.exists(os.path.join(d, "final.png")):
                    j = caller.call([J.img(J.b64(os.path.join(d, "final.png"))), J.text(J.task_prompt(run, goal))],
                                    "task:" + tag)
                else:
                    j = NO_FINAL
                jsave(J.task_record(d, run, j, model, a.provider), p)
            res["task"] = jload(p)
        if "steps" in graders:
            p = os.path.join(d, f"judge_{suf}_steps.json")
            if a.force or not os.path.exists(p) or jload(p).get("n_call_failed"):
                kp_err = None
                try:
                    kp = caller.call([J.text(J.kp_prompt(goal))], "kp:" + tag).get("key_points", [])
                except SystemExit:
                    raise
                except Exception as e:
                    kp, kp_err = [], f"key points call failed: {str(e)[:80]}"

                def step(i, before, after, prompt):
                    return caller.call([J.img(J.b64(before)), J.img(J.b64(after)), J.text(prompt)], f"step:{tag}:{i}")
                jsave(J.steps_record(d, run, goal, kp, step, model, a.provider, kp_error=kp_err), p)
            res["steps"] = jload(p)
        return d, res

    dirs = [d for d, _ in read_runs(a)]
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, d) for d in dirs]
        for f in as_completed(futs):
            try:
                d, res = f.result()
            except SystemExit as e:
                print(e)
                ex.shutdown(cancel_futures=True)
                break
            except Exception as e:
                print("ERR", type(e).__name__, str(e)[:150])
                continue
            done += 1
            t = res.get("task", {}).get("end2end_verdict")
            s = (res.get("steps") or {}).get("end2end", {}).get("step_sr")
            print(f"[{done}/{len(dirs)}] {os.path.basename(d)[:48]:48} task={t} step_sr={s} spend=${caller.total:.4f}", flush=True)
    print(f"calls={caller.n} spend=${caller.total:.4f}")


# ----------------------------------------------------------------------------- Vertex batch

def gcs_base(a):
    bucket = a.bucket or os.environ.get("LIVE_GCS_BUCKET")
    if not bucket:
        raise SystemExit("set LIVE_GCS_BUCKET (a Cloud Storage bucket the project can write to) or --bucket")
    return f"gs://{bucket}/{a.name or os.path.basename(os.path.abspath(a.work))}"


def gcloud_cp(*args):
    subprocess.run(["gcloud", "storage", "cp", *args], check=True)


def batch_lines(a, base):
    """(request lines, manifest) for one part. Images are referred to by their gs:// path."""
    goals, runs = J.load_goals(a.tasks), [d for d, _ in read_runs(a)]
    uri = lambda d, png: f"{base}/img/{J.tagof(d)}/{os.path.basename(png)}"
    gen = {"maxOutputTokens": a.max_tokens}
    reqs, man = [], []
    if a.part == "kp":            # one request per distinct goal
        for t in sorted({J.kp_prompt(J.goal_en(jload(os.path.join(d, "run.json")), goals)) for d in runs}):
            reqs.append(({"contents": [{"role": "user", "parts": [{"text": t}]}], "generationConfig": gen}, None))
        return reqs, man
    kps = jload(os.path.join(a.work, "kp.json")) if a.part == "steps" else {}
    for d in runs:
        run = jload(os.path.join(d, "run.json"))
        goal = J.goal_en(run, goals)
        if a.part == "steps":
            for i, b, af, t in J.step_prompts(run, d, goal, kps.get(J.tagof(d), [])):
                body = J.vertex_body([J.img(uri(d, b)), J.img(uri(d, af)), J.text(t)], a.max_tokens)
                reqs.append((body, [b, af]))
                man.append({"run": d, "step": i, "key": uri(d, b) + "|" + uri(d, af)})
        elif os.path.exists(os.path.join(d, "final.png")):
            fp = os.path.join(d, "final.png")
            reqs.append((J.vertex_body([J.img(uri(d, fp)), J.text(J.task_prompt(run, goal))], a.max_tokens), [fp]))
            man.append({"run": d, "key": uri(d, fp)})
    return reqs, man


def cmd_prepare(a):
    """Write <work>/<part>_requests.jsonl (+ manifest) and upload it with the screenshots it needs."""
    base = gcs_base(a)
    os.makedirs(a.work, exist_ok=True)
    reqs, man = batch_lines(a, base)
    stage = os.path.join(a.work, "stage_img")
    for (body, pngs), m in zip(reqs, man + [None] * len(reqs)):
        for png in pngs or []:
            ln = os.path.join(stage, J.tagof(m["run"]), os.path.basename(png))
            os.makedirs(os.path.dirname(ln), exist_ok=True)
            if not os.path.lexists(ln):
                os.symlink(png, ln)
    path = os.path.join(a.work, f"{a.part}_requests.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps({"request": body}, ensure_ascii=False) + "\n" for body, _ in reqs))
    json.dump(man, open(os.path.join(a.work, f"{a.part}_manifest.json"), "w"))
    print(len(reqs), a.part, "requests ->", path)
    if a.no_upload:
        return
    if man:
        gcloud_cp("-r", stage + "/*", base + "/img/")
    gcloud_cp(path, f"{base}/in/{a.part}.jsonl")


def vx_api(a):
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise SystemExit("GOOGLE_CLOUD_PROJECT is not set (put it in .env)")
    loc = os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
    hdr = {"Authorization": f"Bearer {J.gcloud_token()}", "x-goog-user-project": project,
           "Content-Type": "application/json"}
    return J.vertex_base(project, loc), hdr


def cmd_submit(a):
    import httpx
    base, (api, hdr) = gcs_base(a), vx_api(a)
    jf = os.path.join(a.work, f"job_{a.part}.json")
    name = f"live-grade-{os.path.basename(base)}-{a.part}"
    if os.path.exists(jf) and not a.force:
        raise SystemExit(f"{jf} exists (already submitted, or a submit whose reply was lost: look for a "
                         f"batch job named {name} in the Vertex console before you pay twice); --force to submit again")
    jsave({"name": None, "displayName": name, "pending": time.time(), "part": a.part}, jf)
    body = {"displayName": name,
            "model": f"publishers/google/models/{a.model or MODELS['vertex']}",
            "inputConfig": {"instancesFormat": "jsonl", "gcsSource": {"uris": [f"{base}/in/{a.part}.jsonl"]}},
            "outputConfig": {"predictionsFormat": "jsonl", "gcsDestination": {"outputUriPrefix": f"{base}/out/{a.part}/"}}}
    r = httpx.post(api + "/batchPredictionJobs", json=body, headers=hdr, timeout=120)
    print(r.status_code, r.text[:600])
    if r.status_code == 200:
        jsave({"name": r.json()["name"], "submitted": time.time(), "part": a.part}, jf)
    else:                           # refused: no job was made
        os.remove(jf)


def cmd_status(a):
    import httpx
    jb = jload(os.path.join(a.work, f"job_{a.part}.json"))
    if not jb.get("name"):
        raise SystemExit(f"the submit got no reply; look for a batch job named {jb.get('displayName')} in the Vertex console")
    while True:
        api, hdr = vx_api(a)
        host = api.split("/v1/")[0]
        j = httpx.get(f"{host}/v1/{jb['name']}", headers=hdr, timeout=120).json()
        print(time.strftime("%H:%M:%S"), j.get("state"), j.get("completionStats"), j.get("error") or "", flush=True)
        if not a.wait or j.get("state") in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
                                            "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_EXPIRED"):
            return
        time.sleep(a.poll)


def batch_rows(a):
    """Rows of the batch output (downloaded to <work>/raw_<part>/ unless --no-download)."""
    raw = os.path.join(a.work, f"raw_{a.part}")
    if not a.no_download:
        os.makedirs(raw, exist_ok=True)
        gcloud_cp("-r", f"{gcs_base(a)}/out/{a.part}/*", raw)
    for f in sorted(glob.glob(raw + "/**/*.jsonl", recursive=True)):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def cmd_collect(a):
    """Batch output -> kp.json (part kp) or judge_vx_steps.json / judge_vx_task.json next to each run.
    A request with no usable answer becomes not-sure (steps) or is left ungraded (task); no online retry."""
    model, goals, cost, got, bad = a.model or MODELS["vertex"], J.load_goals(a.tasks), 0.0, {}, 0
    for x in batch_rows(a):
        resp, parts = x.get("response"), x["request"]["contents"][0]["parts"]
        key = parts[0]["text"] if a.part == "kp" else "|".join(
            p["fileData"]["fileUri"] for p in parts if p.get("fileData"))
        if not resp or "candidates" not in resp:
            bad += 1
            continue
        t, fin, pin, cand, th = J.vertex_reply(resp)
        cost += J.vertex_cost(model, pin, cand + th, batch=True)
        try:
            got[key] = J.extract_json(t)
        except Exception:
            bad += 1
    print(f"{a.part}: parsed {len(got)}, bad or missing {bad}, cost ${cost:.4f}")
    runs = [d for d, _ in read_runs(a)]
    if a.part == "kp":
        kps = {}
        for d in runs:
            t = J.kp_prompt(J.goal_en(jload(os.path.join(d, "run.json")), goals))
            if t in got:
                kps[J.tagof(d)] = got[t].get("key_points", [])
        jsave(kps, os.path.join(a.work, "kp.json"))
        print("kp for", len(kps), "of", len(runs), "runs")
        return
    man = jload(os.path.join(a.work, f"{a.part}_manifest.json"))
    if a.part == "steps":
        kps = jload(os.path.join(a.work, "kp.json"))
        by_step = {(m["run"], m["step"]): got.get(m["key"]) for m in man}
        for d in runs:
            run = jload(os.path.join(d, "run.json"))

            def step(i, *_):
                j = by_step.get((d, i))
                if j is None:
                    raise RuntimeError("no batch result")
                return j
            rec = J.steps_record(d, run, J.goal_en(run, goals), kps.get(J.tagof(d), []), step, model,
                                 "vertex_batch", name=J.tagof(d),
                                 kp_error=None if J.tagof(d) in kps else "no key points in kp.json")
            jsave(rec, os.path.join(d, "judge_vx_steps.json"))
        return
    by_run, n = {m["run"]: got.get(m["key"]) for m in man}, {"ok": 0, "missing": 0, "nofinal": 0}
    for d in runs:
        run = jload(os.path.join(d, "run.json"))
        if not os.path.exists(os.path.join(d, "final.png")):
            j = NO_FINAL
            n["nofinal"] += 1
        elif by_run.get(d) is not None:
            j = by_run[d]
            n["ok"] += 1
        else:
            n["missing"] += 1
            continue
        jsave(J.task_record(d, run, j, model, "vertex_batch"), os.path.join(d, "judge_vx_task.json"))
    print(n)


# ----------------------------------------------------------------------------- final verdict

GRADER_FILES = ("judge_vx_task.json", "judge_or_task.json", "judge_traj.json")


def grader_verdict(d, name):
    """(file used, verdict) from the task grader file; judge_traj.json is the older grader's format."""
    for f in ([name] if name else GRADER_FILES):
        p = os.path.join(d, f)
        if os.path.exists(p):
            j = jload(p)
            return f, j.get("end2end_verdict", j.get("verdict"))
    return None, None


def cmd_verdict(a):
    rows = []
    for d, given in read_runs(a):
        run = jload(os.path.join(d, "run.json"))
        tid = task_id(d, given)
        fam = tid.split("-")[0] if tid else ""
        gfile, g = grader_verdict(d, a.task_file)
        rec = {"task_id": tid, "grader_file": gfile, **PC.final_verdict(run, d, fam, g)}
        if not a.dry_run:
            jsave(PC.url_record(run, fam, d), os.path.join(d, "deterministic_verdict.json"))
            jsave(rec, os.path.join(d, "final_verdict.json"))
        rows.append({"run_dir": d, **{k: v for k, v in rec.items() if k != "page_check_text"}})
    n = len(rows)
    c = {k: sum(r["outcome"] == k for r in rows) for k in ("success", "failure", "not sure")}
    print(f"success {c['success']} / failure {c['failure']} / not sure {c['not sure']} of {n} runs"
          f" ({sum(r['rule_source'] != 'grader' for r in rows)} set by a page check,"
          f" {sum(r['grader_file'] is None for r in rows)} without a grader file)")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


# ----------------------------------------------------------------------------- CLI

def main():
    load_dotenv(os.path.join(HERE, ".env"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--runs", nargs="*")
        p.add_argument("--runs-file")
        p.add_argument("--tasks", default=TASKS)
        return p
    p = common(sub.add_parser("online", help="task and/or step grader, one call at a time"))
    p.add_argument("--grader", choices=["task", "steps", "both"], default="task")
    p.add_argument("--provider", choices=["openrouter", "vertex"], default="openrouter")
    p.add_argument("--model", help="default google/gemini-3.8-flash (OpenRouter) or gemini-3.8-flash (Vertex)")
    p.add_argument("--out", default=os.path.join(HERE, "grading"), help="folder for calls.jsonl")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-usd", type=float, default=1.0)
    p.add_argument("--force", action="store_true", help="grade again even if the judge file exists")
    p.set_defaults(fn=cmd_online)
    p = sub.add_parser("batch", help="Vertex batch: prepare | submit | status | collect")
    p.add_argument("step", choices=["prepare", "submit", "status", "collect"])
    common(p)
    p.add_argument("--part", choices=PARTS, required=True, help="kp first; steps needs <work>/kp.json")
    p.add_argument("--work", required=True, help="local folder for requests, manifests and outputs")
    p.add_argument("--bucket", help="default $LIVE_GCS_BUCKET")
    p.add_argument("--name", help="folder in the bucket (default: name of --work)")
    p.add_argument("--model")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--no-download", action="store_true", help="collect from <work>/raw_<part>/ as it is")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--poll", type=int, default=120)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=lambda a: {"prepare": cmd_prepare, "submit": cmd_submit, "status": cmd_status,
                                 "collect": cmd_collect}[a.step](a))
    p = common(sub.add_parser("verdict", help="page checks + final verdict (no model calls)"))
    p.add_argument("--task-file", help="grader file to read (default: first of %s)" % ", ".join(GRADER_FILES))
    p.add_argument("--csv", help="also write one row per run here")
    p.add_argument("--dry-run", action="store_true", help="print the counts, write nothing")
    p.set_defaults(fn=cmd_verdict)
    a = ap.parse_args()
    if getattr(a, "max_tokens", 4096) < 4096:
        raise SystemExit("max_tokens must be >= 4096 (Gemini thinking counts as output)")
    a.fn(a)


if __name__ == "__main__":
    main()
