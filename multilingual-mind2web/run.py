"""Run the agent on a dataset: one model call per step, one JSON record per step.

  python run.py --data data/bn.json --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 \
      --mode online --out runs/bn_deepseek [--task-data data/en.json] [--prompt-variant type-in-page-language] \
      [--limit N] [--opts '{"max_tokens": 4096}'] [--workers 8] [--no-skip]

--task-data: mixed run (task sentence from that file, page from --data).
online: resumable; re-running skips steps already answered (steps that errored are retried).
batch:  the first run submits the job and saves it in --out (the client's job file, written
        before the paid call); run the SAME command again to collect (prints "not done yet" while
        pending) and write predictions.jsonl. To submit again, delete the job file.
--out keeps config.json; re-running in the same --out with a different model, provider, opts,
prompt variant, data, task-data or --no-skip stops with a message.
Steps with no recorded answer are skipped (status skipped_no_answer) unless --no-skip.
Record status: ok | error | skipped_no_answer | skipped_context_overflow.
"""
import argparse
import datetime
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from m2w import data, llm, observation, parse, prompt


def build(step, variant):
    obs, label_map = observation.render(step["cleaned_html"])
    return prompt.build_messages(step, obs, len(label_map), variant), label_map


def make_record(step, status, reply=None, label_map=None):
    """One predictions.jsonl line. Prompts are not stored (rebuildable from the data)."""
    reply = reply or llm.Reply()
    pred = parse.parse(reply.text if status == "ok" else "", label_map)
    raw = pred.pop("raw_response")
    return {"annotation_id": step["annotation_id"], "action_uid": step["action_uid"],
            "step_index": step["step_index"], "n_steps_in_task": step["n_steps_in_task"],
            "prediction": pred, "raw_response": raw, "usage": reply.usage,
            "finish_reason": reply.finish_reason, "error": reply.error, "meta": reply.meta,
            "status": status}


def reply_status(reply):
    if not reply.error:
        return "ok"
    return "skipped_context_overflow" if reply.error.startswith("context_overflow") else "error"


def key_of(step):
    return f"{step['annotation_id']}|{step['action_uid']}"


def read_done(path):
    """Keys of steps that need no new call (answered or deliberately skipped)."""
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:      # half-written last line of a killed run: redo that step
                continue
            if r["status"] != "error":
                done.add((r["annotation_id"], r["action_uid"]))
    return done


def run_online(client, steps, a, path):
    done = read_done(path)
    todo = [s for s in steps if (s["annotation_id"], s["action_uid"]) not in done]
    print(f"{len(steps)} steps, {len(done)} done, {len(todo)} to do")
    lock, counts = threading.Lock(), {}
    if os.path.exists(path) and os.path.getsize(path):      # a killed run may leave no final newline
        with open(path, "rb") as f:
            f.seek(-1, 2)
            fix = f.read(1) != b"\n"
        if fix:
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n")
    out = open(path, "a", encoding="utf-8")

    def work(step):
        if not a.no_skip and not step["gt_element_ids"]:
            rec = make_record(step, "skipped_no_answer")
        else:
            messages, label_map = build(step, a.prompt_variant)
            reply = client.generate(messages)
            rec = make_record(step, reply_status(reply), reply, label_map)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1

    pool = ThreadPoolExecutor(a.workers)
    try:
        list(pool.map(work, todo))
    except KeyboardInterrupt:       # Ctrl-C: stop queued steps (running calls finish), keep what is saved
        pool.shutdown(wait=False, cancel_futures=True)
        print("interrupted:", counts, "- run the same command to continue")
        raise
    pool.shutdown()
    print("finished:", counts)


def run_batch(client, steps, a, path):
    job_file = os.path.join(a.out, client.JOB_FILE)
    if os.path.exists(path):
        print(f"{path} already exists; nothing to do (to retry failed steps, re-run with --mode online)")
        return
    if not os.path.exists(job_file):
        items = [(key_of(s), build(s, a.prompt_variant)[0]) for s in steps
                 if a.no_skip or s["gt_element_ids"]]
        job_id = client.batch_submit(items, a.out)
        print(f"submitted {len(items)} requests, job {job_id}; run the same command later to collect")
        return
    job_id = json.load(open(job_file)).get("job_id")
    if not job_id:
        sys.exit(f"{job_file} has no job id: an earlier submit did not finish. Check the provider's "
                 "batch list; if no job was created, delete that file and run again.")
    replies = client.batch_collect(job_id, a.out)
    if replies is None:
        print("not done yet")
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as out:
        for s in steps:
            if not a.no_skip and not s["gt_element_ids"]:
                rec = make_record(s, "skipped_no_answer")
            else:
                reply = replies.get(key_of(s)) or llm.Reply(error="no result in batch output")
                rec = make_record(s, reply_status(reply), reply, build(s, a.prompt_variant)[1])
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"collected {len(replies)} replies -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--task-data")
    ap.add_argument("--provider", required=True, choices=["vertex", "openrouter", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["online", "batch"], default="online")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-variant")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--opts", default="{}", help="JSON of client settings, e.g. max_tokens, provider")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-skip", action="store_true", help="also call the model on no-answer steps")
    a = ap.parse_args()

    llm.load_dotenv()
    llm.load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    opts = json.loads(a.opts)
    steps = data.load_mixed(a.task_data, a.data) if a.task_data else data.load_steps(a.data)
    if a.limit:
        steps = steps[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    config = os.path.join(a.out, "config.json")
    new = {**vars(a), "opts": opts, "n_steps": len(steps), "date": datetime.date.today().isoformat()}
    if os.path.exists(config):
        old = json.load(open(config, encoding="utf-8"))
        diff = [k for k in ("provider", "model", "opts", "prompt_variant", "data", "task_data", "no_skip")
                if old.get(k) != new[k]]
        if diff:
            sys.exit(f"{config} was written with different settings ({', '.join(diff)}). "
                     "Use a new --out folder, or the same settings as before.")
        new["date"] = old.get("date", new["date"])
    with open(config, "w", encoding="utf-8") as f:     # limit / n_steps follow the latest run
        json.dump(new, f, indent=1)
    client = llm.make_client(a.provider, a.model, **opts)
    path = os.path.join(a.out, "predictions.jsonl")
    (run_online if a.mode == "online" else run_batch)(client, steps, a, path)


if __name__ == "__main__":
    main()
