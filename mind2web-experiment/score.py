"""Score one run.   python score.py runs/NAME --data data/bn.json

Reads runs/NAME/predictions.jsonl, scores every step of the dataset (a step with no prediction
counts as 0), writes runs/NAME/metrics.json and prints a short table. Use the same --data as
the run (for a mixed-language run, the page file).
"""
import argparse
import collections
import json
import os

from m2w import data, metrics


def load_predictions(path):
    """{(annotation_id, action_uid): record}; a later line replaces an earlier one."""
    preds = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:      # half-written last line of a killed run
                continue
            preds[(r["annotation_id"], r["action_uid"])] = r
    return preds


def score_run(steps, preds):
    scored, status = [], collections.Counter()
    for st in steps:
        r = preds.get((st["annotation_id"], st["action_uid"]))
        status[r["status"] if r else "missing"] += 1
        pred = r["prediction"] if r and r["status"] == "ok" else None
        scored.append((st["annotation_id"], metrics.score_step(st, pred)))
    out = metrics.aggregate(scored)
    out["status_counts"] = dict(status)
    out["parse_status_counts"] = dict(collections.Counter(
        r["prediction"]["parse_status"] for r in preds.values() if r["status"] == "ok"))
    out["cut_off"] = sum(1 for r in preds.values() if (r.get("finish_reason") or "").upper()
                         .split(".")[-1] in ("LENGTH", "MAX_TOKENS"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    steps = data.load_steps(a.data)
    out = score_run(steps, load_predictions(os.path.join(a.run, "predictions.jsonl")))
    with open(os.path.join(a.run, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{'':8}{'steps':>6}{'element':>9}{'op_f1':>8}{'step':>8}{'step_loose':>11}")
    def f(x, w):
        return f"{'-':>{w}}" if x is None else f"{x:>{w}.3f}"
    for name, m in [("ALL", out), *out["by_op"].items()]:
        print(f"{name:8}{m['n_steps']:>6}{f(m['element_acc'], 9)}{f(m['op_f1'], 8)}"
              f"{f(m['step_acc'], 8)}{f(m['step_acc_loose'], 11)}")
    print(f"task success {out['task_success']:.3f} of {out['n_tasks']} tasks | status {out['status_counts']}"
          f" | parse {out['parse_status_counts']} | cut off {out['cut_off']}")


if __name__ == "__main__":
    main()
